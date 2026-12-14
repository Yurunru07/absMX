import unittest
from unittest.mock import patch

import torch
from transformers import OPTConfig, OPTForCausalLM

from absmx_simulator.config import DEFAULT_CONFIG, _deep_merge, validate_config
from absmx_simulator.datapaths import apply_preset
from absmx_simulator.hardware import run_analytic
from absmx_simulator.sensitivity import (
    DEFAULT_LENGTHS,
    PhaseHooks,
    SweepPoint,
    _analytic_for_point,
    phase_perplexity,
    point_config,
    prepare_weights,
    set_request_length,
)


class RevisionTests(unittest.TestCase):
    def test_attention_hardware_error_switch_preserves_admission_and_quantization(self):
        config = _deep_merge(DEFAULT_CONFIG, {"workload": {"scope": "model_matmuls"}})
        config = point_config(config, SweepPoint("combined", 2 ** -6, 7))
        hooks = PhaseHooks(config, [], 7)
        precision = torch.tensor([[[8, 0]]])
        attention = ("q_projection", "k_projection", "v_projection", "output_projection", "qk", "pv")
        with patch("absmx_simulator.accuracy.fixed_adc_linear") as linear:
            for enabled in (False, True):
                config["fixed_adc_model"]["attention_hardware_errors"] = enabled
                for kind in (*attention, "fc1", "lm_head"):
                    with self.subTest(enabled=enabled, kind=kind):
                        hooks._fixed_adc(None, None, precision, 4, None, None,
                                         operator=kind, dual_offset=True)
                        args = linear.call_args.kwargs
                        self.assertIs(args["precision_bits"], precision)
                        self.assertTrue(args["dual_offset"])
                        if enabled or kind not in attention:
                            self.assertEqual(args["transfer_model"], "paper_sndr_surrogate")
                            self.assertEqual(args["sc_stream_length"], 7)
                            self.assertGreater(args["mbs_sigma_fraction"], 0)
                        else:
                            self.assertEqual(args["transfer_model"], "ideal")
                            self.assertEqual(args["sc_stream_length"], 0)
                            self.assertEqual(args["mbs_sigma_fraction"], 0)
                            self.assertFalse(args["inject_nonideality"])

    def test_dual_offset_with_admission_matches_signed_mxint8(self):
        from absmx_simulator.numeric import fixed_adc_linear

        generator = torch.Generator().manual_seed(19)
        x = torch.randn(3, 67, generator=generator)
        w = torch.randn(11, 67, generator=generator)
        bias = torch.randn(11, generator=generator)
        precision = torch.randint(0, 2, (3, 11, 3), generator=generator) * 8
        expected, _ = fixed_adc_linear(x, w, bias, precision_bits=precision, transfer_model="ideal")
        actual, _ = fixed_adc_linear(x, w, bias, precision_bits=precision, transfer_model="ideal",
                                     dual_offset=True, collect_adc_stats=False)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_model_matmuls_intercept_attention_and_head_across_cache(self):
        import torch

        model = OPTForCausalLM(OPTConfig(
            vocab_size=64, hidden_size=32, word_embed_proj_dim=16, ffn_dim=64,
            num_attention_heads=2, num_hidden_layers=1, max_position_embeddings=64,
            _attn_implementation="eager",
        )).eval()
        config = _deep_merge(DEFAULT_CONFIG, {"workload": {
            "scope": "model_matmuls", "attention_query_tile": 2,
        }})
        point = SweepPoint("efda_only", 2 ** -6, 0)
        weights = prepare_weights(model, 32, True)
        hooks = PhaseHooks(point_config(config, point), weights, 7)
        ids = torch.tensor([[2, 7, 9, 8, 6, 10, 12]])
        with hooks.installed():
            score = phase_perplexity(model, ids, 4, 3, hooks)
        self.assertEqual(score["continuation"]["prediction_tokens"], 3)
        self.assertNotIn("prefill_prompt", score)
        for phase in ("prefill", "decode"):
            stats = hooks.summary()[phase]
            self.assertEqual(set(stats["by_kind"]), {
                "q_projection", "k_projection", "v_projection", "output_projection",
                "qk", "pv", "fc1", "fc2", "lm_head", "project_in", "project_out",
            })
            self.assertTrue(stats["budget_respected"])

    def test_full_attention_admission_reduces_corresponding_energy_and_traffic(self):
        config = _deep_merge(DEFAULT_CONFIG, {"workload": {"scope": "model_matmuls"}})
        apply_preset(config)
        counts = {"by_kind": {"q_projection": {"blocks": 100, "rejected": 50}}}
        full = _analytic_for_point(config, {}, 16, 3, 7)
        skipped = _analytic_for_point(config, {"prefill": counts}, 16, 3, 7)
        self.assertLess(skipped["phase_summaries"][0]["cim_attention_dynamic_energy_j"],
                        full["phase_summaries"][0]["cim_attention_dynamic_energy_j"])
        self.assertEqual(skipped["phase_summaries"][0]["chip_sram_bits"],
                         full["phase_summaries"][0]["chip_sram_bits"])
        self.assertEqual(full["phase_summaries"][1], skipped["phase_summaries"][1])
        decode_skipped = _analytic_for_point(config, {"decode": counts}, 16, 3, 7)
        self.assertLess(decode_skipped["phase_summaries"][1]["chip_sram_bits"],
                        full["phase_summaries"][1]["chip_sram_bits"])

    def test_attention_mac_runs_on_cim_for_all_length_pairs(self):
        config = _deep_merge(DEFAULT_CONFIG, {
            "workload": {"model": "qwen3-4b", "scope": "ffn_attention"},
            "host_attention": {
                "enabled": True, "provenance": "Regression test coefficients",
                "vector_elements_per_s": 1e9, "softmax_elements_per_s": 1e9,
                "memory_bytes_per_s": 1e9, "link_bytes_per_s": 1e9,
                "pj_per_vector_element": 1, "pj_per_softmax_element": 1,
                "pj_per_memory_byte": 1, "pj_per_link_byte": 1,
            },
        })
        apply_preset(config)
        for prompt, output in DEFAULT_LENGTHS:
            with self.subTest(prompt=prompt, output=output):
                set_request_length(config, prompt, output)
                validate_config(config)
                result = run_analytic(config)
                summary = result["summary"]
                included = summary["host_attention"]
                self.assertEqual(included["attention_mac_device"], "cim")
                self.assertEqual(included["matrix_ops"], summary["useful_ops"])
                for phase, metrics in included["phases"].items():
                    vectors = prompt if phase == "prefill" else output - 1
                    pairs = sum(range(1, prompt + 1)) if phase == "prefill" else sum(
                        range(prompt + 1, prompt + output)
                    )
                    expected = {
                        "q_projection": 36 * vectors * 2560 * 32 * 128,
                        "k_projection": 36 * vectors * 2560 * 8 * 128,
                        "v_projection": 36 * vectors * 2560 * 8 * 128,
                        "output_projection": 36 * vectors * 32 * 128 * 2560,
                        "qk": 36 * 32 * 128 * pairs,
                        "pv": 36 * 32 * 128 * pairs,
                    }
                    for kind, macs in expected.items():
                        rows = [row for row in result["workloads"] if row["phase"] == phase
                                and row["cim_attention"] and row["kind"] == kind]
                        self.assertEqual(sum(row["useful_macs"] for row in rows), macs)
                        self.assertGreater(sum(row["macro_energy_fj"] for row in rows), 0)
                        self.assertTrue(all(row["mapped_macs"] >= row["useful_macs"] for row in rows))
                    self.assertEqual(metrics["cim_attention_macs"], sum(expected.values()))
                    self.assertGreater(metrics["cim_latency_s"], metrics["ffn_latency_s"])
                    host = metrics["attention"]
                    self.assertEqual(host["total_macs"], 0)
                    self.assertEqual(host["softmax_elements"], 36 * 32 * pairs)
                    self.assertEqual(metrics["ffn_plus_attention_matrix_ops"],
                                     next(row["useful_ops"] for row in summary["phase_summaries"]
                                          if row["phase"] == phase))
                    self.assertAlmostEqual(metrics["ffn_plus_attention_latency_s"],
                                           metrics["cim_latency_s"] + host["latency_s"])
                    self.assertAlmostEqual(metrics["ffn_plus_attention_energy_j"],
                                           metrics["cim_energy_j"] + host["energy_j"])

    def test_causal_gqa_attention_for_all_length_pairs(self):
        config = _deep_merge(DEFAULT_CONFIG, {
            "workload": {"model": "qwen3-4b"},
            "host_attention": {"enabled": True},
        })
        apply_preset(config)
        for prompt, output in DEFAULT_LENGTHS:
            with self.subTest(prompt=prompt, output=output):
                set_request_length(config, prompt, output)
                validate_config(config)
                result = run_analytic(config)["summary"]["host_attention"]
                prefill = result["phases"]["prefill"]["attention"]
                decode = result["phases"]["decode"]["attention"]
                decode_pairs = sum(range(prompt + 1, prompt + output))
                self.assertEqual(prefill["causal_query_key_pairs_per_sequence"], sum(range(1, prompt + 1)))
                self.assertEqual(decode["causal_query_key_pairs_per_sequence"], decode_pairs)
                self.assertEqual(decode["macs"]["qk"], 36 * 32 * 128 * decode_pairs)
                self.assertEqual(decode["macs"]["pv"], decode["macs"]["qk"])
                self.assertEqual(decode["kv_read_bytes"], 36 * 2 * 8 * 128 * 2 * decode_pairs)
                self.assertEqual(prefill["macs"]["qkv_projection"],
                                 36 * prompt * 2560 * ((32 + 2 * 8) * 128))
                self.assertIsNone(result["ffn_plus_attention_latency_s"])
                self.assertIsNone(result["ffn_plus_attention_energy_j"])

    def test_analytic_uses_separate_phase_rejection_counts_and_host_costs(self):
        config = _deep_merge(DEFAULT_CONFIG, {
            "host_attention": {
                "enabled": True, "provenance": "Regression test coefficients",
                "mac_per_s": 1e9, "softmax_elements_per_s": 1e9,
                "memory_bytes_per_s": 1e9, "link_bytes_per_s": 1e9,
                "pj_per_mac": 1, "pj_per_softmax_element": 1,
                "pj_per_memory_byte": 1, "pj_per_link_byte": 1,
            },
        })
        apply_preset(config)
        validate_config(config)
        schedules = {
            "prefill": {"by_kind": {"fc1": {"blocks": 100, "rejected": 25}}},
            "decode": {"by_kind": {"fc1": {"blocks": 100, "rejected": 50}}},
        }
        reference = _analytic_for_point(config, {}, 16, 3, 7)
        result = _analytic_for_point(config, schedules, 16, 3, 7)
        self.assertNotEqual(result["phase_summaries"][0]["skip_fraction"], 0)
        self.assertGreater(result["phase_summaries"][1]["skip_fraction"],
                           result["phase_summaries"][0]["skip_fraction"])
        self.assertLess(result["total_energy_j"], reference["total_energy_j"])
        phases = result["host_attention"]["phases"]
        for phase in phases.values():
            host = phase["attention"]
            activity = (host["total_macs"] + host["softmax_elements"]
                        + host["host_memory_bytes"] + host["host_cim_transfer_bytes"])
            self.assertAlmostEqual(phase["ffn_plus_attention_latency_s"] - phase["ffn_latency_s"],
                                   activity / 1e9)
            self.assertAlmostEqual(phase["ffn_plus_attention_energy_j"] - phase["ffn_energy_j"],
                                   activity * 1e-12)
        short = _analytic_for_point(config, schedules, 16, 3, 3)
        self.assertEqual(short["adc_conversion_clocks"], 6)
        self.assertNotIn("total_energy_j", short)
        self.assertLess(short["estimated_latency_s"], result["estimated_latency_s"])

    def test_stream_length_changes_adc_timing_and_requires_length_specific_energy(self):
        config = _deep_merge(DEFAULT_CONFIG, {"workload": {"scope": "ffn_attention"}})
        apply_preset(config)
        reference = _analytic_for_point(config, {}, 16, 3, 7)
        off = _analytic_for_point(config, {}, 16, 3, 0)
        self.assertEqual(reference, off)
        long_stream = _analytic_for_point(config, {}, 16, 3, 15)
        self.assertEqual(long_stream["hardware_sc_stream_length"], 15)
        self.assertEqual(long_stream["adc_conversion_clocks"], 18)
        self.assertGreater(long_stream["estimated_latency_s"], reference["estimated_latency_s"])
        self.assertIsNone(long_stream["sc_energy_source"])
        self.assertNotIn("effective_tops_per_w", long_stream)
        config["sc_energy_by_stream_length"][15] = {
            "macro_baseline_fj": 2 * config["energy"]["macro_baseline_fj"],
            "adc_skip_saving_fj_per_block": config["energy"]["adc_skip_saving_fj_per_block"],
            "hybrid_adder_fj_per_tile_invocation": config["energy"]["hybrid_adder_fj_per_tile_invocation"],
            "provenance": "synthetic unit-test profile",
        }
        validate_config(config)
        calibrated = _analytic_for_point(config, {}, 16, 3, 15)
        self.assertEqual(calibrated["sc_energy_source"], "synthetic unit-test profile")
        self.assertEqual(calibrated["estimated_latency_s"], long_stream["estimated_latency_s"])
        self.assertGreater(calibrated["total_energy_j"], reference["total_energy_j"])
        self.assertLess(calibrated["effective_tops_per_w"], reference["effective_tops_per_w"])
        config["sc_energy_by_stream_length"][15]["provenance"] = ""
        with self.assertRaisesRegex(ValueError, "requires a source"):
            validate_config(config)

    @torch.inference_mode()
    def test_cached_scoring_matches_opt_reference(self):
        torch.manual_seed(17)
        model = OPTForCausalLM(OPTConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=4, ffn_dim=128, max_position_embeddings=64,
        )).eval()
        tokens = torch.tensor([[2, 4, 7, 8, 11, 16, 32, 17]])
        prompt, output = 5, 3
        actual = phase_perplexity(model, tokens, prompt, output)
        logits = model(input_ids=tokens[:, :-1], use_cache=False).logits
        losses = torch.nn.functional.cross_entropy(logits[0], tokens[0, 1:], reduction="none")
        cache = model.base_model(input_ids=tokens[:, :prompt], use_cache=True).past_key_values
        sequential_losses = []
        for index in range(prompt, prompt + output - 1):
            state = model.base_model(
                input_ids=tokens[:, index:index + 1], past_key_values=cache, use_cache=True
            )
            cache = state.past_key_values
            token_logits = model.get_output_embeddings()(state.last_hidden_state[:, -1, :])
            sequential_losses.append(torch.nn.functional.cross_entropy(
                token_logits, tokens[:, index + 1], reduction="sum"
            ))
        sequential_mean = float(torch.stack(sequential_losses).mean())
        self.assertAlmostEqual(actual["decode"]["mean_nll"], sequential_mean, places=5)
        self.assertAlmostEqual(actual["prefill_prompt"]["mean_nll"], float(losses[:4].mean()), places=5)
        self.assertAlmostEqual(actual["prefill"]["mean_nll"], float(losses[4]), places=5)
        self.assertAlmostEqual(actual["decode"]["mean_nll"], float(losses[5:].mean()), places=5)
        self.assertAlmostEqual(actual["continuation"]["mean_nll"], float(losses[4:].mean()), places=5)
        config = point_config(DEFAULT_CONFIG, SweepPoint("efda_only", 2 ** -6, 0))
        hooks = PhaseHooks(config, prepare_weights(model, 32), seed=7)
        with hooks.installed():
            phase_perplexity(model, tokens, prompt, output, hooks)
        schedule = hooks.summary()
        self.assertEqual(schedule["prefill"]["blocks"], 1280)
        self.assertEqual(schedule["decode"]["blocks"], 512)
        self.assertTrue(all(phase["budget_respected"] for phase in schedule.values()))
        self.assertEqual(phase_perplexity(model, tokens, prompt, output)["decode"]["mean_nll"],
                         actual["decode"]["mean_nll"])
