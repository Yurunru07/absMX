import copy
import unittest
from pathlib import Path

from absmx_simulator.config import DEFAULT_CONFIG, load_config
from absmx_simulator.hardware import run_analytic


class BaselineCalibrationTests(unittest.TestCase):
    def test_new_controller_direct_energy_baseline(self):
        # Regression pin for the 2026-07-24 review defaults: 37.45 pJ macro,
        # 1.4 pJ per-bank ADC skip refund, 150 fJ/bit aggregated movement
        # chain, synthesized EFAC at 158.01 pJ/wave and 0.11151 mm2.
        config = copy.deepcopy(DEFAULT_CONFIG)
        result = run_analytic(config)
        self.assertAlmostEqual(result["summary"]["total_energy_j"], 0.010698799583232001, places=12)
        self.assertAlmostEqual(result["area"]["estimated_chip_mm2"], 5.75191, places=9)
        self.assertAlmostEqual(
            result["summary"]["mx_controller_energy_fj"],
            result["summary"]["mx_controller_invocations"] * 158010.0,
            places=3,
        )

    def test_historical_saved_summary_parameterization(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        # The older saved summary used 14,468.8 fJ tile-other, omitted numeric
        # update terms, and used 47 cycles for every tile invocation.  It also
        # predates the 2026-07-24 review defaults, so its historical energy
        # constants are pinned explicitly here.
        config["energy"]["macro_baseline_fj"] = 82664.7
        config["energy"]["chip_sram_rw_fj_per_bit"] = 30.9425
        config["energy"]["tile_reg_write_fj_per_bit"] = 3.587
        config["energy"]["hybrid_adder_fj_per_tile_invocation"] = 14468.8
        config["energy"]["mx_controller_fj_per_chip_wave"] = 0.0
        config["energy"]["numeric_weight_update_fj_per_window"] = 0.0
        config["energy"]["numeric_input_update_fj_per_vector"] = 0.0
        config["latency"]["model"] = "legacy47"
        config["calibration"]["enabled"] = False
        result = run_analytic(config)
        self.assertAlmostEqual(result["summary"]["total_energy_j"], 0.017832208130039807, places=12)
        self.assertAlmostEqual(result["summary"]["estimated_latency_s"], 0.074068992, places=12)

    def test_paper_phase_latency_anchors(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        result = run_analytic(config)
        rows = {row["phase"]: row for row in result["workloads"]}
        self.assertEqual(rows["prefill"]["cycles_per_tile_invocation"], 24.0)
        self.assertEqual(rows["decode"]["cycles_per_tile_invocation"], 45.0)

    def test_direct_phase_energy_efficiency_without_old_anchor(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        result = run_analytic(config)
        phases = {row["phase"]: row for row in result["summary"]["phase_summaries"]}
        self.assertIsNone(phases["prefill"]["paper_anchor_tops_per_w"])
        self.assertIsNone(phases["decode"]["paper_anchor_tops_per_w"])
        self.assertAlmostEqual(phases["prefill"]["effective_tops_per_w"], 19.78528231881721, places=9)
        self.assertAlmostEqual(phases["decode"]["effective_tops_per_w"], 1.4431369979095037, places=9)

    def test_full_skip_removes_payload_compute_and_transport_but_not_controller(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["policy"]["default_modes"] = [
            {"precision_bits": 0, "digit_bits": 4, "fraction": 1.0}
        ]
        result = run_analytic(config)
        summary = result["summary"]
        for key in (
            "macro_energy_fj",
            "hybrid_adder_energy_fj",
            "chip_sram_energy_fj",
            "tile_reg_energy_fj",
            "numeric_weight_update_energy_fj",
            "numeric_input_update_energy_fj",
        ):
            self.assertEqual(summary[key], 0.0)
        self.assertGreater(summary["mx_controller_energy_fj"], 0.0)
        self.assertEqual(summary["total_energy_fj"], summary["mx_controller_energy_fj"])

    def test_existing_opt350m_skip_trace_efficiency(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "existing_skip_opt350m.yaml"
        result = run_analytic(load_config(path))
        phases = {row["phase"]: row for row in result["summary"]["phase_summaries"]}
        self.assertAlmostEqual(phases["prefill"]["effective_tops_per_w"], 19.888178203784328, places=9)
        self.assertAlmostEqual(phases["decode"]["effective_tops_per_w"], 1.5164974754958287, places=9)

    def test_fixed_adc_cannot_be_reconfigured(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        result = run_analytic(config)
        self.assertFalse(result["summary"]["fixed_adc"]["adaptive"])
        self.assertEqual(result["summary"]["fixed_adc"]["conversion_clocks"], 10)


if __name__ == "__main__":
    unittest.main()
