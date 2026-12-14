import unittest

import torch

from absmx_simulator.numeric import (
    digit_decompose_signed,
    digit_reconstruct_signed,
    fixed_adc_conv2d,
    fixed_adc_linear,
    full_swing_fake_quantize,
    full_swing_integer_quantize,
    mode_maps_from_importance,
    mxint8_fake_quantize,
    mxint8_integer_quantize,
    precision_map_from_importance,
    tensor_metrics,
    truncate_int8,
)
from absmx_simulator.config import DEFAULT_CONFIG
from absmx_simulator.scheduler import Policy
import copy


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.q = torch.arange(-128, 128, dtype=torch.int32)

    def test_all_radices_reconstruct_int8(self):
        for digit_bits in (1, 2, 4):
            with self.subTest(digit_bits=digit_bits):
                digits = digit_decompose_signed(self.q, digit_bits, 8)
                actual = digit_reconstruct_signed(digits, digit_bits, 8)
                self.assertTrue(torch.equal(actual, self.q))

    def test_precision_truncation_reconstructs(self):
        for precision, digit_bits in ((6, 1), (6, 2), (6, 4), (4, 1), (4, 2), (4, 4)):
            with self.subTest(precision=precision, digit_bits=digit_bits):
                digits = digit_decompose_signed(self.q, digit_bits, precision)
                actual = digit_reconstruct_signed(digits, digit_bits, precision)
                self.assertTrue(torch.equal(actual, truncate_int8(self.q, precision)))

    def test_skip_is_zero(self):
        self.assertTrue(torch.equal(truncate_int8(self.q, 0), torch.zeros_like(self.q)))

    def test_full_swing_encoding_uses_the_int8_range(self):
        torch.manual_seed(23)
        weight = torch.randn(5, 64) * 0.37
        q, _, _, _ = full_swing_integer_quantize(weight, 32)
        block_max = q.abs().amax(dim=-1)
        self.assertTrue(torch.equal(block_max, torch.full_like(block_max, 127)))

    def test_full_swing_encoding_reduces_weight_quantization_error(self):
        torch.manual_seed(29)
        weight = torch.randn(17, 96) * 0.41
        standard, _ = mxint8_fake_quantize(weight, 8, 32)
        full_swing, _ = full_swing_fake_quantize(weight, 8, 32)
        standard_mse = torch.mean((standard - weight).float().square())
        full_swing_mse = torch.mean((full_swing - weight).float().square())
        self.assertLessEqual(float(full_swing_mse), float(standard_mse))

    def test_importance_precision_map(self):
        policy = Policy(copy.deepcopy(DEFAULT_CONFIG["policy"]))
        exponents = torch.tensor([[0, -3, -5, -7]], dtype=torch.int32)
        precision, digit, gaps = mode_maps_from_importance(exponents, None, policy)
        self.assertTrue(torch.equal(gaps, torch.tensor([[0, 3, 5, 7]], dtype=torch.int32)))
        self.assertTrue(torch.equal(precision, torch.tensor([[8, 8, 8, 0]], dtype=torch.int32)))
        self.assertTrue(torch.equal(digit, torch.tensor([[4, 4, 4, 4]], dtype=torch.int32)))

    def test_per_output_channel_importance_map(self):
        policy = Policy(copy.deepcopy(DEFAULT_CONFIG["policy"]))
        activation_exponents = torch.zeros((1, 4), dtype=torch.int32)
        weight_exponents = torch.tensor(
            [[0, -3, -5, -7], [-7, -5, -3, 0]], dtype=torch.int32
        )
        precision, digit, gaps = mode_maps_from_importance(
            activation_exponents, weight_exponents, policy
        )
        self.assertEqual(tuple(precision.shape), (1, 2, 4))
        self.assertTrue(
            torch.equal(
                gaps,
                torch.tensor([[[0, 3, 5, 7], [7, 5, 3, 0]]], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                precision,
                torch.tensor([[[8, 8, 8, 0], [0, 8, 8, 8]]], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                digit,
                torch.tensor([[[4, 4, 4, 4], [4, 4, 4, 4]]], dtype=torch.int32),
            )
        )

    def test_fractional_effective_exponents_select_modes(self):
        policy = Policy(copy.deepcopy(DEFAULT_CONFIG["policy"]))
        activation_exponents = torch.zeros((1, 4), dtype=torch.int32)
        weight_exponents = torch.tensor(
            [[0.0, -2.9, -5.1, -7.2]], dtype=torch.float32
        )
        precision, digit, gaps = mode_maps_from_importance(
            activation_exponents, weight_exponents, policy
        )
        self.assertTrue(gaps.is_floating_point())
        self.assertTrue(torch.equal(precision, torch.tensor([[[8, 8, 8, 0]]])))
        self.assertTrue(torch.equal(digit, torch.tensor([[[4, 4, 4, 4]]])))

    def test_fixed_adc_linear_accepts_per_output_skip_map(self):
        torch.manual_seed(19)
        x = torch.randn(1, 32)
        weight = torch.randn(2, 32)
        precision = torch.tensor([[[8], [0]]], dtype=torch.int32)
        digit = torch.tensor([[[4], [4]]], dtype=torch.int32)
        output, stats = fixed_adc_linear(
            x,
            weight,
            precision_bits=precision,
            digit_bits=digit,
            block_size=32,
            transfer_model="paper_sndr_surrogate",
        )
        self.assertEqual(tuple(output.shape), (1, 2))
        self.assertNotEqual(float(output[0, 0]), 0.0)
        self.assertEqual(float(output[0, 1]), 0.0)
        self.assertEqual(stats["adc_conversions"], 2.0)

    def test_full_scale_fixed_adc_more_slices_improve_sqnr(self):
        torch.manual_seed(7)
        x = torch.randn(8, 256)
        weight = torch.randn(16, 256)
        reference = x @ weight.t()
        weight_q, _, weight_scales, _ = mxint8_integer_quantize(weight, 32)
        sqnr = {}
        for radix in (1, 2, 4):
            output, _ = fixed_adc_linear(
                x,
                None,
                precision_bits=8,
                digit_bits=radix,
                block_size=32,
                input_mapping="full_scale",
                full_scale_fraction=0.25,
                weight_q=weight_q,
                weight_scales=weight_scales,
            )
            sqnr[radix] = tensor_metrics(reference, output)["sqnr_db"]
        self.assertGreater(sqnr[1], sqnr[2])
        self.assertGreater(sqnr[2], sqnr[4])

    def test_fixed_adc_conv2d_output_shape(self):
        torch.manual_seed(11)
        x = torch.randn(2, 3, 7, 9)
        weight = torch.randn(5, 3, 3, 3)
        output, stats = fixed_adc_conv2d(
            x,
            weight,
            stride=2,
            padding=1,
            digit_bits=2,
            block_size=32,
            transfer_model="paper_sndr_surrogate",
        )
        self.assertEqual(tuple(output.shape), (2, 5, 4, 5))
        self.assertGreater(stats["adc_conversions"], 0)

    def test_fixed_adc_one_by_one_conv_matches_linear_lowering(self):
        torch.manual_seed(13)
        x = torch.randn(2, 3, 2, 3)
        weight = torch.randn(4, 3, 1, 1)
        bias = torch.randn(4)
        kwargs = {
            "digit_bits": 1,
            "block_size": 32,
            "transfer_model": "paper_sndr_surrogate",
            "paper_sndr_db": 37.0,
        }
        torch.manual_seed(17)
        conv_output, _ = fixed_adc_conv2d(x, weight, bias, **kwargs)
        patches = x.permute(0, 2, 3, 1).reshape(-1, 3)
        torch.manual_seed(17)
        linear_output, _ = fixed_adc_linear(
            patches,
            weight.reshape(4, 3),
            bias,
            **kwargs,
        )
        expected = linear_output.reshape(2, 2, 3, 4).permute(0, 3, 1, 2)
        self.assertTrue(torch.equal(conv_output, expected))


if __name__ == "__main__":
    unittest.main()
