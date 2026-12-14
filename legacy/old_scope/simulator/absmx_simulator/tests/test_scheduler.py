import copy
import unittest

from absmx_simulator.config import DEFAULT_CONFIG
from absmx_simulator.scheduler import Policy


class SchedulerTests(unittest.TestCase):
    def test_default_fixed_two_cycle_mode(self):
        policy = Policy(copy.deepcopy(DEFAULT_CONFIG["policy"]))
        mode = policy.modes_for("prefill_ffn_fc1_gemm")[0]
        self.assertEqual((mode.precision_bits, mode.digit_bits, mode.digit_cycles), (8, 4, 2))

    def test_importance_rule_only_admits_or_skips(self):
        policy = Policy(copy.deepcopy(DEFAULT_CONFIG["policy"]))
        self.assertEqual(policy.mode_for_exponent_gap(7).precision_bits, 0)
        for gap in (0, 3, 5, 6.99):
            mode = policy.mode_for_exponent_gap(gap)
            self.assertEqual((mode.precision_bits, mode.digit_bits, mode.digit_cycles), (8, 4, 2))

    def test_mixed_radix_policy_is_rejected(self):
        config = copy.deepcopy(DEFAULT_CONFIG["policy"])
        config["default_modes"] = [
            {"precision_bits": 8, "digit_bits": 2, "fraction": 1.0}
        ]
        with self.assertRaises(ValueError):
            Policy(config)


if __name__ == "__main__":
    unittest.main()
