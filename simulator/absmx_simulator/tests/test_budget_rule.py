import unittest

import torch

from absmx_simulator.numeric import mode_maps_from_importance
from absmx_simulator.scheduler import Policy


def make_policy(rule: str, budget: float) -> Policy:
    return Policy(
        {
            "default_modes": [{"precision_bits": 8, "digit_bits": 4, "fraction": 1.0}],
            "importance_rules": [
                {"min_exponent_gap": 7, "precision_bits": 0, "digit_bits": 4},
                {"min_exponent_gap": 0, "precision_bits": 8, "digit_bits": 4},
            ],
            "group_size_blocks": 4,
            "admission_rule": rule,
            "error_budget": budget,
        }
    )


class BudgetRuleTests(unittest.TestCase):
    def test_greedy_rejects_within_budget(self):
        # gaps become [0, 3, 10, 128]; weights [1, 2^-3, 2^-10, ~0].
        exponents = torch.tensor([[0, -3, -10, -128]], dtype=torch.int16)
        policy = make_policy("budget", 2.0 ** -6)
        precision, digit, gaps = mode_maps_from_importance(exponents, None, policy)
        # 2^-128 (~0) and 2^-10 fit in the 2^-6 budget; 2^-3 would exceed it.
        self.assertEqual(precision.tolist(), [[8, 8, 0, 0]])
        self.assertTrue((digit == 4).all())
        self.assertEqual(gaps.tolist(), [[0, 3, 10, 128]])

    def test_dominant_block_never_rejected(self):
        exponents = torch.tensor([[0, -3, -10, -128]], dtype=torch.int16)
        policy = make_policy("budget", 0.99)
        precision, _, _ = mode_maps_from_importance(exponents, None, policy)
        # Everything except the dominant block fits in a 0.99 budget.
        self.assertEqual(precision.tolist(), [[8, 0, 0, 0]])

    def test_zero_budget_admits_everything(self):
        # The last importance weight underflows in float32. Epsilon zero
        # still means EFDA is disabled and all four blocks are admitted.
        exponents = torch.tensor([[0, -3, -10, -254]], dtype=torch.int16)
        policy = make_policy("budget", 0.0)
        precision, _, _ = mode_maps_from_importance(exponents, None, policy)
        self.assertTrue((precision == 8).all())

    def test_threshold_rule_unchanged(self):
        exponents = torch.tensor([[0, -3, -10, -128]], dtype=torch.int16)
        policy = make_policy("threshold", 2.0 ** -6)
        precision, _, _ = mode_maps_from_importance(exponents, None, policy)
        # Legacy rule: gap >= 7 skips, else full precision.
        self.assertEqual(precision.tolist(), [[8, 8, 0, 0]])


if __name__ == "__main__":
    unittest.main()
