import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.PRFD import PRFD, PairwiseRankFunctionalFilter
from models.PRISM import PRISM
from calibrate import assert_same_context, candidates, select_configuration


class FakeBank(torch.nn.Module):
    def __init__(self, calibrated, order=2):
        super().__init__()
        self.order = order
        self.register_buffer("calibrated", calibrated)
        self.register_buffer("means", torch.zeros(1, calibrated.shape[1], order))
        self.register_buffer("user_folds", torch.zeros(len(calibrated), dtype=torch.long))
        self.last_input = None
        self.last_band = None

    def _band_index(self, band):
        if not math.isfinite(band) or band != 0.1:
            raise ValueError("This fixture was fitted only for band 0.1")
        return 0

    def transform(self, users, logresponses, band=0.1):
        self.last_input = logresponses.clone()
        self.last_band = band
        return self.calibrated[users]


def shell():
    model = PRFD.__new__(PRFD)
    torch.nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.n_users = 2
    model.n_items = 4
    model.prism_key_recon_order = 2
    model.prism_key_recon_view = "text"
    model.prism_key_recon_heat_beta = 0.5
    model.prfd_gain = 0.005
    model.prfd_lift_scale = 100.0
    model.conditional_bank = None
    model.conditional_gain = 0.0
    model.conditional_legacy_weight = 1.0
    model.conditional_band = 0.1
    model._conditional_response_signature = None
    return model


def score_fixture():
    model = shell()
    model._prfd_base_users = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    model._prfd_base_items = torch.tensor([[1.0, 0.5], [-0.2, 0.9], [0.1, -0.4], [0.8, 0.3]])
    model._prfd_recent_items = model._prfd_base_items
    model.prism_pop_bias = torch.tensor([0.2, -0.3, 0.8, -0.7])
    model.prism_pop_alpha = 0.002
    model.prfd_enabled = True
    model.rank_functional_filter = PairwiseRankFunctionalFilter(2, 0.5)
    model.prism_key_recon_norm = "pos_zscore"
    fields = [
        torch.tensor([[0.01, 0.00, 0.03, 0.02], [0.00, 0.04, 0.01, 0.02]]),
        torch.tensor([[0.02, 0.01, 0.05, 0.01], [0.02, 0.03, 0.02, 0.04]]),
    ]
    model.prfd_population_reference = torch.stack([x.mean(0) for x in fields])
    model._recent_user_vectors = types.MethodType(lambda self, users, items: None, model)
    model._seed_matrix = types.MethodType(lambda self, users: users, model)
    model._key_graph_order_fields = types.MethodType(
        lambda self, users: [field[users] for field in fields], model
    )
    model._combine_key_graph_order_fields = types.MethodType(
        lambda self, seed, values: sum(
            coefficient * value
            for coefficient, value in zip(self.rank_functional_filter.heat_coefficients, values)
        ),
        model,
    )
    model._key_recon_gamma = types.MethodType(lambda self: 0.064, model)
    return model, fields


class ScoringIntegrationTests(unittest.TestCase):
    def test_disabled_branch_is_bitwise_legacy_and_never_uses_bank(self):
        model, _ = score_fixture()
        users = torch.tensor([1, 0])
        base, old = model.score_components(users)
        expected = base + model.prfd_gain * old
        model.conditional_score_components = types.MethodType(
            lambda *args, **kwargs: self.fail("Disabled branch called conditional scoring"), model
        )
        self.assertTrue(torch.equal(model.score_users(users), expected))
        self.assertTrue(torch.equal(model.full_sort_predict((users,)), expected))
        self.assertTrue(torch.equal(model.score_users(users, gain=0.02), base + 0.02 * old))

    def test_conditional_branch_uses_one_candidate_gate_and_positive_heat_weights(self):
        model, fields = score_fixture()
        calibrated = torch.tensor(
            [
                [[0.3, 0.8], [-0.2, -0.7], [0.0, 0.0], [0.6, 0.2]],
                [[-0.1, -0.4], [0.2, 0.7], [0.0, 0.0], [-0.3, -0.9]],
            ]
        )
        bank = FakeBank(calibrated)
        model.set_conditional_response(bank, gain=0.03, legacy_weight=0.5, band=0.1)
        users = torch.tensor([0, 1])
        base, old, new = model.conditional_score_components(users)
        matching = model._row_zscore(model._prfd_base_users @ model._prfd_base_items.T)
        expected = torch.sigmoid(matching) * (
            calibrated * model.rank_functional_filter.heat_coefficients
        ).sum(-1)
        self.assertTrue(torch.equal(new[0.1], expected))
        self.assertTrue(
            torch.equal(bank.last_input, torch.stack([torch.log1p(100 * x) for x in fields], -1))
        )
        self.assertEqual(bank.last_band, 0.1)
        self.assertEqual(tuple(expected.shape), (2, 4))
        self.assertGreater(expected[0, 0].item(), 0)
        self.assertLess(expected[0, 1].item(), 0)
        self.assertEqual(expected[0, 2].item(), 0)
        torch.testing.assert_close(
            model.score_users(users), base + 0.005 * 0.5 * old + 0.03 * expected
        )
        self.assertFalse(new[0.1].requires_grad)

    def test_returning_response_context_preserves_original_components(self):
        model, _ = score_fixture()
        users = torch.tensor([1])
        old_base, old_residual = model.score_components(users)
        new_base, new_residual, fields, matching = model.score_components(users, True)
        self.assertTrue(torch.equal(old_base, new_base))
        self.assertTrue(torch.equal(old_residual, new_residual))
        self.assertEqual(len(fields), 2)
        self.assertEqual(tuple(matching.shape), (1, 4))

    def test_changing_query_cache_invalidates_bank_and_returns_to_legacy(self):
        model, _ = score_fixture()
        model.set_conditional_response(FakeBank(torch.zeros(2, 4, 2)), 0.03, 0.5)
        with patch.object(PRISM, "set_key_structure_cache", autospec=True) as prepare:
            model.set_key_structure_cache("items", "weights", "prior")
        prepare.assert_called_once_with(model, "items", "weights", "prior")
        self.assertIsNone(model.conditional_bank)
        self.assertIsNone(model._prfd_base_users)
        self.assertEqual(model.conditional_gain, 0.0)
        self.assertEqual(model.conditional_legacy_weight, 1.0)

    def test_invalid_configuration_and_stale_order_are_rejected(self):
        model, _ = score_fixture()
        bank = FakeBank(torch.zeros(2, 4, 2))
        for gain in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                model.set_conditional_response(bank, gain)
        for weight in (-0.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                model.set_conditional_response(bank, 0.01, weight)
        for band in (math.nan, math.inf, 0.3):
            with self.assertRaises(ValueError):
                model.set_conditional_response(bank, 0.01, band=band)
        with self.assertRaises(ValueError):
            model.set_conditional_response(FakeBank(torch.zeros(2, 5, 2)), 0.01)
        with self.assertRaises(ValueError):
            model.set_conditional_response(FakeBank(torch.zeros(3, 4, 2)), 0.01)
        with self.assertRaises(ValueError):
            model.set_conditional_response(FakeBank(torch.zeros(2, 4, 1), 1), 0.01)
        with self.assertRaises(RuntimeError):
            model.conditional_score_components(torch.tensor([0]))
        model.set_conditional_response(bank, 0.01)
        model.prism_key_recon_order = 3
        with self.assertRaises(RuntimeError):
            model.conditional_score_components(torch.tensor([0]))

    def test_reference_is_rejected_after_changing_response_definition(self):
        for name, value in (
            ("prism_key_recon_view", "image"),
            ("prism_key_recon_heat_beta", 0.9),
            ("prfd_lift_scale", 50.0),
        ):
            model, _ = score_fixture()
            model.set_conditional_response(FakeBank(torch.zeros(2, 4, 2)), 0.01)
            setattr(model, name, value)
            with self.assertRaises(RuntimeError):
                model.conditional_score_components(torch.tensor([0]))


class ValidationSelectionTests(unittest.TestCase):
    def test_selection_uses_validation_recall_at_20_as_primary_metric(self):
        baseline = {
            "recall@10": 0.07,
            "ndcg@10": 0.04,
            "recall@20": 0.11,
            "ndcg@20": 0.05,
        }
        rows = [
            {"name": "legacy", "metrics": baseline},
            {"name": "higher_recall", "metrics": {**baseline, "recall@20": 0.12, "ndcg@10": 0.039}},
            {"name": "eligible", "metrics": {**baseline, "recall@20": 0.111}},
        ]
        winner, count = select_configuration(rows)
        self.assertEqual(winner["name"], "higher_recall")
        self.assertEqual(count, 3)

    def test_exact_tie_keeps_the_baseline(self):
        scores = {name: 0.1 for name in ("recall@10", "ndcg@10", "recall@20", "ndcg@20")}
        winner, _ = select_configuration(
            [
                {"name": "legacy", "metrics": scores},
                {"name": "new", "metrics": scores.copy()},
            ]
        )
        self.assertEqual(winner["name"], "legacy")

    def test_grid_has_only_one_zero_gain_candidate(self):
        args = types.SimpleNamespace(
            bands=[0.0, 0.1], legacy_weights=[0.0, 0.5, 1.0], gains=[0.005, 0.01]
        )
        rows = candidates(args)
        disabled = [row for row in rows if row["conditional_gain"] == 0]
        self.assertEqual(len(disabled), 1)
        self.assertEqual(disabled[0]["name"], "legacy")
        self.assertEqual(disabled[0]["legacy_weight"], 1)

    def test_changed_checkpoint_data_or_response_definition_rejects_old_artifact(self):
        original = {
            "dataset": "baby",
            "checkpoint_sha256": "weights_a",
            "interaction_sha256": "split_a",
            "shape": [20, 30],
            "query_visible_splits": [0],
            "response_configuration": {"prism_key_recon_order": 3},
        }
        assert_same_context(original, dict(original))
        for key, value in (
            ("checkpoint_sha256", "weights_b"),
            ("interaction_sha256", "split_b"),
            ("query_visible_splits", [0, 1]),
            ("response_configuration", {"prism_key_recon_order": 2}),
        ):
            with self.assertRaises(ValueError):
                assert_same_context(original, {**original, key: value})


if __name__ == "__main__":
    unittest.main()
