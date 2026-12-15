"""Validation and deployed rankings use the same model terms."""

from unittest.mock import patch

import pytest
import torch

from test_conditional_response import fixed_bank
from test_scoring_integration import FakeBank, score_fixture


def test_coefficients_reproduce_deployed_scores_and_do_not_change_weights():
    model, _ = score_fixture()
    users = torch.tensor([1, 0])
    model._recent_user_vectors = lambda ids, items: model._prfd_base_users[ids]
    model.prism_recent_alpha = 0.214
    model.prism_pop_alpha = 0.004
    model.set_prfd_gain(0.04)
    bank = FakeBank(torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 16)
    model.set_conditional_response(bank, gain=0.05, legacy_weight=0.5, band=0.1)
    original = model.score_users(users)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    terms = model.ranking_terms(users, bands=[0.1])
    assert terms["pop"].shape == (1, model.n_items)
    assert terms["recovery"].max() > 0
    for gamma in (0.0, 0.016, 0.064):
        model.set_recovery_gain(gamma)
        expected = (
            terms["match"]
            + 0.214 * terms["recent"]
            + gamma * terms["recovery"]
            + 0.004 * terms["pop"]
            + 0.02 * terms["marginal"]
            + 0.05 * terms["conditional"][0.1]
        )
        assert torch.equal(model.score_users(users), expected)
    torch.testing.assert_close(before, model.state_dict(), rtol=0.0, atol=0.0)
    model.set_recovery_gain(None)
    assert torch.equal(model.score_users(users), original)
    for invalid in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            model.set_recovery_gain(invalid)


def test_no_conditional_bank_needed_for_marginal_scores():
    model, _ = score_fixture()
    users = torch.tensor([0, 1])
    terms = model.ranking_terms(users)
    assert terms["conditional"] == {}
    assert not terms["recent"].any()
    model.set_recovery_gain(0.032)
    expected = (
        terms["match"]
        + 0.032 * terms["recovery"]
        + model.prism_pop_alpha * terms["pop"]
        + model.prfd_gain * terms["marginal"]
    )
    assert torch.equal(model.score_users(users), expected)


def test_bands_share_whitening_and_preserve_single_band_results():
    bank = fixed_bank(2, 4, torch.zeros(4, 2), torch.eye(2).repeat(4, 1, 1))
    bank.active_users[1] = False
    bank.band_values = torch.tensor([0.0, 0.1], dtype=torch.float64)
    bank.lower_bounds = torch.cat([torch.zeros_like(bank.lower_bounds), bank.lower_bounds])
    bank.upper_bounds = torch.cat([torch.zeros_like(bank.upper_bounds), bank.upper_bounds])
    profiles = torch.arange(32, dtype=torch.float32).reshape(4, 4, 2) / 4
    users = torch.tensor([3, 1, 2, 0])
    weights = torch.tensor([0.3, 0.07])
    with patch.object(bank, "_whiten", wraps=bank._whiten) as whiten:
        actual = bank.weighted_transforms(users, profiles, [0.0, 0.1], weights)
        assert whiten.call_count == 2
    for band in (0.0, 0.1):
        expected = (bank.transform(users, profiles, band) * weights).sum(dim=-1)
        assert torch.equal(actual[band], expected)
        assert not actual[band][1].any()
