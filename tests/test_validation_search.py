"""Check search boundaries and equality of validation and deployment scoring."""

import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy import sparse

from calibrate import select_configuration, apply_selection
from validation_search import options, compose, validate, make_grid, search, replay_validation
from test_scoring_integration import FakeBank, score_fixture

SPEC = json.loads((Path(__file__).resolve().parents[1] / "configs" / "validation.json").read_text())


def test_full_grid_keeps_both_branches():
    model, _ = score_fixture()
    model.prism_recent_alpha = 0.107
    model.prism_pop_alpha = 0.002
    a, b = make_grid(model, SPEC)
    assert len(a) == 48 and len(b) == 84
    assert all(x > 0 for row in b for x in row)
    fixed, _ = make_grid(model, SPEC, True)
    assert len(fixed) == 1 and fixed[0]["recent_alpha"] == 0.107
    for bad in [(0, 0.1, 0.1), (0.01, 0, 0.1), (0.01, 0.1, 0)]:
        with pytest.raises(ValueError):
            options((0.107, 0.064, 0.002), *bad)


@pytest.mark.parametrize("pop", [-0.24, 0.0, 0.004, 0.24])
def test_search_calls_deployed_equation(pop):
    model, _ = score_fixture()
    uid = torch.tensor([0, 1])
    bank = FakeBank(torch.zeros(2, 4, 2))
    model._recent_user_vectors = lambda users, items: items[users]
    params = options((0.214, 0.096, pop), 0.025, 0.05, 0.1)
    apply_selection(model, bank, params)
    actual = model.score_users(uid)
    terms = model.ranking_terms(uid, [0.1])
    torch.testing.assert_close(actual, compose(terms, params), rtol=0, atol=0)
    assert model.conditional_gain == 0.05
    assert model.prfd_gain == 0.025
    assert model.prism_recent_alpha == 0.214


def test_validation_never_uses_test_labels():
    class Toy:
        prism_recent_alpha = 0.107
        prism_pop_alpha = 0.002

        def _key_recon_gamma(self):
            return torch.tensor(0.064)

        def ranking_terms(self, uid, bands):
            values = torch.arange(40, dtype=torch.float32).repeat(len(uid), 1)
            impulse = torch.zeros_like(values)
            impulse[:, 0] = 1000.0
            return {
                "match": values,
                "recent": impulse,
                "pop": values * 0,
                "marginal": values * 0,
                "recovery": values * 0,
                "conditional": {b: values * 0 for b in bands},
            }

    class NoTest(SimpleNamespace):
        @property
        def test(self):
            raise AssertionError("Test leaked into parameter search")

    targets = sparse.csr_matrix((np.ones(3, dtype=bool), ([0, 1, 2], [0, 0, 0])), shape=(3, 40))
    bundle = NoTest(
        model=Toy(),
        config={"device": "cpu"},
        train=sparse.csr_matrix((3, 40), dtype=bool),
        valid=targets,
        shape=(3, 40),
    )
    a = options((0.001, 0.1, 0.002), 0.01, 0.01, 0.1)
    b = options((0.107, 0.1, 0.002), 0.01, 0.01, 0.1)
    rows = validate(bundle, [a, b], 2)
    winner, count = select_configuration(rows)
    assert rows[0]["metrics"]["recall@20"] == 0 and winner["name"] == b["name"] and count == 2
    assert winner["metrics"]["recall@20"] == 1
    old = {k: v for k, v in SPEC.items() if k not in ("history", "structure")}
    original = search(bundle, old, 3)
    expanded = search(bundle, SPEC, 3)
    assert len(original) == 131
    assert len(expanded) > len(original)
    assert expanded[: len(original)] == original
    assert len({row["name"] for row in expanded}) == len(expanded)
    assert len(search(bundle, SPEC, 3, fixed_base=True)) == 84
    assert all(row["conditional_gain"] > 0 and row["marginal_gain"] > 0 for row in expanded)
    bundle.model.score_users = lambda uid: compose(bundle.model.ranking_terms(uid, [0.1]), b)
    assert replay_validation(bundle, winner, 2) == winner["metrics"]


def test_replay_keeps_computed_scores_and_rejects_larger_changes(monkeypatch):
    import validation_search

    bundle = SimpleNamespace(
        model=SimpleNamespace(score_users=None), valid=None, train=None, config={"device": "cuda"}
    )
    stored = {key: 0.1 for key in validation_search.METRIC_KEYS}
    actual = {**stored, "ndcg@20": 0.1 + 7e-8}
    monkeypatch.setattr(validation_search, "evaluate_scores", lambda *a, **kw: actual)
    assert replay_validation(bundle, {"metrics": stored}, 256) == actual
    assert stored["ndcg@20"] == 0.1
    actual["ndcg@20"] = 0.1 - 2e-7
    with pytest.raises(RuntimeError, match="Validation replay mismatch"):
        replay_validation(bundle, {"metrics": stored}, 256)
