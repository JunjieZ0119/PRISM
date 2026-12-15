"""Validation-only search over the existing coefficients of equations (20)-(24)."""

from itertools import product
import math

import numpy as np
import torch

from prism_runtime import METRIC_KEYS, evaluate_scores, metric_sums


def rank_key(row):
    return row["metrics"]["recall@20"], row["metrics"]["ndcg@20"]


def options(base, marginal, conditional, band):
    recent, recovery, pop = base
    if not all(math.isfinite(v) for v in (*base, marginal, conditional, band)):
        raise ValueError("Grid coefficients must be finite")
    if recovery <= 0 or marginal <= 0 or conditional <= 0 or not 0 < band < 0.5:
        raise ValueError("Full-model search requires positive gains and a nonzero reference band")
    return {
        "name": f"r{recent:g}_h{recovery:g}_p{pop:g}_m{marginal:g}_c{conditional:g}_b{band:g}",
        "recent_alpha": recent,
        "recovery_gain": recovery,
        "pop_alpha": pop,
        "marginal_gain": marginal,
        "legacy_weight": 1.0,
        "conditional_gain": conditional,
        "band": band,
    }


def make_grid(model, spec, fixed_base=False):
    """The marginal coefficient is the product lambda_den * w, represented with w=1."""
    base = spec["base"]
    residual = spec["residual"]
    if spec["primary_metric"] != "recall@20" or spec["tie_break"] != "ndcg@20":
        raise ValueError("Expected validation Recall@20 with NDCG@20 as the tie-break")
    anchor = (
        float(model.prism_recent_alpha),
        float(model._key_recon_gamma()),
        float(model.prism_pop_alpha),
    )
    combinations = (
        [anchor] if fixed_base else list(product(base["recent"], base["recovery"], base["pop"]))
    )
    # Keep the original coefficients first to break exact ties deterministically.
    if not fixed_base:
        combinations.sort(key=lambda t: not np.allclose(t, anchor, atol=1e-7))
    initial_m = min(residual["marginal"], key=lambda value: abs(value - 0.005))
    initial_c = min(residual["conditional"], key=lambda value: abs(value - 0.01))
    stage_a = [
        options(triple, initial_m, initial_c, residual["bands"][0]) for triple in combinations
    ]
    stage_b = list(product(residual["marginal"], residual["conditional"], residual["bands"]))
    return stage_a, stage_b


def base_terms(terms, option):
    score = terms["match"] + option["recent_alpha"] * terms["recent"]
    score = score + option["recovery_gain"] * terms["recovery"]
    if option["pop_alpha"]:
        score = score + option["pop_alpha"] * terms["pop"]
    return score


def add_conditional(terms, score, option):
    return score + option["conditional_gain"] * terms["conditional"][option["band"]]


def compose(terms, option):
    score = base_terms(terms, option)
    score = score + option["marginal_gain"] * option["legacy_weight"] * terms["marginal"]
    return add_conditional(terms, score, option)


@torch.no_grad()
def validate(bundle, grid, batch_size):
    """Compute each score component once per batch. Rank the entire item catalog."""
    users = np.flatnonzero(np.diff(bundle.valid.indptr))
    totals = np.zeros((len(grid), len(METRIC_KEYS)), dtype=np.float64)
    if not grid or not len(users):
        raise ValueError("Empty validation grid or validation split")
    device = bundle.config["device"]
    bands = sorted({row["band"] for row in grid})
    for start in range(0, len(users), batch_size):
        idx = users[start : start + batch_size]
        uid = torch.as_tensor(idx, dtype=torch.long, device=device)
        terms = bundle.model.ranking_terms(uid, bands)
        rows, items = [torch.as_tensor(a, device=device) for a in bundle.train[idx].nonzero()]
        ranked = []
        checks = []
        last_base = last_marginal = None
        for option in grid:
            base_key = option["recent_alpha"], option["recovery_gain"], option["pop_alpha"]
            if base_key != last_base:
                base_score = base_terms(terms, option)
                last_base, last_marginal = base_key, None
            m = option["marginal_gain"] * option["legacy_weight"]
            if m != last_marginal:
                partial = base_score + m * terms["marginal"]
                last_marginal = m
            scores = add_conditional(terms, partial, option)
            checks.append(torch.isfinite(scores).all())
            scores[rows, items] = -torch.inf
            top = scores.topk(min(20, bundle.shape[1]), dim=1)
            ranked.append(top.indices)
        if not torch.stack(checks).all():
            raise FloatingPointError("Nonfinite validation score")
        for i, order in enumerate(torch.stack(ranked).cpu().numpy()):
            totals[i] += metric_sums(order, idx, bundle.valid)
        if start == 0 or (start // batch_size + 1) % 50 == 0:
            print(
                f"Validation {min(start+batch_size,len(users))}/{len(users)} users, {len(grid)} settings",
                flush=True,
            )
        del terms, scores, ranked, base_score, partial
    return [
        {**opt, "metrics": dict(zip(METRIC_KEYS, (total / len(users)).tolist()))}
        for opt, total in zip(grid, totals)
    ]


def history_grid(best, spec):
    """Recheck history and popularity weights after choosing both residuals."""
    recent = dict.fromkeys([best["recent_alpha"], *spec["recent"]])
    popularity = dict.fromkeys([best["pop_alpha"], *spec["pop"]])
    return [
        options(
            (r, best["recovery_gain"], p),
            best["marginal_gain"],
            best["conditional_gain"],
            best["band"],
        )
        for r, p in product(recent, popularity)
    ]


def structure_grid(best, spec):
    """Compare nearby weights for the three graph-based terms together."""
    return [
        options(
            (best["recent_alpha"], best["recovery_gain"] * h, best["pop_alpha"]),
            best["marginal_gain"] * m,
            best["conditional_gain"] * c,
            best["band"],
        )
        for h, m, c in product(spec["heat"], spec["marginal"], spec["conditional"])
    ]


def unseen(grid, rows):
    seen = {row["name"] for row in rows}
    new = []
    for row in grid:
        if row["name"] not in seen:
            new.append(row)
            seen.add(row["name"])
    return new


def search(bundle, spec, batch_size, fixed_base=False):
    stage_a, residuals = make_grid(bundle.model, spec, fixed_base)
    rows = validate(bundle, stage_a, batch_size)
    best = max(rows, key=rank_key)
    base = tuple(best[k] for k in ("recent_alpha", "recovery_gain", "pop_alpha"))
    remaining = unseen([options(base, *settings) for settings in residuals], rows)
    if remaining:
        rows.extend(validate(bundle, remaining, batch_size))
    if not fixed_base:
        for key, build in (("history", history_grid), ("structure", structure_grid)):
            if key in spec:
                extra = unseen(build(max(rows, key=rank_key), spec[key]), rows)
                if extra:
                    rows.extend(validate(bundle, extra, batch_size))
    return rows


def replay_validation(bundle, selected, batch_size):
    """Verify that prediction follows the exact score used for model selection."""
    scores = evaluate_scores(
        bundle.model.score_users,
        bundle.valid,
        bundle.train,
        device=bundle.config["device"],
        batch_size=batch_size,
    )
    # Use the same absolute tolerance as the backbone checkpoint check in train.py.
    # Sparse GPU operations can change the order of nearly tied candidates.
    for metric in METRIC_KEYS:
        expected = selected["metrics"][metric]
        actual = scores[metric]
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-7):
            raise RuntimeError(f"Validation replay mismatch in {metric}: {actual} vs {expected}")
        if actual != expected:
            print(f"Validation replay {metric}: recorded={expected} replayed={actual}", flush=True)
    return scores
