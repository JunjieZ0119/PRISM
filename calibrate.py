"""Fit the response bank, select on validation, then evaluate a locked configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch

from models.conditional_response import ConditionalResponseBank
from validation_search import rank_key, replay_validation, search
from prism_runtime import (
    METRIC_KEYS,
    SUPPORTED_DATASETS,
    evaluate_scores,
    load_bundle,
    metric_sums,
    sha256,
    write_json,
)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def comma_floats(value):
    result = [float(part) for part in value.split(",")]
    if not result or not all(np.isfinite(result)):
        raise argparse.ArgumentTypeError("Expected finite comma-separated numbers")
    return result


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def context_identity(bundle):
    config = bundle.config
    data = Path(config["data_path"]) / config["dataset"]
    effective = {
        key: value
        for key, value in config.items()
        if key not in ("data_path", "device", "gpu_id", "use_gpu", "eval_batch_size")
    }
    configuration_hash = hashlib.sha256(
        json.dumps(effective, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return {
        **bundle.metadata,
        "shape": list(bundle.shape),
        "configuration_sha256": configuration_hash,
        "feature_sha256": {
            name: sha256(data / config[name])
            for name in ("vision_feature_file", "text_feature_file")
        },
        "graph_sha256": {path.name: sha256(path) for path in sorted(data.glob("*_adj_*.pt"))},
        "response_configuration": {
            name: config.get(name)
            for name in (
                "prism_key_recon_view",
                "prism_key_recon_order",
                "prism_key_recon_heat_beta",
                "prism_recent_k",
                "prfd_lift_scale",
            )
        },
    }


def assert_same_context(record, current):
    for name in (
        "dataset",
        "checkpoint_sha256",
        "interaction_sha256",
        "shape",
        "query_visible_splits",
        "response_configuration",
        "configuration_sha256",
        "feature_sha256",
        "graph_sha256",
    ):
        if record.get(name) != current.get(name):
            raise ValueError(f"Saved artifact has a different {name}; rebuild it.")


def candidates(args):
    grid = [
        {
            "name": "legacy",
            "legacy_weight": 1.0,
            "conditional_gain": 0.0,
            "band": float(args.bands[0]),
        }
    ]
    for band in args.bands:
        for weight in args.legacy_weights:
            for gain in args.gains:
                if gain <= 0 or not 0 <= weight <= 1:
                    raise ValueError(
                        "Use positive conditional gains and marginal weights in [0, 1]."
                    )
                grid.append(
                    {
                        "name": f"conditional_b{band:g}_w{weight:g}_g{gain:g}",
                        "legacy_weight": weight,
                        "conditional_gain": gain,
                        "band": band,
                    }
                )
    return grid


@torch.no_grad()
def evaluate_grid(bundle, grid, batch_size=256):
    model = bundle.model
    targets, history = bundle.valid, bundle.train
    users = np.flatnonzero(np.diff(targets.indptr))
    totals = np.zeros((len(grid), len(METRIC_KEYS)), dtype=np.float64)
    device = bundle.config["device"]
    bands = sorted({row["band"] for row in grid if row["conditional_gain"] > 0})
    started = time.perf_counter()
    for start in range(0, len(users), batch_size):
        indices = users[start : start + batch_size]
        uid = torch.as_tensor(indices, dtype=torch.long, device=device)
        base, legacy, conditional = model.conditional_score_components(uid, bands)
        row, item = history[indices].nonzero()
        row = torch.as_tensor(row, device=device)
        item = torch.as_tensor(item, device=device)
        for index, option in enumerate(grid):
            if option["conditional_gain"] == 0:
                scores = base + model.prfd_gain * legacy
            else:
                scores = (
                    base
                    + model.prfd_gain * option["legacy_weight"] * legacy
                    + option["conditional_gain"] * conditional[option["band"]]
                )
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite scores for {option['name']}")
            scores[row, item] = -torch.inf
            ranked = scores.topk(min(20, bundle.shape[1]), dim=1).indices.cpu().numpy()
            totals[index] += metric_sums(ranked, indices, targets)
        if start == 0 or (start // batch_size + 1) % 40 == 0:
            log(
                f"validation {min(start + batch_size, len(users))}/{len(users)} users, "
                f"{len(grid)} configurations, {time.perf_counter() - started:.1f}s"
            )
    return [
        {**option, "metrics": dict(zip(METRIC_KEYS, (values / len(users)).tolist()))}
        for option, values in zip(grid, totals)
    ]


def select_configuration(rows):
    if not rows:
        raise ValueError("Missing validation candidates")
    return max(rows, key=rank_key), len(rows)


def apply_selection(model, bank, selected):
    if "marginal_gain" in selected:
        model.set_prfd_gain(selected["marginal_gain"])
        model.set_recovery_gain(selected["recovery_gain"])
        model.prism_recent_alpha = selected["recent_alpha"]
        model.prism_pop_alpha = selected["pop_alpha"]
    model.set_conditional_response(
        bank,
        gain=selected["conditional_gain"],
        legacy_weight=selected["legacy_weight"],
        band=selected["band"],
    )


def timed_evaluation(scorer, targets, history, device, batch_size):
    synchronize(device)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    values = evaluate_scores(scorer, targets, history, device=device, batch_size=batch_size)
    synchronize(device)
    return {
        "metrics": values,
        "wall_seconds": time.perf_counter() - started,
        "peak_torch_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 2**30
            if torch.device(device).type == "cuda"
            else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("fit", "validate", "test", "all"), default="all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--fit-batch-size", type=int, default=128)
    parser.add_argument("--group-bins", type=int, default=2)
    parser.add_argument("--fit-cap", type=int, default=256)
    parser.add_argument("--calibration-cap", type=int, default=128)
    parser.add_argument("--shrinkage", type=float, default=0.1)
    parser.add_argument("--variance-floor", type=float, default=1e-6)
    parser.add_argument("--reference-seed", type=int, default=20261130)
    parser.add_argument("--bands", type=comma_floats, default=[0.0, 0.1, 0.2])
    parser.add_argument(
        "--gains", type=comma_floats, default=[0.0025, 0.005, 0.01, 0.025, 0.05, 0.1]
    )
    parser.add_argument("--legacy-weights", type=comma_floats, default=[0.0, 0.5, 1.0])
    parser.add_argument(
        "--search",
        choices=("joint", "fixed", "original"),
        default="joint",
        help="Select full-model coefficients, keep the base fixed, or use the original grid",
    )
    parser.add_argument(
        "--grid", type=Path, default=Path(__file__).parent / "configs" / "validation.json"
    )
    args = parser.parse_args()
    if args.stage in ("all", "validate") and (args.output / "selection.json").exists():
        parser.error("Use a new output directory for a new validation search")
    spec = None
    if args.search != "original":
        spec = json.loads(args.grid.read_text(encoding="utf-8"))
        args.bands = list(map(float, spec["residual"]["bands"]))
    if args.batch_size < 1 or args.fit_batch_size < 1:
        parser.error("Batch sizes must be positive")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("fit", "validate", "all") and (args.output / "test.json").exists():
        raise RuntimeError(
            "This run already has test results. Do not retune against this test run."
        )
    bank_path = args.output / "response_bank.pt"
    if args.stage in ("fit", "all") and bank_path.exists():
        raise FileExistsError(
            "Bank already exists. Use --stage validate/test or a new run directory."
        )
    write_json(args.output / f"invocation_{args.stage}.json", vars(args))
    log(f"loading frozen {args.dataset} checkpoint")
    bundle = load_bundle(
        args.dataset,
        args.data_root,
        args.checkpoint,
        args.config,
        args.device,
        include_test=args.stage in ("test", "all"),
    )
    identity = context_identity(bundle)
    log(f"loaded {bundle.shape[0]} users, {bundle.shape[1]} items")
    if args.stage in ("fit", "all"):
        bank = ConditionalResponseBank(
            order=bundle.model.prism_key_recon_order,
            group_bins=args.group_bins,
            fit_cap=args.fit_cap,
            calibration_cap=args.calibration_cap,
            shrinkage=args.shrinkage,
            variance_floor=args.variance_floor,
            reference_seed=args.reference_seed,
        )
        started = time.perf_counter()
        log("fitting cross-fitted, train-visible conditional background")
        bank.fit(
            bundle.model.log_order_responses,
            bundle.history_lengths,
            bundle.mean_query_popularity,
            active=bundle.history_lengths > 0,
            batch_size=args.fit_batch_size,
            bands=tuple(args.bands),
            progress=lambda record: log(
                f"background target-fold={record['target_fold']} group={record['group']} "
                f"fit={len(record['fit_users'])} calibration={len(record['calibration_users'])}"
            ),
        )
        synchronize(args.device)
        bank.metadata["source"] = identity
        bank.metadata["fit_seconds"] = time.perf_counter() - started
        torch.save(bank.export_state(), bank_path)
        write_json(args.output / "bank_metadata.json", bank.metadata)
        log(f"background fitted in {bank.metadata['fit_seconds']:.1f}s")
    else:
        bank = ConditionalResponseBank.from_export(
            torch.load(bank_path, map_location="cpu", weights_only=True)
        )
        assert_same_context(bank.metadata["source"], identity)
    bank = bank.to(args.device)
    bundle.model.set_conditional_response(bank, gain=0.0, band=float(bank.band_values[0]))
    if args.stage == "fit":
        return
    if args.stage in ("validate", "all"):
        grid = candidates(args) if args.search == "original" else None
        write_json(
            args.output / "search_plan.json",
            {
                "mode": args.search,
                "selection_partition": "validation",
                "criteria": ["recall@20", "ndcg@20", "first candidate"],
                "query_visible_splits": [0],
                "candidates": grid if grid else spec,
                "backbone_training_seeds": 1,
            },
        )
        if grid:
            rows = evaluate_grid(bundle, grid, args.batch_size)
        else:
            rows = search(bundle, spec, args.batch_size, fixed_base=args.search == "fixed")
        winner, eligible_count = select_configuration(rows)
        apply_selection(bundle.model, bank, winner)
        verified = replay_validation(bundle, winner, args.batch_size)
        write_json(args.output / "validation.json", rows)
        selection = {
            "source": identity,
            "bank_sha256": sha256(bank_path),
            "selection_partition": "validation",
            "selected": winner,
            "validation_replay": verified,
            "search": args.search,
            "eligible_candidates": eligible_count,
            "candidate_count": len(rows),
            "test_used_for_selection": False,
            "fallback_used": winner["name"] == "legacy",
        }
        write_json(args.output / "selection.json", selection)
        log(f"Validation winner: {winner['name']} {winner['metrics']}")
    if args.stage == "validate":
        return
    selection_path = args.output / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    assert_same_context(selection["source"], identity)
    recorded = json.loads((args.output / "validation.json").read_text(encoding="utf-8"))
    best, count = select_configuration(recorded)
    if (
        selection["search"] != args.search
        or selection["selected"] != best
        or selection["candidate_count"] != count
    ):
        raise ValueError("Stored selection does not match the validation search")
    if selection["bank_sha256"] != sha256(bank_path):
        raise ValueError("Response bank changed after validation selection")
    if (args.output / "test.json").exists():
        raise FileExistsError("A locked test evaluation already exists")
    if selection.get("selection_partition") != "validation" or selection.get(
        "test_used_for_selection"
    ):
        raise ValueError("Expected a validation-only selection")
    apply_selection(bundle.model, bank, selection["selected"])
    if args.stage == "test":
        replay_validation(bundle, selection["selected"], args.batch_size)
    chosen = timed_evaluation(
        bundle.model.score_users,
        bundle.test,
        bundle.train + bundle.valid,
        args.device,
        args.batch_size,
    )
    report = {
        "dataset": args.dataset,
        "protocol": "train_only",
        "backbone_training_splits": [0],
        "test_mask_splits": [0, 1],
        "source": identity,
        "selection_sha256": sha256(selection_path),
        "selected": selection["selected"],
        "selected_result": chosen,
        "test_used_for_selection": False,
        "fallback_used": selection["fallback_used"],
        "scope": "full ranking with validation-selected coefficients",
    }
    write_json(args.output / "test.json", report)
    log(f"Selected test metrics {chosen['metrics']}")


if __name__ == "__main__":
    main()
