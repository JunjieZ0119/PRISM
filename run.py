"""Train PRISM, select on validation and evaluate the selected checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

from prepare_data import DATASETS, ROOT, prepare
from select_model import read, run, validate_training


def rank(candidate):
    scores = candidate["validation"]
    return scores["recall@20"], scores["ndcg@20"]


def profiles_for(dataset):
    """Select the search space independently for each dataset."""
    return read(ROOT / "configs/backbones.json")["datasets"][dataset]


def check_selection(folder, dataset, seed):
    """Verify the validation choice and training history before opening test targets."""
    plan = read(folder / "plan.json")
    chosen = read(folder / "backbone_selection.json")
    options = chosen["candidates"]
    winner = max(plan["backbone_order"], key=lambda name: rank(options[name]))
    if (
        plan["dataset"] != dataset
        or plan["seed"] != seed
        or plan["input_sha256"] != read(ROOT / "datasets/manifest.json")[dataset]["files"]
        or chosen["test_used_for_selection"] is not False
        or chosen["selected"] != winner
    ):
        raise ValueError("Saved validation plan or backbone selection is inconsistent")
    best = folder / "backbones" / winner
    checkpoint = validate_training(best, seed)
    protocol = read(best / "protocol.json")
    selection = read(folder / "calibration/selection.json")
    source = selection["source"]
    if (
        checkpoint != options[winner]
        or protocol["dataset"] != dataset
        or protocol["seed"] != seed
        or protocol["backbone_training_splits"] != [0]
        or protocol["query_visible_splits"] != [0]
        or protocol["validation_mask_splits"] != [0]
        or protocol["test_mask_splits"] != [0, 1]
        or protocol["test_used_for_selection"] is not False
        or selection["selection_partition"] != "validation"
        or selection["test_used_for_selection"] is not False
        or selection["search"] != plan["phase_2"]
        or source["dataset"] != dataset
        or source["query_visible_splits"] != [0]
        or source.get("backbone_training_splits", [0]) != [0]
        or source["checkpoint_seed"] != seed
        or source["checkpoint_epoch"] != checkpoint["selected_epoch"]
        or source["checkpoint_sha256"] != checkpoint["checkpoint_sha256"]
    ):
        raise ValueError("Expected a validation-selected model fitted only on training data")
    return best, selection


def evaluate(folder, dataset, args):
    best, selection = check_selection(folder, dataset, args.seed)
    cal = folder / "calibration"
    test = cal / "test.json"
    frozen = [
        "--dataset",
        dataset,
        "--data-root",
        args.data_root,
        "--device",
        args.device,
        "--checkpoint",
        best / "best.pt",
        "--config",
        best / "config.json",
    ]
    if not test.exists():
        prepare(dataset, args.data_root)
        run(
            "calibrate.py",
            *frozen,
            "--search",
            selection["search"],
            "--output",
            cal,
            "--stage",
            "test",
        )
    elif not args.resume:
        raise FileExistsError(f"{test} exists. Use --resume to read its results.")
    else:
        print(f"Reading saved test results from {test}", flush=True)
    report = read(test)
    digest = hashlib.sha256((cal / "selection.json").read_bytes()).hexdigest()
    if (
        report["protocol"] != "train_only"
        or report["dataset"] != dataset
        or report["source"] != selection["source"]
        or report["selection_sha256"] != digest
        or report["selected"] != selection["selected"]
        or report["backbone_training_splits"] != [0]
        or report["test_mask_splits"] != [0, 1]
        or report["test_used_for_selection"] is not False
    ):
        raise ValueError("Test report does not match the selected checkpoint and protocol")
    print(dataset, "test", report["selected_result"]["metrics"], flush=True)
    if args.users:
        run(
            "predict.py",
            *frozen,
            "--calibration-dir",
            cal,
            "--mode",
            "selected",
            "--users",
            args.users,
            "--output",
            folder / "recommendations.json",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=DATASETS, help="Run one dataset or all four by default."
    )
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--device", help="cuda or cpu. Auto-detect when omitted.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output",
        "--selection-root",
        type=Path,
        default=ROOT / "benchmark_runs",
        help="Root folder containing <seed>/<dataset> runs.",
    )
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validation-only", action="store_true", help="Stop before testing.")
    mode.add_argument(
        "--from-selection",
        action="store_true",
        help="Evaluate existing validation choices without further training or search.",
    )
    parser.add_argument("--users", help="Export recommendations for comma-separated user IDs.")
    args = parser.parse_args()
    if args.users and (not args.dataset or args.validation_only):
        parser.error("--users requires one dataset and a final model.")
    args.device = (
        args.device
        or subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import torch;print('cuda' if torch.cuda.is_available() else 'cpu')",
            ],
            text=True,
        ).strip()
    )
    root = args.output / str(args.seed)
    requested = [args.dataset] if args.dataset else list(DATASETS)
    stages = [] if args.from_selection else requested
    for dataset in stages:
        folder = root / dataset
        profiles = profiles_for(dataset)
        if args.resume and (folder / "calibration/test.json").is_file():
            plan = read(folder / "plan.json")
            if (
                plan["backbone_order"] != profiles
                or plan["phase_2"] != "joint"
                or plan["score_grid"] != read(ROOT / "configs/validation.json")
            ):
                parser.error(f"Unexpected search plan in {folder}")
            if args.validation_only:
                check_selection(folder, dataset, args.seed)
            continue
        print("Validation", dataset, *profiles, flush=True)
        run(
            "select_model.py",
            "--dataset",
            dataset,
            "--device",
            args.device,
            "--data-root",
            args.data_root,
            "--seed",
            args.seed,
            "--output",
            folder,
            "--backbones",
            *profiles,
            "--search",
            "joint",
            *(["--resume"] if args.resume else []),
        )
    if args.validation_only:
        return
    for dataset in requested:
        folder = root / dataset
        if not (folder / "calibration/selection.json").is_file():
            parser.error(f"Missing validation selection for {dataset} in {folder}")
        evaluate(folder, dataset, args)


if __name__ == "__main__":
    main()
