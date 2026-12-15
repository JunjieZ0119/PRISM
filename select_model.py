"""Run a single seed. All candidates see training and validation rows only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

from prepare_data import DATASETS, ROOT, prepare


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fp:
        json.dump(value, fp, indent=2)


def run(script, *args):
    cmd = [sys.executable, str(ROOT / script), *map(str, args)]
    print("Running", script, *args, flush=True)
    subprocess.run(cmd, check=True)


def validate_training(path, requested):
    # Never compare checkpoints with test scores.
    info = read(path / "completion.json")
    if not info["validation_only"] or "test" in info or info["test_used_for_selection"]:
        raise ValueError("Expected a validation-only training run")
    if not info["complete"] or info["seed"] != requested:
        raise ValueError("Seed or run status mismatch")
    with (path / "best.pt").open("rb") as stream:
        digest = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    if digest.hexdigest() != info["checkpoint_sha256"]:
        raise ValueError("Invalid checkpoint")
    return {key: info[key] for key in ("validation", "selected_epoch", "checkpoint_sha256")}


def training_schedule(schedules, profile, args):
    """Explicit command-line limits take precedence over profile defaults."""
    settings = dict(schedules.get(profile, schedules["default"]))
    for name in settings:
        value = getattr(args, name)
        if value is not None:
            settings[name] = value
    if min(settings.values()) < 1:
        raise ValueError("Training limits must be positive")
    settings["eval_start"] = min(settings["eval_start"], settings["epochs"])
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--device", help="Use cuda or cpu. Automatic when omitted.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, help="Override the default YAML settings")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--eval-every", type=int)
    parser.add_argument("--eval-start", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--backbones", nargs="+", default=["default"], help="Profiles in configs/backbones.json"
    )
    parser.add_argument("--search", choices=["joint", "fixed", "original"], default="joint")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed stages of exactly the same validation plan",
    )
    args = parser.parse_args()
    spec = read(ROOT / "configs" / "backbones.json")
    profiles = spec["profiles"]
    if any(x not in profiles for x in args.backbones) or len(set(args.backbones)) != len(
        args.backbones
    ):
        parser.error(f"Specify distinct profiles from {list(profiles)}")
    schedules = {name: training_schedule(spec["schedules"], name, args) for name in args.backbones}
    defaults = yaml.safe_load((ROOT / "configs" / "prism.yaml").read_text(encoding="utf8"))
    overrides = yaml.safe_load(args.config.read_text(encoding="utf8")) if args.config else {}
    if not isinstance(overrides, dict):
        parser.error("Expected a mapping of model settings")
    seed = int(overrides.get("seed", defaults["seed"])) if args.seed is None else args.seed
    if args.device is None:
        # Query the accelerator in a separate process to free its resources before training.
        args.device = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import torch;print('cuda' if torch.cuda.is_available() else 'cpu')",
            ],
            text=True,
        ).strip()
    output = args.output or ROOT / "runs" / args.dataset / str(seed)
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not args.resume)):
        parser.error(f"{output} exists. Choose a fresh --output or resume a completed stage.")
    prepare(args.dataset, args.data_root)
    common = ["--dataset", args.dataset, "--data-root", args.data_root, "--device", args.device]
    chosen = {name: {**overrides, **profiles[name]} for name in args.backbones}
    cal = output / "calibration"
    plan = {
        "dataset": args.dataset,
        "seed": seed,
        "device": args.device,
        "backbone_order": args.backbones,
        "backbones": chosen,
        "defaults": defaults,
        "schedules": schedules,
        "phase_1": "validation recall@20, then ndcg@20, then first profile",
        "phase_2": args.search,
        "score_grid": read(ROOT / "configs" / "validation.json"),
        "input_sha256": read(ROOT / "datasets" / "manifest.json")[args.dataset]["files"],
    }
    if args.resume and output.is_dir() and any(output.iterdir()):
        if not (output / "plan.json").exists():
            parser.error("Cannot resume a run without its original plan")
        if read(output / "plan.json") != plan:
            parser.error("The stored validation plan differs. Start a separate run.")
    else:
        save(output / "plan.json", plan)
    if (cal / "test.json").exists():
        parser.error("A test result already exists for this run.")
    scores = {}
    for name, values in chosen.items():
        out = output / "backbones" / name
        config = output / "settings" / (name + ".json")
        if not config.exists():
            save(config, values)
        elif read(config) != values:
            parser.error("Stored settings do not match the current plan")
        if not (out / "completion.json").exists():
            run(
                "train.py",
                *common,
                "--seed",
                seed,
                "--epochs",
                schedules[name]["epochs"],
                "--eval-start",
                schedules[name]["eval_start"],
                "--eval-every",
                schedules[name]["eval_every"],
                "--patience",
                schedules[name]["patience"],
                "--config",
                config,
                "--output",
                out,
                "--validation-only",
            )
        scores[name] = validate_training(out, seed)
    winner = max(
        scores,
        key=lambda name: (
            scores[name]["validation"]["recall@20"],
            scores[name]["validation"]["ndcg@20"],
        ),
    )
    selected = {"selected": winner, "candidates": scores, "test_used_for_selection": False}
    if not (output / "backbone_selection.json").exists():
        save(output / "backbone_selection.json", selected)
    elif read(output / "backbone_selection.json") != selected:
        raise RuntimeError("The selected backbone has changed")
    best = output / "backbones" / winner
    frozen = [*common, "--checkpoint", best / "best.pt", "--config", best / "config.json"]
    scoring = [*frozen, "--search", args.search, "--output", cal]
    if not (cal / "response_bank.pt").exists():
        run("calibrate.py", *scoring, "--stage", "fit")
    if not (cal / "selection.json").exists():
        run("calibrate.py", *scoring, "--stage", "validate")
    print("Frozen validation selection:", read(cal / "selection.json")["selected"], flush=True)


if __name__ == "__main__":
    main()
