"""Train the PRISM backbone with validation-only model selection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch

from models.PRFD import PRFD
from prism_runtime import (
    Bundle,
    SUPPORTED_DATASETS,
    evaluate_scores,
    load_config,
    prepare_stage,
    read_frame,
    sha256,
    to_csr,
    write_json,
)
from utils.dataloader import EncodedDataset, TrainDataLoader
from utils.utils import init_seed


def select_validation_result(results):
    if not results:
        raise ValueError("No validation results")
    return max(results.items(), key=lambda entry: (entry[1]["recall@20"], entry[1]["ndcg@20"]))


def train_epoch(model, loader, optimizer):
    model.train()
    loader.pretrain_setup()
    losses = []
    for interaction in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = model.calculate_loss(interaction)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, help="Override the configured training seed")
    parser.add_argument("--epochs", "--max-epochs", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument(
        "--eval-start",
        type=int,
        default=1,
        help="Skip scheduled validations before this epoch. Always validate the final epoch.",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Verify the best checkpoint on validation data and skip test evaluation",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--gains", type=float, nargs="+", help="Marginal gains to validate")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args(argv)


def resolve_training_options(args, config):
    """Use explicit CLI overrides, falling back to the loaded configuration."""
    if args.seed is None:
        args.seed = int(config["seed"])
    if args.batch_size is None:
        args.batch_size = int(config["train_batch_size"])
    if args.eval_batch_size is None:
        args.eval_batch_size = int(config["eval_batch_size"])
    if args.gains is None:
        gains = config.get("gains", config["prfd_gain"])
        args.gains = [float(x) for x in gains] if isinstance(gains, list) else [float(gains)]
    if (
        args.epochs < 0
        or min(
            args.eval_start, args.eval_every, args.patience, args.batch_size, args.eval_batch_size
        )
        < 1
    ):
        raise ValueError("Epochs must be nonnegative and intervals/batch sizes positive")
    if args.epochs and args.eval_start > args.epochs:
        raise ValueError("--eval-start cannot exceed the number of training epochs")
    if not args.gains or not all(np.isfinite(gain) and gain >= 0 for gain in args.gains):
        raise ValueError("Response gains must be finite and nonnegative")
    config.update(
        seed=args.seed,
        train_batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        prfd_gain=float(args.gains[0]),
    )


def should_validate(epoch, args):
    return epoch == args.epochs or (epoch >= args.eval_start and epoch % args.eval_every == 0)


def main():
    args = parse_args()
    config = load_config(args.config, args.dataset, args.data_root, args.device)
    resolve_training_options(args, config)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(
        (args.output / name).exists() for name in ("best.pt", "history.jsonl", "completion.json")
    ):
        raise FileExistsError("Use a new output directory to preserve previous runs")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    init_seed(args.seed)
    frame, shape = read_frame(config)
    if args.validation_only:
        frame = frame[frame.x_label != 2]
    train, valid = (to_csr(frame[frame.x_label == label], shape) for label in (0, 1))
    test = None if args.validation_only else to_csr(frame[frame.x_label == 2], shape)
    if not train.nnz or not valid.nnz or (test is not None and not test.nnz):
        raise ValueError("All partitions used in this run must be nonempty")
    training_frame = frame[frame.x_label == 0][["userID", "itemID"]].copy()
    loader = TrainDataLoader(
        config, EncodedDataset(training_frame, *shape), batch_size=args.batch_size, shuffle=True
    )
    for history in loader.history_items_per_u.values():
        if len(history) == len(loader.all_items):
            raise ValueError("A training user has no available negative item")
    model = PRFD(config, loader).to(config["device"])
    bundle = Bundle(model, config, frame, shape, train, valid, test)
    prepare_stage(bundle, visible_splits=(0,), prepare_scoring=False)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    schedule = config["learning_rate_scheduler"]
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=int(schedule[1]), gamma=float(schedule[0])
    )
    write_json(args.output / "config.json", config)
    write_json(
        args.output / "protocol.json",
        {
            "dataset": args.dataset,
            "seed": args.seed,
            "shape": shape,
            "train_interactions": int(train.nnz),
            "validation_interactions": int(valid.nnz),
            "test_interactions": None if args.validation_only else int(test.nnz),
            "validation_only": args.validation_only,
            "eval_start": args.eval_start,
            "eval_every": args.eval_every,
            "backbone_training_splits": [0],
            "query_visible_splits": [0],
            "validation_mask_splits": [0],
            "test_mask_splits": [0, 1],
            "selection": "validation Recall@20, NDCG@20 tie-break",
            "candidate_gains": args.gains,
            "test_used_for_selection": False,
            "response_module": "Backbone and marginal adjustment",
        },
    )
    started, best_key, stale = perf_counter(), (-float("inf"), -float("inf")), 0
    epoch_values = [0] if args.epochs == 0 else range(1, args.epochs + 1)
    for epoch in epoch_values:
        loss = None
        if epoch:
            model.pre_epoch_processing()
            loss = train_epoch(model, loader, optimizer)
            scheduler.step()
        if not should_validate(epoch, args):
            continue
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        model.prepare_prfd_context()
        results = {}
        for gain in args.gains:
            results[float(gain)] = evaluate_scores(
                lambda users, value=float(gain): model.score_users(users, gain=value),
                valid,
                train,
                device=config["device"],
                batch_size=args.eval_batch_size,
            )
        model.clear_prfd_context()
        gain, validation = select_validation_result(results)
        row = {
            "epoch": epoch,
            "loss": loss,
            "gain": gain,
            "validation": validation,
            "seconds": perf_counter() - started,
        }
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        key = validation["recall@20"], validation["ndcg@20"]
        if key > best_key:
            best_key, stale = key, 0
            payload = {
                "format_version": 1,
                "backbone_training_splits": [0],
                "query_visible_splits": [0],
                "model": "PRISM",
                "dataset": args.dataset,
                "seed": args.seed,
                "epoch": epoch,
                "structural_gain": gain,
                "validation": validation,
                "config": {**config, "device": str(config["device"])},
                "state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            }
            temporary = args.output / "best.tmp"
            torch.save(payload, temporary)
            del payload
            temporary.replace(args.output / "best.pt")
            write_json(args.output / "selection.json", row)
        else:
            stale += 1
        if stale >= args.patience:
            break
    del scheduler, optimizer
    checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state"], strict=True)
    model.set_prfd_gain(checkpoint["structural_gain"])
    model.eval()
    model.prepare_prfd_context()
    validation = evaluate_scores(
        model.score_users, valid, train, config["device"], args.eval_batch_size
    )
    if max(abs(validation[key] - checkpoint["validation"][key]) for key in validation) > 1e-7:
        raise RuntimeError("Selected checkpoint does not reproduce its validation result")
    metrics = {"validation": validation}
    if not args.validation_only:
        metrics["test"] = evaluate_scores(
            model.score_users, test, train + valid, config["device"], args.eval_batch_size
        )
    write_json(
        args.output / "completion.json",
        {
            "complete": True,
            "selected_epoch": checkpoint["epoch"],
            "selected_gain": checkpoint["structural_gain"],
            **metrics,
            "seed": args.seed,
            "validation_only": args.validation_only,
            "checkpoint_sha256": sha256(args.output / "best.pt"),
            "seconds": perf_counter() - started,
            "training_seed_count": 1,
            "test_used_for_selection": False,
        },
    )
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
