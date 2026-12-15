"""Export ranked items using the selected configuration or the marginal-only baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch

from calibrate import apply_selection, assert_same_context, context_identity
from models.conditional_response import ConditionalResponseBank
from prism_runtime import SUPPORTED_DATASETS, load_bundle, sha256, write_json


def parse_user_ids(text):
    parts = text.replace(",", " ").split()
    if not parts:
        raise ValueError("At least one encoded user ID is required")
    try:
        users = list(dict.fromkeys(int(part) for part in parts))
    except ValueError as error:
        raise ValueError("User IDs must be comma- or whitespace-separated integers") from error
    if min(users) < 0:
        raise ValueError("User IDs must be nonnegative")
    return users


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument(
        "--mode",
        choices=("selected", "legacy"),
        default="selected",
        help="Use selected for the validation-selected model, or legacy for marginal-only scoring",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--users", help="Comma-separated encoded user IDs")
    group.add_argument(
        "--user-file", type=Path, help="Text file of comma/whitespace-separated user IDs"
    )
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "selected" and args.calibration_dir is None:
        parser.error("--calibration-dir is required for --mode selected")
    if min(args.topk, args.batch_size) < 1:
        parser.error("--topk and --batch-size must be positive")
    return args


@torch.no_grad()
def main():
    args = parse_args()
    torch.set_num_threads(4)
    text = args.users if args.users is not None else args.user_file.read_text(encoding="utf-8")
    users = np.asarray(parse_user_ids(text), dtype=np.int64)
    bundle = load_bundle(
        args.dataset, args.data_root, args.checkpoint, args.config, args.device, include_test=False
    )
    if users.max() >= bundle.shape[0]:
        raise ValueError(f"User IDs must be smaller than {bundle.shape[0]}")
    selected = {"name": "legacy", "legacy_weight": 1.0, "conditional_gain": 0.0}
    provenance = {"checkpoint_sha256": bundle.metadata["checkpoint_sha256"]}
    if args.mode == "selected":
        selection_path = args.calibration_dir / "selection.json"
        bank_path = args.calibration_dir / "response_bank.pt"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection.get("selection_partition") != "validation" or selection.get(
            "test_used_for_selection"
        ):
            raise ValueError("Expected a configuration selected exclusively on validation")
        identity = context_identity(bundle)
        assert_same_context(selection["source"], identity)
        if selection["bank_sha256"] != sha256(bank_path):
            raise ValueError("Response bank changed after validation selection")
        bank = ConditionalResponseBank.from_export(
            torch.load(bank_path, map_location="cpu", weights_only=True),
            device=args.device,
        )
        assert_same_context(bank.metadata["source"], identity)
        selected = selection["selected"]
        apply_selection(bundle.model, bank, selected)
        provenance.update(
            selection_sha256=sha256(selection_path), bank_sha256=selection["bank_sha256"]
        )
    history = (bundle.train + bundle.valid).tocsr()
    records = []
    width = min(args.topk, bundle.shape[1])
    for start in range(0, len(users), args.batch_size):
        indices = users[start : start + args.batch_size]
        uid = torch.as_tensor(indices, dtype=torch.long, device=bundle.config["device"])
        scores = bundle.model.score_users(uid)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("The model returned nonfinite unmasked scores")
        rows, items = history[indices].nonzero()
        scores[
            torch.as_tensor(rows, device=scores.device),
            torch.as_tensor(items, device=scores.device),
        ] = -torch.inf
        values, ranked = scores.topk(width, dim=1)
        values, ranked = values.cpu().numpy(), ranked.cpu().numpy()
        for user, item_ids, item_scores in zip(indices, ranked, values):
            available = np.isfinite(item_scores)
            records.append(
                {
                    "user_id": int(user),
                    "item_ids": item_ids[available].tolist(),
                    "scores": item_scores[available].astype(float).tolist(),
                }
            )
    write_json(
        args.output,
        {
            "dataset": args.dataset,
            "mode": args.mode,
            "selected": selected,
            "query_visible_splits": [0],
            "history_mask_splits": [0, 1],
            "requested_topk": args.topk,
            "ids": "encoded dataset IDs",
            "provenance": provenance,
            "recommendations": records,
        },
    )
    print(f"Saved recommendations for {len(records)} users to {args.output}", flush=True)


if __name__ == "__main__":
    main()
