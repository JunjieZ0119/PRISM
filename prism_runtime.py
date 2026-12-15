"""Portable data, checkpoint, and full-ranking evaluation utilities."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from scipy import sparse
import torch
import yaml

from models.PRFD import PRFD
from utils.dataloader import EncodedDataset, EncodedLoader
from prepare_data import DATASETS as SUPPORTED_DATASETS

METRIC_KEYS = ("recall@10", "ndcg@10", "recall@20", "ndcg@20")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf-8",
    )


def dataset_directory(data_root, dataset):
    root = Path(data_root).expanduser().resolve()
    directory = root if (root / f"{dataset}.inter").is_file() else root / dataset
    if not (directory / f"{dataset}.inter").is_file():
        raise FileNotFoundError(f"Missing encoded interactions: {directory / (dataset + '.inter')}")
    return directory


def load_config(config_path, dataset, data_root, device="cuda"):
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset!r}")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu explicitly.")
    defaults = Path(__file__).resolve().parent / "configs" / "prism.yaml"
    cfg = yaml.safe_load(defaults.read_text(encoding="utf-8"))
    if config_path is not None:
        config_path = Path(config_path)
        if config_path.suffix.lower() == ".json":
            supplied = json.loads(config_path.read_text(encoding="utf-8"))
        else:
            supplied = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(supplied, dict):
            raise ValueError("Configuration must be a JSON/YAML mapping")
        cfg.update(supplied)
    directory = dataset_directory(data_root, dataset)
    cfg.update(
        model="PRISM",
        dataset=dataset,
        data_path=str(directory.parent) + os.sep,
        USER_ID_FIELD="userID",
        ITEM_ID_FIELD="itemID",
        TIME_FIELD="timestamp",
        inter_splitting_label="x_label",
        inter_file_name=f"{dataset}.inter",
        vision_feature_file="image_feat.npy",
        text_feature_file="text_feat.npy",
        field_separator="\t",
        topk=[10, 20],
        save_recommended_topk=False,
        use_gpu=selected_device.type == "cuda",
        gpu_id=selected_device.index or 0,
    )
    cfg["device"] = selected_device
    return cfg


def read_frame(config):
    directory = Path(config["data_path"]) / config["dataset"]
    frame = pd.read_csv(directory / config["inter_file_name"], sep=config["field_separator"])
    required = {"userID", "itemID", "timestamp", "x_label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Interactions require columns {sorted(required)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Interactions must be nonempty and have no missing required fields")
    for name in ("userID", "itemID", "x_label"):
        values = pd.to_numeric(frame[name], errors="raise").to_numpy()
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{name} must contain integers")
        frame[name] = values.astype(np.int64)
    if (frame[["userID", "itemID"]] < 0).any().any():
        raise ValueError("User/item IDs must be nonnegative")
    if not set(frame.x_label.unique()).issubset({0, 1, 2}):
        raise ValueError("x_label must be 0=train, 1=validation, 2=test")
    if frame.duplicated(["userID", "itemID"]).any():
        raise ValueError(
            "Duplicate user-item pairs, including cross-split overlap, are unsupported"
        )
    shape = (int(frame.userID.max()) + 1, int(frame.itemID.max()) + 1)
    for filename in (config["vision_feature_file"], config["text_feature_file"]):
        array = np.load(directory / filename, mmap_mode="r", allow_pickle=False)
        if array.ndim != 2 or array.shape[0] != shape[1]:
            raise ValueError(f"{filename} must have one feature row per encoded item")
    return frame, shape


def to_csr(frame, shape):
    return sparse.csr_matrix(
        (np.ones(len(frame), dtype=np.bool_), (frame.userID, frame.itemID)), shape=shape
    )


def recent_context(frame, n_users, n_items, k=5, visible_splits=(0,)):
    if tuple(visible_splits) != (0,):
        raise ValueError("Queries and reference statistics require training interactions only")
    if int(k) < 1:
        raise ValueError("Recent-history length must be positive")
    visible = frame[frame.x_label == 0].copy()
    recent = visible.sort_values(["userID", "timestamp"], ascending=[True, False])
    items = np.zeros((n_users, int(k)), dtype=np.int64)
    weights = np.zeros((n_users, int(k)), dtype=np.float32)
    for user, group in recent.groupby("userID", sort=False):
        selected = group.itemID.to_numpy(dtype=np.int64)[: int(k)]
        items[int(user), : len(selected)] = selected
        weights[int(user), : len(selected)] = np.ones(len(selected), dtype=np.float32) / len(
            selected
        )
    popularity = np.bincount(visible.itemID.to_numpy(), minlength=n_items).astype(np.float32)
    prior = np.log1p(popularity)
    if prior.std() > 0:
        prior = (prior - prior.mean()) / (prior.std() + 1e-8)
    lengths = np.bincount(visible.userID.to_numpy(), minlength=n_users)
    mean_popularity = (popularity[items] * weights).sum(axis=1, dtype=np.float64)
    return items, weights, prior, popularity, lengths, mean_popularity


@dataclass
class Bundle:
    model: PRFD
    config: dict
    frame: pd.DataFrame
    shape: tuple
    train: sparse.csr_matrix
    valid: sparse.csr_matrix
    test: sparse.csr_matrix | None
    items: np.ndarray | None = None
    weights: np.ndarray | None = None
    prior: np.ndarray | None = None
    popularity: np.ndarray | None = None
    history_lengths: np.ndarray | None = None
    mean_query_popularity: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)


@torch.no_grad()
def prepare_stage(bundle, visible_splits=(0,), population_batch_size=512, prepare_scoring=True):
    values = recent_context(
        bundle.frame, *bundle.shape, int(bundle.config.get("prism_recent_k", 5)), visible_splits
    )
    (
        bundle.items,
        bundle.weights,
        bundle.prior,
        bundle.popularity,
        bundle.history_lengths,
        bundle.mean_query_popularity,
    ) = values
    device = bundle.config["device"]
    model = bundle.model
    model.set_key_structure_cache(
        torch.as_tensor(bundle.items, device=device),
        torch.as_tensor(bundle.weights, device=device),
        torch.as_tensor(bundle.prior, device=device),
    )
    model.build_population_reference(batch_size=int(population_batch_size))
    if prepare_scoring:
        model.prepare_prfd_context()
    bundle.metadata["query_visible_splits"] = list(visible_splits)
    return bundle


def load_model(checkpoint, config, training_frame, shape):
    if "x_label" in training_frame and not training_frame.x_label.eq(0).all():
        raise ValueError("Only training interactions can form the user-item graph")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for key in ("backbone_training_splits", "query_visible_splits"):
        if key in payload and payload[key] != [0]:
            raise ValueError(f"Incompatible checkpoint. Expected {key} to be [0]")
    model = PRFD(config, EncodedLoader(EncodedDataset(training_frame, *shape))).to(config["device"])
    state = payload.get("state", payload.get("model_state"))
    if state is None:
        if payload and all(torch.is_tensor(value) for value in payload.values()):
            state = payload
        else:
            raise ValueError("Checkpoint requires a state or model_state mapping")
    for name, buffer in model.named_buffers():
        if name in state and buffer.shape != state[name].shape:
            buffer.resize_(state[name].shape)
    model.load_state_dict(state, strict=True)
    if "structural_gain" in payload:
        model.set_prfd_gain(float(payload["structural_gain"]))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload


@torch.no_grad()
def load_bundle(
    dataset, data_root, checkpoint, config_path=None, device="cuda", *, include_test=True
):
    config = load_config(config_path, dataset, data_root, device)
    frame, shape = read_frame(config)
    if not include_test:
        frame = frame[frame.x_label != 2]
    train, valid = (to_csr(frame[frame.x_label == label], shape) for label in (0, 1))
    test = to_csr(frame[frame.x_label == 2], shape) if include_test else None
    if not train.nnz or not valid.nnz or (include_test and not test.nnz):
        raise ValueError("All requested dataset partitions must be nonempty")
    model, payload = load_model(checkpoint, config, frame[frame.x_label == 0], shape)
    bundle = Bundle(model, config, frame, shape, train, valid, test)
    bundle.metadata.update(
        dataset=dataset,
        checkpoint_sha256=sha256(checkpoint),
        interaction_sha256=sha256(Path(config["data_path"]) / dataset / config["inter_file_name"]),
        checkpoint_epoch=payload.get("epoch"),
        checkpoint_seed=payload.get("seed"),
        checkpoint_validation=payload.get("validation"),
        test_used_for_selection=False,
    )
    prepare_stage(bundle)
    return bundle


def metric_sums(ranked, users, targets):
    ranked = np.asarray(ranked, dtype=np.int64)
    users = np.asarray(users, dtype=np.int64)
    width = ranked.shape[1]
    hits = np.asarray(targets[np.repeat(users, width), ranked.ravel()]).reshape(len(users), width)
    lengths = np.diff(targets.indptr)[users]
    if (lengths == 0).any():
        raise ValueError("Evaluate only users with at least one target")
    discounts = 1.0 / np.log2(np.arange(width) + 2)
    ideal = np.r_[0.0, discounts.cumsum()]
    values = []
    for cutoff in (10, 20):
        k = min(cutoff, width)
        values.append(float((hits[:, :k].sum(axis=1) / lengths).sum()))
        values.append(float(((hits[:, :k] @ discounts[:k]) / ideal[np.minimum(k, lengths)]).sum()))
    return np.asarray(values, dtype=np.float64)


@torch.no_grad()
def evaluate_scores(scorer: Callable, targets, history, device="cuda", batch_size=256):
    targets, history = targets.tocsr(), history.tocsr()
    if targets.shape != history.shape:
        raise ValueError("Targets and history require the same shape")
    if targets.multiply(history).nnz:
        raise ValueError("Evaluation targets overlap the visible-history mask")
    users = np.flatnonzero(np.diff(targets.indptr))
    if not len(users):
        raise ValueError("Evaluation partition has no targets")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")
    totals = np.zeros(4, dtype=np.float64)
    width = min(20, targets.shape[1])
    for start in range(0, len(users), int(batch_size)):
        batch = users[start : start + int(batch_size)]
        scores = scorer(torch.as_tensor(batch, dtype=torch.long, device=device)).clone()
        if tuple(scores.shape) != (len(batch), targets.shape[1]):
            raise ValueError("Scorer must return one score for every item and requested user")
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Scorer returned nonfinite unmasked scores")
        row, item = history[batch].nonzero()
        scores[
            torch.as_tensor(row, device=scores.device), torch.as_tensor(item, device=scores.device)
        ] = -torch.inf
        ranked = scores.topk(width, dim=1).indices.cpu().numpy()
        totals += metric_sums(ranked, batch, targets)
    return {name: float(value / len(users)) for name, value in zip(METRIC_KEYS, totals)}
