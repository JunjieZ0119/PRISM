from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
import torch

import prism_runtime as runtime
from train import select_validation_result
from utils.utils import get_sparse_laplacian


def sample_frame():
    return pd.DataFrame(
        {
            "userID": [0, 0, 0, 0, 1, 1, 1],
            "itemID": [0, 1, 2, 3, 1, 2, 3],
            "timestamp": [1, 2, 3, 4, 1, 3, 4],
            "x_label": [0, 0, 1, 2, 0, 1, 2],
        }
    )


def test_recent_query_excludes_validation_and_test():
    frame = sample_frame()
    values = runtime.recent_context(frame, 2, 5, k=2)
    modified = frame.copy()
    modified.loc[modified.x_label != 0, "itemID"] = 4
    modified.loc[modified.x_label != 0, "timestamp"] = 10000
    revised = runtime.recent_context(modified, 2, 5, k=2)
    for original, other in zip(values, revised):
        np.testing.assert_array_equal(original, other)
    np.testing.assert_array_equal(values[0], [[1, 0], [1, 0]])
    np.testing.assert_array_equal(values[1], [[0.5, 0.5], [1.0, 0.0]])
    np.testing.assert_array_equal(values[4], [2, 1])


@pytest.mark.parametrize("splits", [(0, 1), (0, 2), (1,), (2,), (), (0, 1, 2)])
def test_history_is_train_only(splits):
    with pytest.raises(ValueError, match="training interactions only"):
        runtime.recent_context(sample_frame(), 2, 5, k=1, visible_splits=splits)


@pytest.mark.parametrize("key", ["backbone_training_splits", "query_visible_splits"])
def test_rejects_checkpoint_with_extended_history(tmp_path, key):
    checkpoint = tmp_path / "bad.pt"
    torch.save({key: [0, 1]}, checkpoint)
    frame = sample_frame()
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        runtime.load_model(checkpoint, {}, frame[frame.x_label == 0], (2, 5))


def test_graph_cannot_include_held_out_rows():
    with pytest.raises(ValueError, match="Only training"):
        runtime.load_model("unused.pt", {}, sample_frame(), (2, 5))


def test_full_ranking_masks_history_and_averages_users():
    targets = sparse.csr_matrix((np.ones(3, bool), ([0, 0, 1], [2, 15, 12])), shape=(2, 24))
    history = sparse.csr_matrix((np.ones(3, bool), ([0, 0, 1], [0, 1, 0])), shape=(2, 24))
    scores = torch.arange(24, 0, -1, dtype=torch.float64).repeat(2, 1)
    scorer = lambda users: scores[users]
    result = runtime.evaluate_scores(scorer, targets, history, device="cpu", batch_size=1)
    same = runtime.evaluate_scores(scorer, targets, history, device="cpu", batch_size=2)
    assert result == pytest.approx(same)
    assert result["recall@10"] == pytest.approx(0.25)
    assert result["recall@20"] == pytest.approx(1.0)
    ideal_two = 1 + 1 / np.log2(3)
    assert result["ndcg@10"] == pytest.approx(0.5 / ideal_two)
    expected20 = ((1 + 1 / np.log2(15)) / ideal_two + 1 / np.log2(13)) / 2
    assert result["ndcg@20"] == pytest.approx(expected20)
    assert torch.isfinite(scores).all(), "Evaluation must not mutate cached scorer output"


def test_history_overlap_rejected():
    matrix = sparse.eye(24, format="csr", dtype=bool)
    with pytest.raises(ValueError, match="overlap"):
        runtime.evaluate_scores(lambda users: torch.zeros(len(users), 24), matrix, matrix, "cpu")


def test_selection_uses_validation_recall_and_ndcg_only():
    first = {"recall@20": 0.1, "ndcg@20": 0.05, "test": 999.0}
    second = {"recall@20": 0.11, "ndcg@20": 0.04, "test": -999.0}
    gain, selected = select_validation_result({0.0: first, 0.1: second})
    assert gain == 0.1 and selected is second


def test_checkpoint_dynamic_buffers_and_legacy_key(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        def __init__(self, config, loader):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))
            self.register_buffer("population", torch.empty(0))
            self.gain = None

        def set_prfd_gain(self, value):
            self.gain = value

    monkeypatch.setattr(runtime, "PRFD", TinyModel)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_state": {"weight": torch.tensor([1.0, 2.0]), "population": torch.ones(3, 4)},
            "structural_gain": 0.025,
        },
        checkpoint,
    )
    frame = sample_frame()
    model, _ = runtime.load_model(
        checkpoint, {"device": torch.device("cpu")}, frame[frame.x_label == 0], (2, 5)
    )
    assert tuple(model.population.shape) == (3, 4)
    assert model.gain == 0.025
    assert not model.training and not model.weight.requires_grad
    torch.testing.assert_close(model.weight, torch.tensor([1.0, 2.0]))


@pytest.mark.parametrize("normalization", ["none", "sym", "rw"])
def test_sparse_normalization_accumulates_repeated_edges(normalization):
    edges = torch.tensor([[0, 0, 0, 1, 2, 2], [1, 1, 2, 2, 0, 1]])
    weights = torch.tensor([0.3, 0.7, 0.5, 2.0, 0.2, 0.8], dtype=torch.float64)
    degree = torch.tensor([1.5, 2.0, 1.0, 0.0], dtype=torch.float64)
    expected = weights.clone()
    if normalization == "sym":
        scale = torch.where(degree > 0, degree.rsqrt(), torch.zeros_like(degree))
        expected = scale[edges[0]] * weights * scale[edges[1]]
    elif normalization == "rw":
        expected = weights / degree[edges[0]]
    returned_edges, actual = get_sparse_laplacian(edges, weights, 4, normalization)
    torch.testing.assert_close(returned_edges, edges)
    torch.testing.assert_close(actual, expected)
