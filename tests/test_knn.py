"""Regression tests for graph construction and propagation cache reuse."""

from types import SimpleNamespace

import pytest
import torch

from models.PRISM import PRISM
from utils.utils import build_cosine_knn_graph, build_knn_normalized_graph, build_sim


@pytest.mark.parametrize("block_size", [None, 1, 7, 32])
@pytest.mark.parametrize("topk", [1, 5, 23])
def test_cosine_graph_matches_dense_reference(block_size, topk):
    features = torch.rand((23, 9), dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    reference = build_knn_normalized_graph(build_sim(features), topk, True, "sym").coalesce()
    actual = build_cosine_knn_graph(features, topk, block_size=block_size).coalesce()
    assert actual._nnz() == 23 * topk
    torch.testing.assert_close(actual.indices(), reference.indices())
    torch.testing.assert_close(actual.values(), reference.values(), rtol=1e-12, atol=1e-12)


def test_neighbors_cross_blocks_without_removing_self_or_adding_reverse_edges():
    features = torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.2, 1.0]])
    graph = build_cosine_knn_graph(features, 2, block_size=2).to_dense()
    assert torch.all(graph.diag() > 0)
    assert graph[2, 1] > 0
    assert graph[1, 2] == 0


def test_cache_uses_actual_graph_device():
    # A device alias can differ from the concrete device returned by a tensor.
    graph = torch.tensor([[1.0, 0.5], [0.0, 1.0]]).to_sparse()
    model = SimpleNamespace(
        device=torch.device("cpu:0"),
        prism_key_recon_view="text",
        _prism_adj_t_cache={},
        _key_recon_adj=lambda: graph,
    )
    transposed = PRISM._key_recon_adj_t(model)
    torch.testing.assert_close(transposed.to_dense(), graph.to_dense().T)
    assert PRISM._key_recon_adj_t(model) is transposed
