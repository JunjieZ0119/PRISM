"""Random seeding and graph operations adapted from MMRec."""

import random
import numpy as np
import torch


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def build_sim(context):
    context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
    sim = torch.mm(context_norm, context_norm.transpose(1, 0))
    return sim


def get_sparse_laplacian(edge_index, edge_weight, num_nodes, normalization="none"):
    row, col = edge_index[0], edge_index[1]
    deg = edge_weight.new_zeros(num_nodes).scatter_add_(0, row, edge_weight)

    if normalization == "sym":
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)
        edge_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    elif normalization == "rw":
        deg_inv = 1.0 / deg
        deg_inv.masked_fill_(deg_inv == float("inf"), 0)
        edge_weight = deg_inv[row] * edge_weight
    return edge_index, edge_weight


def get_dense_laplacian(adj, normalization="none"):
    if normalization == "sym":
        rowsum = torch.sum(adj, -1)
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = torch.diagflat(d_inv_sqrt)
        L_norm = torch.mm(torch.mm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
    elif normalization == "rw":
        rowsum = torch.sum(adj, -1)
        d_inv = torch.pow(rowsum, -1)
        d_inv[torch.isinf(d_inv)] = 0.0
        d_mat_inv = torch.diagflat(d_inv)
        L_norm = torch.mm(d_mat_inv, adj)
    elif normalization == "none":
        L_norm = adj
    return L_norm


def _sparse_knn_graph(knn_val, knn_ind, norm_type):
    """Normalize directed edges using row degrees from the complete kNN graph."""
    n_items, k = knn_ind.shape
    rows = torch.arange(n_items, device=knn_ind.device).repeat_interleave(k)
    indices = torch.stack((rows, knn_ind.reshape(-1)))
    indices, values = get_sparse_laplacian(
        indices, knn_val.flatten(), num_nodes=n_items, normalization=norm_type
    )
    return torch.sparse_coo_tensor(indices, values, (n_items, n_items), check_invariants=True)


def build_knn_normalized_graph(adj, topk, is_sparse, norm_type):
    knn_val, knn_ind = torch.topk(adj, topk, dim=-1)
    if is_sparse:
        return _sparse_knn_graph(knn_val, knn_ind, norm_type)
    weighted_adjacency_matrix = (torch.zeros_like(adj)).scatter_(-1, knn_ind, knn_val)
    return get_dense_laplacian(weighted_adjacency_matrix, normalization=norm_type)


@torch.no_grad()
def build_cosine_knn_graph(context, topk, block_size=None):
    """Build the fixed item graph. Each row searches all items, including itself."""
    n_items = context.shape[0]
    if not 1 <= topk <= n_items:
        raise ValueError("topk must be between 1 and the number of items")
    if block_size is None:
        if n_items <= 10_000:
            return build_knn_normalized_graph(build_sim(context), topk, True, "sym")
        block_size = 1024
    if block_size < 1:
        raise ValueError("block_size must be positive")

    normalized = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
    all_items = normalized.transpose(1, 0)
    values = context.new_empty((n_items, topk))
    indices = torch.empty((n_items, topk), dtype=torch.long, device=context.device)
    for start in range(0, n_items, block_size):
        stop = min(start + block_size, n_items)
        similarities = torch.mm(normalized[start:stop], all_items)
        torch.topk(similarities, topk, dim=-1, out=(values[start:stop], indices[start:stop]))
        del similarities
    return _sparse_knn_graph(values, indices, "sym")
