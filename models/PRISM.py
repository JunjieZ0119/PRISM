# coding: utf-8
"""PRISM backbone for non-destructive multimodal structural denoising."""

import math
import os

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import GeneralRecommender
from utils.utils import build_cosine_knn_graph


class PRISM(GeneralRecommender):
    """Encode users and items and propagate recent interactions on a fixed item graph."""

    def __init__(self, config, dataset):
        super(PRISM, self).__init__(config, dataset)
        self.sparse = True
        self.cl_loss = config["cl_loss"]
        self.temperature = config["temperature"]
        self.n_ui_layers = config["n_ui_layers"]
        self.embedding_dim = config["embedding_size"]
        self.n_layers = config["n_layers"]
        self.reg_weight = config["reg_weight"]
        self.image_knn_k = config["image_knn_k"]
        self.text_knn_k = config["text_knn_k"]
        self.dropout_rate = config["dropout_rate"]
        self.enable_dual_geometry = bool(config["enable_dual_geometry"])
        self.geometry_weight = config["geometry_weight"] or 0.0
        self.common_loss_weight = config["common_loss_weight"] or 0.0
        self.specific_loss_weight = config["specific_loss_weight"] or 0.0
        self.recon_loss_weight = config["recon_loss_weight"] or 0.0
        self.aux_decay_epochs = config["aux_decay_epochs"] or 1
        self.cur_epoch = 0
        self.dropout = nn.Dropout(p=self.dropout_rate)

        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        dataset_path = os.path.abspath(config["data_path"] + config["dataset"])
        image_adj_file = os.path.join(
            dataset_path, "image_adj_{}_{}.pt".format(self.image_knn_k, self.sparse)
        )
        text_adj_file = os.path.join(
            dataset_path, "text_adj_{}_{}.pt".format(self.text_knn_k, self.sparse)
        )

        self.norm_adj = self.get_adj_mat()
        self.R_sprse_mat = self.R
        self.R = self.sparse_mx_to_torch_sparse_tensor(self.R).float().to(self.device)
        self.norm_adj = self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float().to(self.device)

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(self.v_feat, freeze=False)
            if os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file, map_location=self.device, weights_only=True)
            else:
                image_adj = build_cosine_knn_graph(
                    self.image_embedding.weight.detach(), self.image_knn_k
                )
                torch.save(image_adj, image_adj_file)
            self.image_original_adj = image_adj.to(self.device)

        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(self.t_feat, freeze=False)
            if os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file, map_location=self.device, weights_only=True)
            else:
                text_adj = build_cosine_knn_graph(
                    self.text_embedding.weight.detach(), self.text_knn_k
                )
                torch.save(text_adj, text_adj_file)
            self.text_original_adj = text_adj.to(self.device)

        self.fusion_adj = self.max_pool_fusion()

        if self.v_feat is not None:
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        if self.t_feat is not None:
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)

        self.softmax = nn.Softmax(dim=-1)

        self.query_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )
        self.query_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )

        self.gate_v = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())

        self.gate_t = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())

        self.gate_f = nn.Sequential(nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid())

        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )

        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_fusion_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_shared_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_specific_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.shared_image_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.shared_text_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.private_image_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.private_text_proj = nn.Linear(self.embedding_dim, self.embedding_dim)

        self.image_complex_weight = nn.Parameter(
            torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32)
        )
        self.text_complex_weight = nn.Parameter(
            torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32)
        )
        self.fusion_complex_weight = nn.Parameter(
            torch.randn(1, self.embedding_dim // 2 + 1, 2, dtype=torch.float32)
        )

        self.prism_enable_key_recon = bool(self._cfg_value(config, "prism_enable_key_recon", True))
        self.prism_score_with_key_recon = bool(
            self._cfg_value(config, "prism_score_with_key_recon", True)
        )
        self.prism_key_recon_view = self._cfg_value(config, "prism_key_recon_view", "text")
        self.prism_key_recon_norm = self._cfg_value(config, "prism_key_recon_norm", "pos_zscore")
        self.prism_key_recon_kernel = self._cfg_value(config, "prism_key_recon_kernel", "heat")
        self.prism_key_recon_order = int(self._cfg_value(config, "prism_key_recon_order", 3))
        self.prism_key_recon_heat_beta = float(
            self._cfg_value(config, "prism_key_recon_heat_beta", 0.5)
        )
        self.prism_key_recon_include_seed = bool(
            self._cfg_value(config, "prism_key_recon_include_seed", False)
        )
        self.prism_recent_alpha = float(self._cfg_value(config, "prism_recent_alpha", 0.107))
        self.prism_pop_alpha = float(self._cfg_value(config, "prism_pop_alpha", 0.002))
        self.prism_key_recon_gamma_init = float(
            self._cfg_value(config, "prism_key_recon_gamma_init", 0.064)
        )
        self.prism_key_recon_gamma_cap = float(
            self._cfg_value(config, "prism_key_recon_gamma_cap", 0.12)
        )

        gamma_ratio = min(
            max(
                self.prism_key_recon_gamma_init / max(self.prism_key_recon_gamma_cap, 1e-8),
                1e-4,
            ),
            1.0 - 1e-4,
        )
        self.prism_key_recon_logit = nn.Parameter(torch.logit(torch.tensor(gamma_ratio)))

        self.register_buffer(
            "prism_recent_item_table", torch.empty(0, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "prism_recent_weight_table",
            torch.empty(0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "prism_pop_bias", torch.empty(0, dtype=torch.float32), persistent=False
        )
        self._prism_adj_t_cache = {}
        self._last_prism_stats = {}

    @staticmethod
    def _cfg_value(config, key, default):
        value = config.get(key)
        return default if value is None else value

    def pre_epoch_processing(self):
        self.cur_epoch += 1

    def max_pool_fusion(self):
        """Build a union graph that keeps the stronger relation per modality edge."""
        image_adj = self.image_original_adj.coalesce()
        text_adj = self.text_original_adj.coalesce()

        image_indices = image_adj.indices().to(self.device)
        image_values = image_adj.values().to(self.device)
        text_indices = text_adj.indices().to(self.device)
        text_values = text_adj.values().to(self.device)

        combined_indices = torch.cat((image_indices, text_indices), dim=1)
        combined_indices, unique_idx = torch.unique(combined_indices, dim=1, return_inverse=True)

        combined_values_image = torch.full((combined_indices.size(1),), float("-inf")).to(
            self.device
        )
        combined_values_text = torch.full((combined_indices.size(1),), float("-inf")).to(
            self.device
        )

        combined_values_image[unique_idx[: image_indices.size(1)]] = image_values
        combined_values_text[unique_idx[image_indices.size(1) :]] = text_values
        combined_values, _ = torch.max(
            torch.stack((combined_values_image, combined_values_text)), dim=0
        )

        fusion_adj = torch.sparse_coo_tensor(
            combined_indices,
            combined_values,
            image_adj.size(),
            device=self.device,
            check_invariants=True,
        ).coalesce()

        return fusion_adj

    def get_adj_mat(self):
        """Construct the symmetrically normalized user-item interaction graph."""
        interaction = self.interaction_matrix.tocsr()
        adjacency = sp.bmat([[None, interaction], [interaction.T, None]], format="csr")
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        scale = np.zeros_like(degree)
        np.power(degree, -0.5, out=scale, where=degree > 0)
        diagonal = sp.diags(scale)
        norm = (diagonal @ adjacency @ diagonal).tocsr()
        self.R = norm[: self.n_users, self.n_users :]
        return norm

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape, check_invariants=True).coalesce()

    def spectrum_convolution(self, image_embeds, text_embeds):
        """Filter modality-specific noise and produce a shared spectral view."""
        image_fft = torch.fft.rfft(image_embeds, dim=1, norm="ortho")
        text_fft = torch.fft.rfft(text_embeds, dim=1, norm="ortho")

        image_complex_weight = torch.view_as_complex(self.image_complex_weight)
        text_complex_weight = torch.view_as_complex(self.text_complex_weight)
        fusion_complex_weight = torch.view_as_complex(self.fusion_complex_weight)

        # Independent filters retain modality-specific preference components.
        image_conv = torch.fft.irfft(
            image_fft * image_complex_weight,
            n=image_embeds.shape[1],
            dim=1,
            norm="ortho",
        )
        text_conv = torch.fft.irfft(
            text_fft * text_complex_weight, n=text_embeds.shape[1], dim=1, norm="ortho"
        )

        # The joint filter captures structure supported by both modalities.
        fusion_conv = torch.fft.irfft(
            text_fft * image_fft * fusion_complex_weight,
            n=text_embeds.shape[1],
            dim=1,
            norm="ortho",
        )

        return image_conv, text_conv, fusion_conv

    def forward(self, adj, train=False):
        if self.v_feat is not None:
            image_feats = self.image_trs(self.image_embedding.weight)
        if self.t_feat is not None:
            text_feats = self.text_trs(self.text_embedding.weight)

        # Build modality views before graph propagation.
        image_conv, text_conv, fusion_conv = self.spectrum_convolution(image_feats, text_feats)
        image_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_v(image_conv))
        text_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_t(text_conv))
        fusion_item_embeds = torch.multiply(self.item_id_embedding.weight, self.gate_f(fusion_conv))

        # The behavioral view represents stable collaborative preference.
        item_embeds = self.item_id_embedding.weight
        user_embeds = self.user_embedding.weight
        ego_embeddings = torch.cat([user_embeds, item_embeds], dim=0)
        all_embeddings = [ego_embeddings]

        for i in range(self.n_ui_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
        content_embeds = all_embeddings

        # Propagate image, text, and fused item relations independently.
        if self.sparse:
            for i in range(self.n_layers):
                image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
        else:
            for i in range(self.n_layers):
                image_item_embeds = torch.mm(self.image_original_adj, image_item_embeds)
        image_user_embeds = torch.sparse.mm(self.R, image_item_embeds)
        image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)

        if self.sparse:
            for i in range(self.n_layers):
                text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
        else:
            for i in range(self.n_layers):
                text_item_embeds = torch.mm(self.text_original_adj, text_item_embeds)
        text_user_embeds = torch.sparse.mm(self.R, text_item_embeds)
        text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)

        if self.sparse:
            for i in range(self.n_layers):
                fusion_item_embeds = torch.sparse.mm(self.fusion_adj, fusion_item_embeds)
        else:
            for i in range(self.n_layers):
                fusion_item_embeds = torch.mm(self.fusion_adj, fusion_item_embeds)
        fusion_user_embeds = torch.sparse.mm(self.R, fusion_item_embeds)
        fusion_embeds = torch.cat([fusion_user_embeds, fusion_item_embeds], dim=0)

        # Content-conditioned gates prevent one noisy modality from dominating.
        fusion_att_v, fusion_att_t = self.query_v(fusion_embeds), self.query_t(fusion_embeds)
        fusion_soft_v = self.softmax(fusion_att_v)
        agg_image_embeds = fusion_soft_v * image_embeds

        fusion_soft_t = self.softmax(fusion_att_t)
        agg_text_embeds = fusion_soft_t * text_embeds

        image_prefer = self.gate_image_prefer(content_embeds)
        text_prefer = self.gate_text_prefer(content_embeds)
        fusion_prefer = self.gate_fusion_prefer(content_embeds)
        image_prefer, text_prefer, fusion_prefer = (
            self.dropout(image_prefer),
            self.dropout(text_prefer),
            self.dropout(fusion_prefer),
        )

        agg_image_embeds = torch.multiply(image_prefer, agg_image_embeds)
        agg_text_embeds = torch.multiply(text_prefer, agg_text_embeds)
        fusion_embeds = torch.multiply(fusion_prefer, fusion_embeds)

        side_embeds = torch.mean(
            torch.stack([agg_image_embeds, agg_text_embeds, fusion_embeds]), dim=0
        )
        shared_core = private_image = private_text = None
        aux_scale = max(0.0, 1.0 - float(self.cur_epoch - 1) / float(max(1, self.aux_decay_epochs)))
        all_embeds = content_embeds + side_embeds
        if self.enable_dual_geometry:
            shared_image = self.shared_image_proj(agg_image_embeds)
            shared_text = self.shared_text_proj(agg_text_embeds)
            shared_core = 0.5 * (shared_image + shared_text)
            private_image = self.private_image_proj(agg_image_embeds - shared_core)
            private_text = self.private_text_proj(agg_text_embeds - shared_core)
            shared_prefer = self.dropout(self.gate_shared_prefer(content_embeds))
            specific_prefer = self.dropout(self.gate_specific_prefer(content_embeds))
            shared_embeds = torch.multiply(shared_prefer, shared_core)
            specific_embeds = torch.multiply(specific_prefer, 0.5 * (private_image + private_text))

            geometry_embeds = shared_embeds + specific_embeds
            all_embeds = all_embeds + (self.geometry_weight * aux_scale) * geometry_embeds

        all_embeddings_users, all_embeddings_items = torch.split(
            all_embeds, [self.n_users, self.n_items], dim=0
        )

        if train:
            return (
                all_embeddings_users,
                all_embeddings_items,
                side_embeds,
                content_embeds,
                shared_core,
                private_image,
                private_text,
                fusion_embeds,
                aux_scale,
            )

        return all_embeddings_users, all_embeddings_items

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        regularizer = (
            1.0 / 2 * (users**2).sum()
            + 1.0 / 2 * (pos_items**2).sum()
            + 1.0 / 2 * (neg_items**2).sum()
        )
        regularizer = regularizer / self.batch_size

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        emb_loss = self.reg_weight * regularizer
        reg_loss = 0.0
        return mf_loss, emb_loss, reg_loss

    def InfoNCE(self, view1, view2, temperature):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        pos_score = (view1 * view2).sum(dim=-1)
        pos_score = torch.exp(pos_score / temperature)
        ttl_score = torch.matmul(view1, view2.transpose(0, 1))
        ttl_score = torch.exp(ttl_score / temperature).sum(dim=1)
        cl_loss = -torch.log(pos_score / ttl_score)
        return torch.mean(cl_loss)

    def decouple_loss(self, view1, view2):
        view1, view2 = F.normalize(view1, dim=1), F.normalize(view2, dim=1)
        return torch.mean((view1 * view2).sum(dim=-1).pow(2))

    def recon_loss(self, target, recon):
        return F.mse_loss(recon, target)

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        (
            ua_embeddings,
            ia_embeddings,
            side_embeds,
            content_embeds,
            shared_embeds,
            private_image,
            private_text,
            fusion_embeds,
            aux_scale,
        ) = self.forward(self.norm_adj, train=True)

        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(
            u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings
        )

        side_embeds_users, side_embeds_items = torch.split(
            side_embeds, [self.n_users, self.n_items], dim=0
        )
        content_embeds_user, content_embeds_items = torch.split(
            content_embeds, [self.n_users, self.n_items], dim=0
        )
        cl_loss = self.InfoNCE(
            side_embeds_items[pos_items],
            content_embeds_items[pos_items],
            self.temperature,
        ) + self.InfoNCE(side_embeds_users[users], content_embeds_user[users], self.temperature)

        total_loss = batch_mf_loss + batch_emb_loss + batch_reg_loss + self.cl_loss * cl_loss
        if self.enable_dual_geometry and aux_scale > 0:
            shared_users, shared_items = torch.split(
                shared_embeds, [self.n_users, self.n_items], dim=0
            )
            private_image_users, private_image_items = torch.split(
                private_image, [self.n_users, self.n_items], dim=0
            )
            private_text_users, private_text_items = torch.split(
                private_text, [self.n_users, self.n_items], dim=0
            )
            fusion_users, fusion_items = torch.split(
                fusion_embeds, [self.n_users, self.n_items], dim=0
            )

            common_loss = self.InfoNCE(
                shared_items[pos_items], fusion_items[pos_items], self.temperature
            ) + self.InfoNCE(shared_users[users], fusion_users[users], self.temperature)
            specific_loss = (
                self.decouple_loss(shared_items[pos_items], private_image_items[pos_items])
                + self.decouple_loss(shared_items[pos_items], private_text_items[pos_items])
                + self.decouple_loss(shared_users[users], private_image_users[users])
                + self.decouple_loss(shared_users[users], private_text_users[users])
            )
            recon_loss = self.recon_loss(
                fusion_items[pos_items],
                shared_items[pos_items]
                + 0.5 * (private_image_items[pos_items] + private_text_items[pos_items]),
            ) + self.recon_loss(
                fusion_users[users],
                shared_users[users]
                + 0.5 * (private_image_users[users] + private_text_users[users]),
            )
            total_loss = total_loss + aux_scale * (
                self.common_loss_weight * common_loss
                + self.specific_loss_weight * specific_loss
                + self.recon_loss_weight * recon_loss
            )

        return total_loss

    def set_key_structure_cache(self, recent_item_table, recent_weight_table, pop_bias=None):
        """Cache the visible behavior query and the conventional popularity prior."""
        self.prism_recent_item_table = recent_item_table.to(self.device, dtype=torch.long)
        self.prism_recent_weight_table = recent_weight_table.to(self.device, dtype=torch.float32)
        if pop_bias is None:
            self.prism_pop_bias = torch.empty(0, dtype=torch.float32, device=self.device)
        else:
            self.prism_pop_bias = pop_bias.to(self.device, dtype=torch.float32)
        self._prism_adj_t_cache = {}

    def has_key_structure_cache(self):
        return (
            self.prism_recent_item_table.numel() > 0 and self.prism_recent_weight_table.numel() > 0
        )

    def _key_recon_gamma(self):
        return self.prism_key_recon_gamma_cap * torch.sigmoid(self.prism_key_recon_logit)

    def _row_zscore(self, scores):
        return (scores - scores.mean(dim=1, keepdim=True)) / (
            scores.std(dim=1, keepdim=True) + 1e-8
        )

    def _normalize_key_scores(self, scores):
        if self.prism_key_recon_norm == "rowmax":
            return scores / scores.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        if self.prism_key_recon_norm == "sqrt_rowmax":
            scores = torch.sqrt(scores.clamp_min(0.0))
            return scores / scores.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        if self.prism_key_recon_norm == "pos_zscore":
            return self._row_zscore(scores).clamp_min(0.0)
        if self.prism_key_recon_norm == "zscore":
            return self._row_zscore(scores)
        return scores

    def _key_recon_adj(self):
        if self.prism_key_recon_view == "image":
            return self.image_original_adj
        if self.prism_key_recon_view == "fusion":
            return self.fusion_adj
        return self.text_original_adj

    def _key_recon_adj_t(self):
        cache_key = self.prism_key_recon_view
        adj = self._key_recon_adj()
        cached = self._prism_adj_t_cache.get(cache_key)
        if cached is not None and cached.device == adj.device:
            return cached

        adj = adj.coalesce()
        adj_t = torch.sparse_coo_tensor(
            adj.indices().flip(0),
            adj.values(),
            adj.shape,
            device=adj.device,
            check_invariants=True,
        ).coalesce()
        self._prism_adj_t_cache[cache_key] = adj_t
        return adj_t

    def _right_graph_mm(self, dense_left):
        return torch.sparse.mm(self._key_recon_adj_t(), dense_left.t()).t()

    def _key_graph_order_fields(self, seed):
        """Keep each diffusion order separate for later utility estimation."""
        order = max(1, int(self.prism_key_recon_order))
        term = seed
        fields = []
        for _ in range(order):
            term = self._right_graph_mm(term)
            fields.append(term)
        return fields

    def _combine_key_graph_order_fields(self, seed, fields):
        """Combine order fields with the finite heat-kernel expansion."""
        beta = max(float(self.prism_key_recon_heat_beta), 1e-8)
        exp_scale = math.exp(-beta)
        out = exp_scale * seed if self.prism_key_recon_include_seed else torch.zeros_like(seed)
        coeff = exp_scale
        for step, field in enumerate(fields, start=1):
            coeff = coeff * beta / float(step)
            out = out + coeff * field
        return out

    def _key_graph_reconstruct(self, seed):
        kernel = str(self.prism_key_recon_kernel).lower()
        if kernel in ("onehop", "1hop", "adj"):
            return self._right_graph_mm(seed)
        if kernel not in ("heat", "heat_kernel", "laplacian_heat"):
            raise ValueError(
                "Unknown prism_key_recon_kernel: {}".format(self.prism_key_recon_kernel)
            )
        fields = self._key_graph_order_fields(seed)
        return self._combine_key_graph_order_fields(seed, fields)

    def _recent_seed(self, users):
        """Return the current-behavior query for a batch of users."""
        if not self.has_key_structure_cache():
            return None, None
        item_table = self.prism_recent_item_table[users]
        weight_table = self.prism_recent_weight_table[users]
        weight_table = weight_table / weight_table.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return item_table, weight_table

    def _recent_user_vectors(self, users, item_embeds):
        item_table, weight_table = self._recent_seed(users)
        if item_table is None:
            return None
        return (item_embeds[item_table] * weight_table.unsqueeze(-1)).sum(dim=1)

    def _key_graph_prior_scores(self, users):
        """Recover weak item structures reached from the current query."""
        item_table, weight_table = self._recent_seed(users)
        if item_table is None:
            return None
        seed = torch.zeros((users.shape[0], self.n_items), dtype=torch.float32, device=self.device)
        seed.scatter_add_(1, item_table, weight_table)
        return self._normalize_key_scores(self._key_graph_reconstruct(seed))

    @torch.no_grad()
    def _prism_score_components(self):
        """Rebuild inference views without stochastic training operations."""
        self.eval()
        image_feats = self.image_trs(self.image_embedding.weight)
        text_feats = self.text_trs(self.text_embedding.weight)
        image_conv, text_conv, fusion_conv = self.spectrum_convolution(image_feats, text_feats)

        item_embeds = self.item_id_embedding.weight
        image_item_embeds = item_embeds * self.gate_v(image_conv)
        text_item_embeds = item_embeds * self.gate_t(text_conv)
        fusion_item_embeds = item_embeds * self.gate_f(fusion_conv)

        ego_embeddings = torch.cat([self.user_embedding.weight, item_embeds], dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        content = torch.stack(all_embeddings, dim=1).mean(dim=1)

        for _ in range(self.n_layers):
            image_item_embeds = torch.sparse.mm(self.image_original_adj, image_item_embeds)
            text_item_embeds = torch.sparse.mm(self.text_original_adj, text_item_embeds)
            fusion_item_embeds = torch.sparse.mm(self.fusion_adj, fusion_item_embeds)

        image_embeds = torch.cat(
            [torch.sparse.mm(self.R, image_item_embeds), image_item_embeds], dim=0
        )
        text_embeds = torch.cat(
            [torch.sparse.mm(self.R, text_item_embeds), text_item_embeds], dim=0
        )
        fusion_embeds = torch.cat(
            [torch.sparse.mm(self.R, fusion_item_embeds), fusion_item_embeds], dim=0
        )

        agg_image = self.softmax(self.query_v(fusion_embeds)) * image_embeds
        agg_text = self.softmax(self.query_t(fusion_embeds)) * text_embeds
        image_gate = (self.gate_image_prefer(content) >= 0.5).float()
        text_gate = (self.gate_text_prefer(content) >= 0.5).float()
        fusion_gate = (self.gate_fusion_prefer(content) >= 0.5).float()
        image = image_gate * agg_image
        text = text_gate * agg_text
        fusion = fusion_gate * fusion_embeds
        side = torch.mean(torch.stack([image, text, fusion]), dim=0)
        return {
            "content": content,
            "image": image,
            "text": text,
            "fusion": fusion,
            "baseline": content + side,
        }

    def _blend_score_embeddings(self, components):
        return (
            0.75 * components["content"]
            + 0.625 * components["image"]
            + 0.3125 * components["text"]
            + 0.3125 * components["fusion"]
        )

    def post_epoch_processing(self):
        if not self._last_prism_stats:
            return None
        return "prism stats: key_gamma={:.3f}".format(self._last_prism_stats["key_gamma"])

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        """Combine collaborative preference with non-destructive reconstruction."""
        users = interaction[0]
        if not (
            self.prism_enable_key_recon
            and self.prism_score_with_key_recon
            and self.has_key_structure_cache()
        ):
            restore_user_e, restore_item_e = self.forward(self.norm_adj)
            return torch.matmul(restore_user_e[users], restore_item_e.transpose(0, 1))

        components = self._prism_score_components()
        base_embeds = self._blend_score_embeddings(components)
        base_users, base_items = torch.split(base_embeds, [self.n_users, self.n_items], dim=0)
        base_scores = self._row_zscore(torch.matmul(base_users[users], base_items.transpose(0, 1)))

        _, recent_items = torch.split(components["baseline"], [self.n_users, self.n_items], dim=0)
        recent_user_vec = self._recent_user_vectors(users, recent_items)
        if recent_user_vec is not None:
            recent_scores = self._row_zscore(
                torch.matmul(recent_user_vec, recent_items.transpose(0, 1))
            )
            base_scores = base_scores + self.prism_recent_alpha * recent_scores

        graph_scores = self._key_graph_prior_scores(users)
        if graph_scores is not None:
            base_scores = base_scores + self._key_recon_gamma() * graph_scores

        if self.prism_pop_bias.numel() == self.n_items and self.prism_pop_alpha != 0:
            base_scores = base_scores + self.prism_pop_alpha * self.prism_pop_bias.unsqueeze(0)

        self._last_prism_stats = {"key_gamma": float(self._key_recon_gamma().detach().cpu())}
        return base_scores
