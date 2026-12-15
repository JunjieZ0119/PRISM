# coding: utf-8
"""Population-relative, candidate-conditioned structural denoising."""

import math

import torch
import torch.nn as nn

from models.PRISM import PRISM


class PairwiseRankFunctionalFilter(nn.Module):
    """Route each diffusion order through a continuous user-candidate rank."""

    def __init__(self, order, heat_beta):
        super().__init__()
        self.order = int(order)
        beta = max(float(heat_beta), 1e-8)
        coefficients = [
            math.exp(-beta) * (beta**step) / math.factorial(step)
            for step in range(1, self.order + 1)
        ]
        self.register_buffer(
            "heat_coefficients",
            torch.tensor(coefficients, dtype=torch.float32),
        )

    def full_scores(self, order_lifts, pairwise_rank):
        score = torch.zeros_like(pairwise_rank)
        # A monotone soft rank avoids a hard threshold or candidate truncation.
        semantic_control = torch.sigmoid(pairwise_rank)
        for step, lift in enumerate(order_lifts):
            score = score + self.heat_coefficients[step] * semantic_control * lift
        return score


class PRFD(PRISM):
    """Separate personal structural utility from population-common response."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.prfd_enabled = bool(self._cfg_value(config, "prfd_enabled", True))
        self.prfd_gain = float(self._cfg_value(config, "prfd_gain", 0.005))
        self.prfd_lift_scale = float(self._cfg_value(config, "prfd_lift_scale", 100.0))
        self.rank_functional_filter = PairwiseRankFunctionalFilter(
            self.prism_key_recon_order,
            self.prism_key_recon_heat_beta,
        )
        self.register_buffer(
            "prfd_population_reference",
            torch.empty(0, dtype=torch.float32),
            persistent=True,
        )
        self._prfd_base_users = None
        self._prfd_base_items = None
        self._prfd_recent_items = None
        self._recovery_gain_override = None
        self.conditional_bank = None
        self.conditional_gain = 0.0
        self.conditional_legacy_weight = 1.0
        self.conditional_band = 0.1
        self._conditional_response_signature = None

    def set_key_structure_cache(self, *args, **kwargs):
        super().set_key_structure_cache(*args, **kwargs)
        self.conditional_bank = None
        self.conditional_gain = 0.0
        self.conditional_legacy_weight = 1.0
        self._prfd_base_users = None
        self._conditional_response_signature = None

    def set_conditional_response(self, bank, gain, legacy_weight=1.0, band=0.1):
        if int(bank.order) != self.prism_key_recon_order:
            raise ValueError("Conditional bank and propagation order differ.")
        if not math.isfinite(float(gain)) or float(gain) < 0:
            raise ValueError("Conditional gain must be finite and nonnegative.")
        if not 0 <= float(legacy_weight) <= 1:
            raise ValueError("Legacy weight must be between zero and one.")
        if not math.isfinite(float(band)):
            raise ValueError("The background band must be finite.")
        if hasattr(bank, "means"):
            if bank.means.ndim != 3:
                raise ValueError("The conditional bank has not been fitted.")
            if bank.means.shape[1] != self.n_items or len(bank.user_folds) != self.n_users:
                raise ValueError("Conditional bank dimensions differ from the model.")
            bank._band_index(float(band))
        self.conditional_bank = bank.to(self.device)
        self.conditional_gain = float(gain)
        self.conditional_legacy_weight = float(legacy_weight)
        self.conditional_band = float(band)
        self._conditional_response_signature = (
            self.prism_key_recon_view,
            self.prism_key_recon_order,
            self.prism_key_recon_heat_beta,
            self.prfd_lift_scale,
        )

    @torch.no_grad()
    def log_order_responses(self, users):
        users = torch.as_tensor(users, dtype=torch.long, device=self.device)
        seed = self._seed_matrix(users)
        if seed is None:
            raise RuntimeError("Recent-interaction queries must be prepared first.")
        fields = self._key_graph_order_fields(seed)
        scale = max(self.prfd_lift_scale, 1e-8)
        return torch.stack([torch.log1p(scale * field.clamp_min(0.0)) for field in fields], dim=-1)

    def set_prfd_gain(self, gain):
        self.prfd_gain = float(gain)

    def set_recovery_gain(self, gain):
        """Override the recovery coefficient for scoring, or restore the checkpoint with None."""
        if gain is not None:
            gain = float(gain)
            if not math.isfinite(gain) or gain < 0:
                raise ValueError("Recovery gain must be finite and nonnegative.")
        self._recovery_gain_override = gain

    def _seed_matrix(self, users):
        item_table, weight_table = self._recent_seed(users)
        if item_table is None:
            return None
        seed = torch.zeros(
            (users.shape[0], self.n_items),
            dtype=torch.float32,
            device=self.device,
        )
        seed.scatter_add_(1, item_table, weight_table)
        return seed

    @torch.no_grad()
    def build_population_reference(self, batch_size=512):
        """Estimate the stable diffusion field shared across training users."""
        if not self.has_key_structure_cache():
            raise RuntimeError("The recent-interaction cache must be prepared first.")
        active_users = torch.nonzero(
            self.prism_recent_weight_table.sum(dim=1) > 0,
            as_tuple=False,
        ).flatten()
        reference = torch.zeros(
            (self.prism_key_recon_order, self.n_items),
            dtype=torch.float32,
            device=self.device,
        )
        count = 0
        for start in range(0, active_users.numel(), int(batch_size)):
            users = active_users[start : start + int(batch_size)]
            fields = self._key_graph_order_fields(self._seed_matrix(users))
            for step, field in enumerate(fields):
                reference[step].add_(field.sum(dim=0))
            del field, fields
            count += users.numel()
        self.prfd_population_reference = reference / max(count, 1)
        return self.prfd_population_reference

    def _population_normalized_order_fields(self, order_fields):
        """Express each personal field as lift over the population reference."""
        expected_shape = (self.prism_key_recon_order, self.n_items)
        if tuple(self.prfd_population_reference.shape) != expected_shape:
            raise RuntimeError("Population diffusion reference has not been built.")
        lifts = []
        scale = max(self.prfd_lift_scale, 1e-8)
        for step, field in enumerate(order_fields):
            reference = self.prfd_population_reference[step].unsqueeze(0)
            lift = torch.log1p(scale * field.clamp_min(0.0))
            lift = lift - torch.log1p(scale * reference.clamp_min(0.0))
            lifts.append(self._row_zscore(lift))
        return lifts

    @torch.no_grad()
    def prepare_prfd_context(self):
        """Freeze the backbone context used by candidate-conditioned routing."""
        components = self._prism_score_components()
        base_embeds = self._blend_score_embeddings(components)
        base_users, base_items = torch.split(
            base_embeds,
            [self.n_users, self.n_items],
            dim=0,
        )
        _, recent_items = torch.split(
            components["baseline"],
            [self.n_users, self.n_items],
            dim=0,
        )
        self._prfd_base_users = base_users.detach()
        self._prfd_base_items = base_items.detach()
        self._prfd_recent_items = recent_items.detach()

    def clear_prfd_context(self):
        self._prfd_base_users = self._prfd_base_items = self._prfd_recent_items = None

    def _ensure_prfd_context(self):
        if self._prfd_base_users is None:
            self.prepare_prfd_context()

    def _unweighted_components(self, users):
        """Compute item-wise terms once, before any ranking coefficients or masks."""
        self._ensure_prfd_context()
        user_context = self._prfd_base_users[users]
        item_context = self._prfd_base_items
        matching = self._row_zscore(user_context @ item_context.transpose(0, 1))
        recent_scores = None
        recent_user = self._recent_user_vectors(users, self._prfd_recent_items)
        if recent_user is not None:
            recent_scores = self._row_zscore(recent_user @ self._prfd_recent_items.transpose(0, 1))

        seed = self._seed_matrix(users)
        if seed is None:
            return matching, recent_scores, None, None, torch.zeros_like(matching), None
        order_fields = self._key_graph_order_fields(seed)
        graph_field = self._combine_key_graph_order_fields(seed, order_fields)
        recovery = self._normalize_key_scores(graph_field)
        popularity = None
        if self.prism_pop_bias.numel() == self.n_items:
            popularity = self.prism_pop_bias.unsqueeze(0)
        if self.prfd_enabled:
            order_lifts = self._population_normalized_order_fields(order_fields)
            marginal = self.rank_functional_filter.full_scores(order_lifts, matching)
        else:
            marginal = torch.zeros_like(matching)
        return matching, recent_scores, recovery, popularity, marginal, order_fields

    def score_components(self, users, return_response_context=False):
        matching, recent, recovery, pop, marginal, fields = self._unweighted_components(users)
        base_scores = matching
        if recent is not None:
            base_scores = base_scores + self.prism_recent_alpha * recent
        if recovery is not None:
            gain = getattr(self, "_recovery_gain_override", None)
            if gain is None:
                gain = self._key_recon_gamma()
            base_scores = base_scores + gain * recovery
        if pop is not None and self.prism_pop_alpha != 0:
            base_scores = base_scores + self.prism_pop_alpha * pop
        if return_response_context:
            return base_scores, marginal, fields, matching if fields is not None else marginal
        return base_scores, marginal

    def _require_conditional_bank(self):
        if self.conditional_bank is None:
            raise RuntimeError("Fit or load a conditional response bank first.")
        if self.conditional_bank.order != self.prism_key_recon_order:
            raise RuntimeError("Rebuild the conditional bank after changing propagation order.")
        signature = (
            self.prism_key_recon_view,
            self.prism_key_recon_order,
            self.prism_key_recon_heat_beta,
            self.prfd_lift_scale,
        )
        if (
            self._conditional_response_signature is not None
            and signature != self._conditional_response_signature
        ):
            raise RuntimeError("Rebuild the conditional bank after changing response settings.")

    def _conditional_terms(self, users, fields, matching, bands):
        if not bands:
            return {}
        if fields is None:
            return {float(b): torch.zeros_like(matching) for b in bands}
        scale = max(self.prfd_lift_scale, 1e-8)
        log_responses = torch.stack(
            [torch.log1p(scale * field.clamp_min(0.0)) for field in fields], dim=-1
        )
        compatibility = torch.sigmoid(matching)
        coefficients = self.rank_functional_filter.heat_coefficients
        if hasattr(self.conditional_bank, "weighted_transforms"):
            scores = self.conditional_bank.weighted_transforms(
                users, log_responses, bands, coefficients
            )
            for score in scores.values():
                score.mul_(compatibility)
            return scores
        conditional = {}
        for band in bands:
            calibrated = self.conditional_bank.transform(users, log_responses, band=float(band))
            conditional[float(band)] = compatibility * (calibrated * coefficients).sum(dim=-1)
        return conditional

    @torch.no_grad()
    def ranking_terms(self, users, bands=()):
        """Return normalized and gated scores for a batch of validation candidates.

        The popularity row broadcasts across users. Conditional keys are the requested
        float band values. An empty band sequence skips conditional calibration.
        """
        bands = (self.conditional_band,) if bands is None else tuple(map(float, bands))
        if bands:
            self._require_conditional_bank()
        match, recent, recovery, pop, marginal, fields = self._unweighted_components(users)
        return {
            "match": match,
            "recent": recent if recent is not None else torch.zeros_like(match),
            "recovery": recovery if recovery is not None else torch.zeros_like(match),
            "pop": pop if pop is not None else match.new_zeros((1, self.n_items)),
            "marginal": marginal,
            "conditional": self._conditional_terms(users, fields, match, bands),
        }

    @torch.no_grad()
    def conditional_score_components(self, users, bands=None):
        self._require_conditional_bank()
        base, legacy, fields, matching = self.score_components(users, return_response_context=True)
        bands = (self.conditional_band,) if bands is None else tuple(map(float, bands))
        conditional = self._conditional_terms(users, fields, matching, bands)
        return base, legacy, conditional

    def score_users(self, users, gain=None):
        applied_gain = self.prfd_gain if gain is None else float(gain)
        if self.conditional_gain == 0.0:
            base_scores, rank_scores = self.score_components(users)
            return base_scores + applied_gain * rank_scores
        base_scores, rank_scores, conditional = self.conditional_score_components(users)
        return (
            base_scores
            + applied_gain * self.conditional_legacy_weight * rank_scores
            + self.conditional_gain * conditional[self.conditional_band]
        )

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        return self.score_users(interaction[0])
