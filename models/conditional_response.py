"""Cross-fitted, candidate-wise conditional structural response calibration.

Inputs are log responses, with the last axis ordered from one hop to L hops.
No held-out relevance labels are accepted by this module.  Reference fitting,
band calibration, and the users being scored occupy separate deterministic
folds.  The bands describe reference responses, not calibrated p-values.
"""

from __future__ import annotations

import copy
from typing import Callable, Optional

import numpy as np
import torch
from torch import nn


class ConditionalResponseBank(nn.Module):
    """Cached matched-background moments, triangular whitening, and bands."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        order: int,
        group_bins: int = 2,
        fit_cap: int = 256,
        calibration_cap: int = 128,
        shrinkage: float = 0.1,
        variance_floor: float = 1e-6,
        reference_seed: int = 20261130,
    ):
        super().__init__()
        if int(order) < 1 or int(group_bins) < 1:
            raise ValueError("order and group_bins must be positive")
        if int(fit_cap) < 1 or int(calibration_cap) < 1:
            raise ValueError("Reference sample caps must be positive")
        if not 0.0 <= float(shrinkage) <= 1.0:
            raise ValueError("shrinkage must be in [0, 1]")
        if not np.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be finite and positive")
        self.order = int(order)
        self.group_bins = int(group_bins)
        self.fit_cap = int(fit_cap)
        self.calibration_cap = int(calibration_cap)
        self.shrinkage = float(shrinkage)
        self.variance_floor = float(variance_floor)
        self.reference_seed = int(reference_seed)
        for name in ("means", "inverse_cholesky", "lower_bounds", "upper_bounds"):
            self.register_buffer(name, torch.empty(0, dtype=torch.float32))
        for name in ("user_folds", "user_groups"):
            self.register_buffer(name, torch.empty(0, dtype=torch.long))
        for name in ("active_users", "valid_cells"):
            self.register_buffer(name, torch.empty(0, dtype=torch.bool))
        self.register_buffer("band_values", torch.empty(0, dtype=torch.float64))
        self.metadata = {}

    def get_config(self):
        return {
            "order": self.order,
            "group_bins": self.group_bins,
            "fit_cap": self.fit_cap,
            "calibration_cap": self.calibration_cap,
            "shrinkage": self.shrinkage,
            "variance_floor": self.variance_floor,
            "reference_seed": self.reference_seed,
        }

    def get_extra_state(self):
        return {
            "format_version": self.FORMAT_VERSION,
            "config": self.get_config(),
            "metadata": copy.deepcopy(self.metadata),
        }

    def set_extra_state(self, state):
        if state.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("Unsupported conditional-response bank format")
        for name, value in state["config"].items():
            setattr(self, name, value)
        self.metadata = copy.deepcopy(state.get("metadata", {}))

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        for name, current in tuple(self._buffers.items()):
            key = prefix + name
            if key in state_dict:
                incoming = state_dict[key]
                self._buffers[name] = torch.empty_like(incoming, device=current.device)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def export_state(self):
        state = {}
        for key, value in self.state_dict().items():
            state[key] = (
                value.detach().cpu().clone() if torch.is_tensor(value) else copy.deepcopy(value)
            )
        return {
            "format_version": self.FORMAT_VERSION,
            "config": self.get_config(),
            "state_dict": state,
        }

    @classmethod
    def from_export(cls, artifact, device=None):
        if artifact.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported conditional-response bank format")
        bank = cls(**artifact["config"])
        bank.load_state_dict(artifact["state_dict"], strict=True)
        return bank if device is None else bank.to(device)

    @staticmethod
    def _cuts(values, bins):
        if len(values) == 0 or bins == 1:
            return np.empty(0, dtype=np.float64)
        cuts = np.unique(np.quantile(values, np.arange(1, bins) / bins))
        return cuts[(cuts > values.min()) & (cuts < values.max())]

    def _sample(self, pool, cap, fold, group, role):
        pool = np.asarray(pool, dtype=np.int64)
        if len(pool) <= cap:
            return pool.copy()
        rng = np.random.default_rng(
            np.random.SeedSequence([self.reference_seed, int(fold), int(group) + 1, int(role)])
        )
        return np.sort(rng.choice(pool, size=cap, replace=False))

    def _collect(self, provider, users, batch_size):
        parts = []
        for start in range(0, len(users), batch_size):
            response = provider(users[start : start + batch_size])
            if not torch.is_tensor(response):
                response = torch.as_tensor(response)
            if response.ndim != 3 or response.shape[0] != min(batch_size, len(users) - start):
                raise ValueError("Response provider must return [users, items, order]")
            if response.shape[-1] != self.order:
                raise ValueError("Provider propagation order does not match the bank")
            if not torch.isfinite(response).all():
                raise ValueError("Reference log responses must be finite")
            response = response.detach().to(dtype=torch.float32)
            if not torch.isfinite(response).all():
                raise ValueError("Reference log responses must be representable in float32")
            parts.append(response)
        if not parts:
            raise ValueError("Cannot collect an empty reference set")
        return torch.cat(parts, dim=0)

    def _moments(self, responses):
        values = responses.to(dtype=torch.float64)
        mean = values.mean(dim=0)
        centered = values - mean
        covariance = torch.einsum("bil,bim->ilm", centered, centered)
        covariance /= max(len(values) - 1, 1)
        diagonal = torch.diagonal(covariance, dim1=-2, dim2=-1)
        covariance = (1.0 - self.shrinkage) * covariance + self.shrinkage * torch.diag_embed(
            diagonal
        )
        identity = torch.eye(self.order, dtype=values.dtype, device=values.device)
        covariance = covariance + self.variance_floor * identity
        chol, info = torch.linalg.cholesky_ex(covariance)
        jitter_steps = 0
        while bool(torch.any(info != 0)) and jitter_steps < 5:
            jitter_steps += 1
            covariance = covariance + (self.variance_floor * 10**jitter_steps) * identity
            chol, info = torch.linalg.cholesky_ex(covariance)
        if bool(torch.any(info != 0)):
            raise RuntimeError("Conditional-response covariance could not be stabilized")
        inverse = torch.linalg.solve_triangular(
            chol,
            identity.expand_as(chol),
            upper=False,
        )
        mean, inverse = mean.float(), inverse.float()
        if not torch.isfinite(mean).all() or not torch.isfinite(inverse).all():
            raise ValueError("Fitted conditional-response statistics must be finite in float32")
        return mean, inverse, jitter_steps

    @staticmethod
    def _whiten(responses, mean, inverse):
        return torch.einsum("ikl,bil->bik", inverse, responses - mean)

    @torch.no_grad()
    def fit(
        self,
        response_provider: Callable,
        history_lengths,
        mean_query_popularity,
        active=None,
        batch_size: int = 128,
        bands=(0.0, 0.1, 0.2),
        progress: Optional[Callable] = None,
    ):
        """Fit a three-fold bank using only visible-history covariates.

        For target fold f, fold (f+1)%3 fits moments and fold (f+2)%3
        calibrates bands. Sparse matched groups fall back to the corresponding
        whole reference fold. A band of zero disables band filtering. Other
        values alpha use the alpha and 1-alpha empirical quantiles.
        """
        lengths = np.asarray(history_lengths, dtype=np.float64)
        popularity = np.asarray(mean_query_popularity, dtype=np.float64)
        if lengths.ndim != 1 or len(lengths) == 0 or popularity.shape != lengths.shape:
            raise ValueError("History and popularity arrays must be equally sized nonempty vectors")
        if not np.isfinite(lengths).all() or not np.isfinite(popularity).all():
            raise ValueError("History matching covariates must be finite")
        if np.any(lengths < 0) or np.any(popularity < 0):
            raise ValueError("History matching covariates must be nonnegative")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        enabled = lengths > 0
        if active is not None:
            active = np.asarray(active, dtype=bool)
            if active.shape != lengths.shape:
                raise ValueError("active mask must match the user count")
            enabled &= active
        band_values = tuple(sorted(set(float(value) for value in bands)))
        if not band_values or any(
            not np.isfinite(value) or not 0 <= value < 0.5 for value in band_values
        ):
            raise ValueError("bands must contain finite values in [0, 0.5)")
        active_ids = np.flatnonzero(enabled)
        log_lengths, log_popularity = np.log1p(lengths), np.log1p(popularity)
        length_cuts = self._cuts(log_lengths[enabled], self.group_bins)
        popularity_cuts = self._cuts(log_popularity[enabled], self.group_bins)
        groups = np.searchsorted(length_cuts, log_lengths, side="left")
        groups = groups * (len(popularity_cuts) + 1)
        groups += np.searchsorted(popularity_cuts, log_popularity, side="left")
        n_groups = (len(length_cuts) + 1) * (len(popularity_cuts) + 1)
        folds = np.arange(len(lengths), dtype=np.int64) % 3
        rng = np.random.default_rng(self.reference_seed)
        shuffled = rng.permutation(active_ids)
        folds[shuffled] = np.arange(len(shuffled), dtype=np.int64) % 3
        probe_ids = active_ids[:1] if len(active_ids) else np.array([0], dtype=np.int64)
        probe = self._collect(response_provider, probe_ids, batch_size)
        n_items, device = int(probe.shape[1]), probe.device
        if n_items < 1:
            raise ValueError("The response provider must expose at least one item")
        cells = 3 * n_groups
        self.means = torch.zeros(cells, n_items, self.order, device=device)
        self.inverse_cholesky = torch.zeros(cells, n_items, self.order, self.order, device=device)
        self.lower_bounds = torch.zeros(len(band_values), cells, n_items, self.order, device=device)
        self.upper_bounds = torch.zeros_like(self.lower_bounds)
        self.valid_cells = torch.zeros(cells, dtype=torch.bool, device=device)
        self.user_folds = torch.as_tensor(folds, dtype=torch.long, device=device)
        self.user_groups = torch.as_tensor(groups, dtype=torch.long, device=device)
        self.active_users = torch.as_tensor(enabled, dtype=torch.bool, device=device)
        self.band_values = torch.as_tensor(band_values, dtype=torch.float64, device=device)
        self.metadata = {
            "format_version": self.FORMAT_VERSION,
            "n_users": len(lengths),
            "n_active_users": len(active_ids),
            "n_items": n_items,
            "n_groups": n_groups,
            "history_log_cutpoints": length_cuts.tolist(),
            "popularity_log_cutpoints": popularity_cuts.tolist(),
            "fold_assignment": "seeded permutation of active users, balanced over three folds",
            "matching": "quantile groups of log1p visible history length and log1p mean query popularity",
            "minimum_group_reference_count": max(8, 2 * self.order),
            "bands": list(band_values),
            "cells": [],
        }
        minimum = max(8, 2 * self.order)
        for target_fold in range(3):
            fit_fold, calibration_fold = (target_fold + 1) % 3, (target_fold + 2) % 3
            fit_global = active_ids[folds[active_ids] == fit_fold]
            calibration_global = active_ids[folds[active_ids] == calibration_fold]
            for group in range(n_groups):
                cell = target_fold * n_groups + group
                fit_pool = fit_global[groups[fit_global] == group]
                calibration_pool = calibration_global[groups[calibration_global] == group]
                fit_fallback, calibration_fallback = (
                    len(fit_pool) < minimum,
                    len(calibration_pool) < minimum,
                )
                if fit_fallback:
                    fit_pool = fit_global
                if calibration_fallback:
                    calibration_pool = calibration_global
                fit_users = self._sample(
                    fit_pool, self.fit_cap, target_fold, -1 if fit_fallback else group, 0
                )
                calibration_users = self._sample(
                    calibration_pool,
                    self.calibration_cap,
                    target_fold,
                    -1 if calibration_fallback else group,
                    1,
                )
                record = {
                    "target_fold": target_fold,
                    "group": group,
                    "fit_fold": fit_fold,
                    "calibration_fold": calibration_fold,
                    "fit_pool_count": len(fit_pool),
                    "calibration_pool_count": len(calibration_pool),
                    "fit_global_fallback": bool(fit_fallback),
                    "calibration_global_fallback": bool(calibration_fallback),
                    "fit_users": fit_users.tolist(),
                    "calibration_users": calibration_users.tolist(),
                    "valid": False,
                }
                if len(fit_users) and len(calibration_users):
                    fit_responses = self._collect(response_provider, fit_users, batch_size)
                    if fit_responses.shape[1] != n_items or fit_responses.device != device:
                        raise ValueError("Provider item count or device changed during fitting")
                    mean, inverse, jitter_steps = self._moments(fit_responses)
                    del fit_responses
                    calibration_responses = self._collect(
                        response_provider, calibration_users, batch_size
                    )
                    if (
                        calibration_responses.shape[1] != n_items
                        or calibration_responses.device != device
                    ):
                        raise ValueError("Provider item count or device changed during calibration")
                    evidence = self._whiten(calibration_responses, mean, inverse)
                    self.means[cell], self.inverse_cholesky[cell] = mean, inverse
                    for index, alpha in enumerate(band_values):
                        if alpha == 0.0:
                            continue
                        quantiles = torch.quantile(
                            evidence,
                            torch.tensor([alpha, 1.0 - alpha], device=device),
                            dim=0,
                        )
                        self.lower_bounds[index, cell] = quantiles[0].clamp_max(0.0)
                        self.upper_bounds[index, cell] = quantiles[1].clamp_min(0.0)
                    self.valid_cells[cell] = True
                    record.update(valid=True, cholesky_jitter_steps=jitter_steps)
                    del calibration_responses, evidence
                else:
                    record["reason"] = "Insufficient disjoint reference folds; neutral residual"
                self.metadata["cells"].append(record)
                if progress is not None:
                    progress(copy.deepcopy(record))
        return self

    def _inputs(self, users, logresponses):
        if self.means.ndim != 3:
            raise RuntimeError("Fit or load the conditional response bank before scoring")
        if not torch.is_tensor(logresponses) or logresponses.ndim != 3:
            raise ValueError("logresponses must have shape [users, items, order]")
        if logresponses.device != self.means.device:
            raise ValueError("Move the response bank and logresponses to the same device")
        users = torch.as_tensor(users, dtype=torch.long, device=self.user_folds.device).reshape(-1)
        if tuple(logresponses.shape) != (len(users), self.means.shape[1], self.order):
            raise ValueError("Scoring shape does not match the fitted response bank")
        if not torch.isfinite(logresponses).all():
            raise ValueError("Scoring log responses must be finite")
        if users.numel() and (
            bool(torch.any(users < 0)) or bool(torch.any(users >= len(self.user_folds)))
        ):
            raise IndexError("User id outside the fitted response bank")
        n_groups = self.means.shape[0] // 3
        cells = self.user_folds[users] * n_groups + self.user_groups[users]
        enabled = self.active_users[users] & self.valid_cells[cells]
        return users, cells, enabled

    def _band_index(self, band):
        band = float(band)
        if not np.isfinite(band):
            raise ValueError("Band must be finite")
        distance = torch.abs(self.band_values - band)
        if len(distance) == 0 or float(distance.min()) > 1e-8:
            raise ValueError(
                f"Band {band} was not fitted; available bands: {self.band_values.tolist()}"
            )
        return int(distance.argmin())

    def innovations(self, users, logresponses):
        """Return signed, standardized conditional increments in hop order."""
        _, cells, enabled = self._inputs(users, logresponses)
        output = torch.zeros_like(logresponses)
        for cell in torch.unique(cells[enabled]).tolist():
            rows = torch.nonzero(enabled & (cells == cell), as_tuple=False).flatten()
            output[rows] = self._whiten(
                logresponses[rows], self.means[cell], self.inverse_cholesky[cell]
            )
        return output

    def _filter_increments(self, increments, index, cell):
        above = torch.relu(increments - self.upper_bounds[index, cell])
        below = torch.relu(self.lower_bounds[index, cell] - increments)
        return torch.tanh(above - below)

    def transform(self, users, logresponses, band=0.1):
        """Return bounded signed evidence after reference-band filtering."""
        _, cells, enabled = self._inputs(users, logresponses)
        index = self._band_index(band)
        output = torch.zeros_like(logresponses)
        for cell in torch.unique(cells[enabled]).tolist():
            rows = torch.nonzero(enabled & (cells == cell), as_tuple=False).flatten()
            increments = self._whiten(
                logresponses[rows], self.means[cell], self.inverse_cholesky[cell]
            )
            output[rows] = self._filter_increments(increments, index, cell)
        return output

    def weighted_transforms(self, users, logresponses, bands, coefficients):
        """Whiten each reference cell once and aggregate each band over propagation steps."""
        _, cells, enabled = self._inputs(users, logresponses)
        indices = {float(band): self._band_index(band) for band in bands}
        scores = {band: logresponses.new_zeros(logresponses.shape[:2]) for band in indices}
        for cell in torch.unique(cells[enabled]).tolist():
            rows = torch.nonzero(enabled & (cells == cell), as_tuple=False).flatten()
            increments = self._whiten(
                logresponses[rows], self.means[cell], self.inverse_cholesky[cell]
            )
            for band, index in indices.items():
                filtered = self._filter_increments(increments, index, cell)
                scores[band][rows] = (filtered * coefficients).sum(dim=-1)
        return scores

    def classify(self, users, logresponses, band=0.1):
        """Return -1, 0, +1 for strong negative, weak, and strong positive."""
        _, cells, enabled = self._inputs(users, logresponses)
        index = self._band_index(band)
        output = torch.zeros_like(logresponses, dtype=torch.int8)
        for cell in torch.unique(cells[enabled]).tolist():
            rows = torch.nonzero(enabled & (cells == cell), as_tuple=False).flatten()
            increments = self._whiten(
                logresponses[rows], self.means[cell], self.inverse_cholesky[cell]
            )
            output[rows] = (increments > self.upper_bounds[index, cell]).to(torch.int8) - (
                increments < self.lower_bounds[index, cell]
            ).to(torch.int8)
        return output
