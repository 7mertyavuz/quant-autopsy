"""2nd-Order Asynchronous Rough-Path Levy Area + Stiefel Orthogonal Shock Detector.

Combines continuous-time exponential path signatures with Stiefel-manifold
orthogonal projection to flag flash crashes and toxic orderflow bursts online
without gradient-based retraining:
  - 1st-order signed path integral: exponential decay ``exp(-gamma * dt)``.
  - 2nd-order iterated integral & antisymmetric Levy Area: parabolic scaling
    ``exp(-2 * gamma * dt)`` capturing cross-channel temporal lead-lag asymmetry
    (e.g., aggressive sell pressure leading mid-price dislocation).
  - Orthogonal residual ``r_perp``: removes static drift component projected onto a
    Stiefel subspace, exposing sudden orthogonal regime ruptures cleanly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoughShockConfig:
    """Configuration for the 2nd-order Rough-Path + Stiefel shock detector."""

    gamma: float = 0.35          # exponential decay rate (1 / second)
    levy_weight: float = 1.0     # scaling of antisymmetric Levy Area features
    baseline_window: int = 120   # rolling causal window for z-score normalization
    z_threshold: float = 3.0     # anomaly flag threshold in baseline std units
    warm_min: int = 30           # minimum events before emitting alerts


@dataclass(frozen=True)
class ShockSignal:
    """Diagnostic output for an asynchronous event stream."""

    residual_norm: np.ndarray    # raw Stiefel orthogonal residual ||r_perp||
    shock_zscore: np.ndarray     # strictly causal z-score of residual norm
    is_shock: np.ndarray         # bool trigger mask (shock_zscore >= z_threshold)


class RoughShockDetector:
    """Causal 2nd-order Rough-Path + Stiefel shock detector (pure NumPy core)."""

    def __init__(self, n_channels: int = 2, config: RoughShockConfig | None = None):
        if n_channels < 2:
            raise ValueError("RoughShockDetector requires at least 2 channels for Levy Area.")
        self.n_channels = int(n_channels)
        self.config = config or RoughShockConfig()
        self.reset()

    def reset(self) -> None:
        d = self.n_channels
        self._s1 = np.zeros(d, dtype=float)
        self._s2 = np.zeros((d, d), dtype=float)
        self._last_x: np.ndarray | None = None
        self._last_t: float | None = None
        self._history: list[float] = []

        # Orthonormal Stiefel frame U (feature_dim x k) spanning normal regime manifold
        feat_dim = d + (d * (d - 1)) // 2 + d
        self._u: np.ndarray | None = None
        self._feat_dim = feat_dim

    def _encode_signature(self, x: np.ndarray, t: float) -> np.ndarray:
        if self._last_x is None or self._last_t is None:
            self._last_x = x.copy()
            self._last_t = float(t)
            return np.zeros(self._feat_dim, dtype=float)

        dt = max(float(t - self._last_t), 1e-4)
        dx = x - self._last_x
        g = self.config.gamma

        e1 = math.exp(-g * dt)
        e2 = math.exp(-2.0 * g * dt)

        # Iterated 2nd-order rough integral update before 1st-order update (Chen's identity)
        s1_decayed = e1 * self._s1
        cross_term = np.outer(s1_decayed, dx)
        self_term = 0.5 * np.outer(dx, dx)
        self._s2 = e2 * self._s2 + cross_term + self_term
        self._s1 = s1_decayed + dx

        # Antisymmetric Levy Area upper triangle
        levy = 0.5 * (self._s2 - self._s2.T)
        iu, ju = np.triu_indices(self.n_channels, k=1)
        levy_vec = self.config.levy_weight * levy[iu, ju]
        diag_energy = np.diag(self._s2)

        self._last_x = x.copy()
        self._last_t = float(t)
        return np.concatenate([self._s1, levy_vec, diag_energy])

    def fit_stiefel_basis(self, normal_features: np.ndarray, n_components: int = 2) -> None:
        """Fit orthonormal Stiefel basis ``U^T U = I`` on calm-regime signatures."""
        if normal_features.ndim != 2 or normal_features.shape[0] < 5:
            return
        centered = normal_features - np.mean(normal_features, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = max(1, min(n_components, vt.shape[0]))
        self._u = vt[:k].T.copy()

    def step(self, x: np.ndarray, t: float) -> tuple[float, float, bool]:
        """Process one asynchronous vector ``x`` at timestamp ``t``.

        Returns ``(orthogonal_residual_norm, causal_zscore, is_shock_flag)``.
        """
        vec = np.asarray(x, dtype=float)
        if len(vec) != self.n_channels:
            raise ValueError(f"Expected {self.n_channels} channels, got {len(vec)}.")

        feat = self._encode_signature(vec, t)

        # Lazily fit Stiefel basis from early baseline window if caller did not pre-fit
        if self._u is None:
            r_perp = feat
        else:
            proj = self._u @ (self._u.T @ feat)
            r_perp = feat - proj

        norm = float(np.linalg.norm(r_perp))

        # Strictly causal comparison against previous residual norms ONLY
        hist = self._history[-self.config.baseline_window :]
        if len(hist) >= self.config.warm_min:
            mu = float(np.mean(hist))
            sd = float(np.std(hist)) + 1e-9
            z = (norm - mu) / sd
            triggered = bool(z >= self.config.z_threshold)
        else:
            z = 0.0
            triggered = False

        self._history.append(norm)
        return norm, float(z), triggered

    def detect_stream(self, features: np.ndarray, timestamps: np.ndarray) -> ShockSignal:
        """Run causal detection over a pre-recorded multivariate stream ``(M, D)``."""
        self.reset()
        x_arr = np.asarray(features, dtype=float)
        t_arr = np.asarray(timestamps, dtype=float)
        if x_arr.shape[0] != len(t_arr):
            raise ValueError("features and timestamps must share first dimension M.")

        # Strictly causal warmup: fit Stiefel frame ONLY on [0 : warm_n) and suppress alerts prior to warm_n
        warm_n = min(max(self.config.warm_min, 30), max(10, len(t_arr) // 3))
        warm_feats = np.array([self._encode_signature(x_arr[i], float(t_arr[i])) for i in range(warm_n)])
        self.reset()
        self.fit_stiefel_basis(warm_feats, n_components=min(2, self._feat_dim - 1))

        norms = np.zeros(len(t_arr), dtype=float)
        zscores = np.zeros(len(t_arr), dtype=float)
        flags = np.zeros(len(t_arr), dtype=bool)
        for i in range(len(t_arr)):
            n_i, z_i, f_i = self.step(x_arr[i], float(t_arr[i]))
            norms[i] = n_i
            zscores[i] = z_i
            flags[i] = f_i if i >= warm_n else False
        return ShockSignal(residual_norm=norms, shock_zscore=zscores, is_shock=flags)
