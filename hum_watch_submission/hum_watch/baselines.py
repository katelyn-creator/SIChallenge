"""Symmetric Comparison Baselines for Hum Watch Validation.

Every baseline supports identical data splits, identical quality-gate masking,
and identical k-of-m persistence rules to enforce Epistemic Charter Rule #4
("Symmetric Judgment"). We also expose an un-gated adaptive rolling buffer
baseline specifically to reproduce the historical failed hypothesis documented
in Section 8 ("Adaptive Buffer Corruption").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .config import PipelineConfig
from .features import build_physics_design_matrix, build_thermal_design_matrix
from .models import temporal_persistence


@dataclass
class BaselineOutput:
    scores: np.ndarray
    alert_flags: np.ndarray
    threshold: float


class FixedThresholdBaseline:
    """Naive static 3-sigma threshold directly on raw/filtered sensor magnitudes (ignores V^2, I^2)."""

    def __init__(self, cfg: PipelineConfig = PipelineConfig(), z_thresh: float = 3.0) -> None:
        self.cfg = cfg
        self.z_thresh = z_thresh
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, features: np.ndarray, valid_mask: np.ndarray, day_index: np.ndarray) -> "FixedThresholdBaseline":
        tr = (day_index < self.cfg.train_days + self.cfg.cal_days) & valid_mask
        F = features[tr]
        self.mean = np.mean(F, axis=0)
        self.std = np.maximum(np.std(F, axis=0, ddof=1 if len(F) > 1 else 0), 1e-3)
        return self

    def predict(self, features: np.ndarray, valid_mask: np.ndarray) -> BaselineOutput:
        safe_f = np.nan_to_num(features, nan=0.0)
        z = (safe_f - self.mean[None, :]) / self.std[None, :]
        # Naive max positive exceedance across harmonics + temperature
        scores = np.max(np.maximum(z, 0.0), axis=1)
        exceed = (scores > self.z_thresh) & valid_mask
        alerts = temporal_persistence(exceed, k=self.cfg.persistence_k, m=self.cfg.persistence_m)
        return BaselineOutput(scores=scores, alert_flags=alerts, threshold=self.z_thresh)


class PooledRidgeBaseline:
    """Cross-unit pooled regression model (loses unit-specific mounting/clamp physics)."""

    def __init__(self, cfg: PipelineConfig = PipelineConfig(), ridge_lambda: float = 1e-2) -> None:
        self.cfg = cfg
        self.ridge_lambda = ridge_lambda
        self.w_mech: Optional[np.ndarray] = None
        self.w_th: Optional[np.ndarray] = None
        self.res_std: Optional[np.ndarray] = None
        self.threshold: float = 3.0

    def fit_fleet(
        self,
        features_list: List[np.ndarray],
        v_list: List[np.ndarray],
        i_list: List[np.ndarray],
        amb_list: List[np.ndarray],
        day_list: List[np.ndarray],
        valid_list: List[np.ndarray],
    ) -> "PooledRidgeBaseline":
        X_m_all, X_t_all, F_all = [], [], []
        X_m_cal, X_t_cal, F_cal = [], [], []
        for f, v, i, a, d, m in zip(features_list, v_list, i_list, amb_list, day_list, valid_list):
            tr = (d < self.cfg.train_days) & m
            cal = (d >= self.cfg.train_days) & (d < self.cfg.train_days + self.cfg.cal_days) & m
            if np.any(tr):
                X_m_all.append(build_physics_design_matrix(v[tr], i[tr], a[tr]))
                X_t_all.append(build_thermal_design_matrix(v[tr], i[tr]))
                F_all.append(f[tr])
            if np.any(cal):
                X_m_cal.append(build_physics_design_matrix(v[cal], i[cal], a[cal]))
                X_t_cal.append(build_thermal_design_matrix(v[cal], i[cal]))
                F_cal.append(f[cal])

        Xm = np.vstack(X_m_all)
        Xt = np.vstack(X_t_all)
        F = np.vstack(F_all)
        reg_m = np.eye(Xm.shape[1]) * self.ridge_lambda
        reg_m[0, 0] = 1e-6
        reg_t = np.eye(Xt.shape[1]) * self.ridge_lambda
        reg_t[0, 0] = 1e-6
        self.w_mech = np.linalg.solve(Xm.T @ Xm + reg_m, Xm.T @ F[:, 0:8])
        self.w_th = np.linalg.solve(Xt.T @ Xt + reg_t, Xt.T @ F[:, 8])
        res_tr = F - np.column_stack([Xm @ self.w_mech, Xt @ self.w_th])
        self.res_std = np.maximum(np.std(res_tr, axis=0, ddof=1), 1e-3)
        # Pooled 3-sigma-like calibration threshold from pooled fleet calibration residuals
        if X_m_cal:
            Xmc = np.vstack(X_m_cal)
            Xtc = np.vstack(X_t_cal)
            Fc = np.vstack(F_cal)
            res_c = Fc - np.column_stack([Xmc @ self.w_mech, Xtc @ self.w_th])
            z_c = np.max(np.maximum(res_c / self.res_std[None, :], 0.0), axis=1)
            self.threshold = float(np.quantile(z_c, 0.99))
        return self

    def predict(
        self,
        features: np.ndarray,
        voltage_pu: np.ndarray,
        current_pu: np.ndarray,
        ambient_c: np.ndarray,
        valid_mask: np.ndarray,
    ) -> BaselineOutput:
        safe_f = np.nan_to_num(features, nan=0.0)
        Xm = build_physics_design_matrix(voltage_pu, current_pu, ambient_c)
        Xt = build_thermal_design_matrix(voltage_pu, current_pu)
        res = safe_f - np.column_stack([Xm @ self.w_mech, Xt @ self.w_th])
        scores = np.max(np.maximum(res / self.res_std[None, :], 0.0), axis=1)
        exceed = (scores > self.threshold) & valid_mask
        alerts = temporal_persistence(exceed, k=self.cfg.persistence_k, m=self.cfg.persistence_m)
        return BaselineOutput(scores=scores, alert_flags=alerts, threshold=self.threshold)


class UngatedAdaptiveBufferBaseline:
    """Reproduces Section 8 failed hypothesis: rolling adaptation absorbs persistent faults!

    When a fault persists inside the rolling baseline window without an anomaly gate,
    the buffer corrupts its own reference mean, causing sensitivity to collapse.
    """

    def __init__(self, cfg: PipelineConfig = PipelineConfig(), buffer_windows: int = 48) -> None:
        self.cfg = cfg
        self.buffer_windows = buffer_windows

    def run_stream(
        self,
        features: np.ndarray,
        voltage_pu: np.ndarray,
        current_pu: np.ndarray,
        ambient_c: np.ndarray,
        day_index: np.ndarray,
        valid_mask: np.ndarray,
    ) -> BaselineOutput:
        # Fit simple initial physics model on train days
        tr = (day_index < self.cfg.train_days) & valid_mask
        Xm = build_physics_design_matrix(voltage_pu, current_pu, ambient_c)
        Xt = build_thermal_design_matrix(voltage_pu, current_pu)
        reg_m = np.eye(Xm.shape[1]) * 1e-2
        reg_m[0, 0] = 1e-6
        reg_t = np.eye(Xt.shape[1]) * 1e-2
        reg_t[0, 0] = 1e-6
        wm = np.linalg.solve(Xm[tr].T @ Xm[tr] + reg_m, Xm[tr].T @ features[tr, 0:8])
        wt = np.linalg.solve(Xt[tr].T @ Xt[tr] + reg_t, Xt[tr].T @ features[tr, 8])

        safe_f = np.nan_to_num(features, nan=0.0)
        res = safe_f - np.column_stack([Xm @ wm, Xt @ wt])
        std = np.maximum(np.std(res[tr], axis=0, ddof=1), 1e-3)

        n = len(features)
        scores = np.zeros(n, dtype=np.float64)
        buf: List[np.ndarray] = list(res[tr][-self.buffer_windows :])
        for t in range(n):
            if not valid_mask[t]:
                continue
            ref_mean = np.mean(buf, axis=0)
            z = np.maximum((res[t] - ref_mean) / std, 0.0)
            scores[t] = float(np.sqrt(np.mean(z ** 2)))
            # UN-GATED bug: blindly absorbs anomalous readings into the baseline!
            if day_index[t] >= self.cfg.train_days:
                buf.append(res[t])
                if len(buf) > self.buffer_windows:
                    buf.pop(0)

        cal = (day_index >= self.cfg.train_days) & (day_index < self.cfg.train_days + self.cfg.cal_days) & valid_mask
        thr = float(np.quantile(scores[cal], 0.99)) if np.any(cal) else 3.0
        alerts = temporal_persistence((scores > thr) & valid_mask, k=self.cfg.persistence_k, m=self.cfg.persistence_m)
        return BaselineOutput(scores=scores, alert_flags=alerts, threshold=thr)
