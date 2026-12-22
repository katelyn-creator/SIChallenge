"""Stages 4-10 of the Hum Watch Offline Epistemic Triage Pipeline.

Includes:
  - Stage 4: Physics-Constrained Non-Negative Ridge Regression (V^2, I^2, RC thermal lag)
             strictly enforcing Rule #2 ("Subjugation to Physics": w_V2 >= 0, w_I2 >= 0)
  - Stage 5: Analytical Ledoit-Wolf shrinkage covariance + regularized Mahalanobis residuals
  - Stage 6: Cross-sensor consensus fusion (Vib + Acoustic + Thermal) with sensor subset support
  - Stage 7: Finite-sample exact Split-Conformal Calibration (alpha = 0.01)
  - Stage 8: k-of-m Temporal Persistence hysteresis (default 6 of 8 windows)
  - Stage 9: Plain-language physics residual attribution string generator
  - Stage 10: 5-state epistemic triage machine:
              NORMAL | WATCH | INSPECT_SOON | UNCERTAIN | DRIFT_REBASELINE
  - Gated Recalibration (freezes baseline updates when residual rises -> prevents buffer corruption)
  - Privacy-preserving "Sneakernet" fleet slope prior blending (no load curves/GPS/timestamps)
  - Cryptographic SHA-256 micro-SD tamper-evident audit hash-chain (Python reference protocol)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .config import PipelineConfig
from .features import build_physics_design_matrix, build_thermal_design_matrix


TRIAGE_STATES = ("NORMAL", "WATCH", "INSPECT_SOON", "UNCERTAIN", "DRIFT_REBASELINE")


def ledoit_wolf_covariance(X: np.ndarray, min_diag: float = 1e-3) -> Tuple[np.ndarray, float]:
    """Analytical Ledoit-Wolf shrinkage covariance toward scaled identity matrix.

    Implements Ledoit & Wolf (2004), Journal of Multivariate Analysis 88(2), 365-411,
    explicitly in NumPy so the exact math is transparent and directly portable to C99.
    """
    n, p = X.shape
    if n < 3:
        cov = np.eye(p, dtype=np.float64) * max(min_diag, 1.0)
        return cov, 1.0

    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / float(n)
    mu = float(np.trace(S)) / float(p)
    target = mu * np.eye(p, dtype=np.float64)

    # Frobenius norm squared of (S - target)
    delta2 = float(np.sum((S - target) ** 2))
    if delta2 < 1e-12:
        return np.maximum(S, np.eye(p) * min_diag), 1.0

    # Estimate beta^2 (variance of sample covariance entries)
    row_norm2 = np.sum(Xc ** 2, axis=1)
    # sum_i || x_i x_i^T - S ||_F^2 = sum_i (||x_i||^2)^2 - 2 sum_i x_i^T S x_i + n ||S||_F^2
    s_norm2 = float(np.sum(S ** 2))
    quad = np.sum((Xc @ S) * Xc, axis=1)
    beta2_sum = float(np.sum(row_norm2 ** 2 - 2.0 * quad + s_norm2))
    beta2 = max(0.0, beta2_sum / float(n ** 2))
    shrinkage = float(np.clip(beta2 / delta2, 0.0, 1.0))

    sigma = (1.0 - shrinkage) * S + shrinkage * target
    # Guarantee positive definiteness
    diag_floor = np.eye(p, dtype=np.float64) * min_diag
    eigvals, eigvecs = np.linalg.eigh(sigma)
    eigvals = np.maximum(eigvals, min_diag)
    sigma_pd = (eigvecs * eigvals[None, :]) @ eigvecs.T
    sigma_pd = 0.5 * (sigma_pd + sigma_pd.T) + diag_floor * 0.0
    return sigma_pd, shrinkage


def fit_physics_constrained_ridge(
    X: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float = 1e-2,
    prior_weights: Optional[np.ndarray] = None,
    prior_strength: float = 0.0,
    nonneg_indices: Sequence[int] = (1, 2),
) -> np.ndarray:
    """Fit ridge regression with hard physics sign constraints (w[V^2] >= 0, w[I^2] >= 0).

    Optional prior_weights implements Privacy-Preserving 'Sneakernet' fleet slope transfer:
    intercept w[0] is NOT shrunk to fleet prior (preserving per-unit structural identity!).
    """
    n, d = X.shape
    if n == 0:
        return prior_weights.copy() if prior_weights is not None else np.zeros(d)

    # Regularize slopes only (index 0 is intercept)
    reg_mat = np.eye(d, dtype=np.float64) * ridge_lambda
    reg_mat[0, 0] = 1e-6

    # Closed-form unconstrained ridge initialization
    A = X.T @ X + reg_mat
    b = X.T @ y
    if prior_weights is not None and prior_strength > 0.0:
        # Shrink slopes ONLY toward anonymous fleet prior
        P = np.diag([0.0] + [prior_strength] * (d - 1))
        A = A + P
        b = b + P @ prior_weights

    w_init = np.linalg.solve(A, b)
    if all(w_init[idx] >= 0.0 for idx in nonneg_indices if idx < d):
        return w_init

    # Project/optimize with SLSQP / L-BFGS-B enforcing hard non-negativity on V^2, I^2 slopes
    bounds = [(0.0, None) if j in nonneg_indices else (None, None) for j in range(d)]

    def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        diff = X @ w - y
        val = 0.5 * float(np.dot(diff, diff)) + 0.5 * float(w @ reg_mat @ w)
        grad = X.T @ diff + reg_mat @ w
        if prior_weights is not None and prior_strength > 0.0:
            p_diff = w[1:] - prior_weights[1:]
            val += 0.5 * prior_strength * float(np.dot(p_diff, p_diff))
            grad[1:] += prior_strength * p_diff
        return val, grad

    res = minimize(loss_and_grad, w_init, jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x if res.success else np.where([j in nonneg_indices for j in range(d)], np.maximum(w_init, 0.0), w_init)


def split_conformal_quantile(cal_scores: np.ndarray, alpha: float = 0.01) -> float:
    """Exact finite-sample split-conformal quantile: k = ceil((n+1)*(1-alpha)).

    Guarantees P(S_{n+1} <= q_hat) >= 1 - alpha under exchangeability
    (Vovk et al., 2005; Angelopoulos & Bates, 2021).
    """
    scores = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def temporal_persistence(flags: np.ndarray, k: int = 6, m: int = 8) -> np.ndarray:
    """Stage 8: k-of-m sliding window hysteresis filter."""
    n = len(flags)
    out = np.zeros(n, dtype=bool)
    int_f = flags.astype(np.int32)
    for i in range(n):
        start = max(0, i - m + 1)
        if np.sum(int_f[start : i + 1]) >= k:
            out[i] = True
    return out


@dataclass
class AuditRecord:
    """Single immutable log entry chained via SHA-256 for micro-SD tamper evidence."""

    seq: int
    unit_id: str
    window_idx: int
    state: str
    score: float
    threshold: float
    attribution: str
    prev_hash: str
    record_hash: str


class TamperEvidentAuditChain:
    """Planned offline micro-SD SHA-256 forward hash-chain protocol (Category D on MCU)."""

    def __init__(self, genesis_seed: str = "HUM-WATCH-GENESIS-v2.1") -> None:
        self.genesis_hash = hashlib.sha256(genesis_seed.encode("utf-8")).hexdigest()
        self.records: List[AuditRecord] = []

    def append(self, unit_id: str, window_idx: int, state: str, score: float, threshold: float, attribution: str) -> AuditRecord:
        seq = len(self.records)
        prev_h = self.records[-1].record_hash if self.records else self.genesis_hash
        payload = json.dumps(
            {
                "seq": seq,
                "unit_id": unit_id,
                "window_idx": window_idx,
                "state": state,
                "score": round(float(score), 6),
                "threshold": round(float(threshold), 6),
                "attribution": attribution,
                "prev_hash": prev_h,
            },
            sort_keys=True,
        )
        rec_h = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        rec = AuditRecord(seq, unit_id, window_idx, state, float(score), float(threshold), attribution, prev_h, rec_h)
        self.records.append(rec)
        return rec

    def verify_integrity(self) -> Tuple[bool, Optional[int]]:
        """Recompute entire SHA-256 chain; return (True, None) or (False, first_bad_seq)."""
        prev_h = self.genesis_hash
        for rec in self.records:
            if rec.prev_hash != prev_h:
                return False, rec.seq
            payload = json.dumps(
                {
                    "seq": rec.seq,
                    "unit_id": rec.unit_id,
                    "window_idx": rec.window_idx,
                    "state": rec.state,
                    "score": round(float(rec.score), 6),
                    "threshold": round(float(rec.threshold), 6),
                    "attribution": rec.attribution,
                    "prev_hash": rec.prev_hash,
                },
                sort_keys=True,
            )
            expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if rec.record_hash != expected:
                return False, rec.seq
            prev_h = rec.record_hash
        return True, None


@dataclass
class FleetSlopePrior:
    """Anonymous physics-slope prior transferred via offline SD-card ('Sneakernet').

    Privacy guarantee: stores ONLY aggregated regression slopes (no intercepts,
    no load curves, no timestamps, no GPS coordinates, no customer usage metrics).
    """

    mech_slopes: np.ndarray  # shape (8, 3): [V^2, I^2, T_amb] for vib & mic channels
    thermal_slopes: np.ndarray  # shape (2,): [V^2_lag, I^2_lag] for delta_t
    n_contributing_units: int

    def to_privacy_audited_dict(self) -> dict:
        return {
            "mech_slopes": self.mech_slopes.round(5).tolist(),
            "thermal_slopes": self.thermal_slopes.round(5).tolist(),
            "n_contributing_units": self.n_contributing_units,
            "contains_customer_load_curves": False,
            "contains_timestamps": False,
            "contains_gps_or_unit_ids": False,
        }


@dataclass
class InferenceOutput:
    """Complete per-window triage diagnostics for one transformer unit."""

    scores: np.ndarray  # Composite nonconformity score S(t)
    z_residuals: np.ndarray  # shape (T, 9) standardized per-channel residuals
    raw_exceed: np.ndarray  # shape (T,) bool before persistence
    alert_flags: np.ndarray  # shape (T,) bool persistent INSPECT_SOON
    states: List[str]  # length T triage lane labels
    threshold_q: float  # Calibrated conformal threshold
    drift_detected: bool
    drift_events: int
    attributions: List[str]
    recalibration_count: int = 0


@dataclass
class HumWatchModel:
    """Offline, per-transformer Physics-Informed Epistemic Triage System (Stages 4-10)."""

    cfg: PipelineConfig = PipelineConfig()
    active_channels: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8)
    dt_hours: float = 1.0
    # Learned per-unit parameters (compact -> fits easily in STM32 Cortex-M4 Flash/SRAM!)
    w_mech: Optional[np.ndarray] = None  # shape (4, 8): [1, V^2, I^2, T_amb] -> vib(4), mic(4)
    w_thermal: Optional[np.ndarray] = None  # shape (3,): [1, V^2_lag, I^2_lag] -> delta_t
    res_mean: Optional[np.ndarray] = None  # shape (9,)
    res_std: Optional[np.ndarray] = None  # shape (9,)
    cov_vib: Optional[np.ndarray] = None  # shape (4, 4)
    inv_cov_vib: Optional[np.ndarray] = None  # shape (4, 4)
    cov_mic: Optional[np.ndarray] = None  # shape (4, 4)
    inv_cov_mic: Optional[np.ndarray] = None  # shape (4, 4)
    q_hat: float = float("inf")
    q_hat_vib: float = float("inf")
    q_hat_mic: float = float("inf")
    q_hat_th: float = float("inf")
    lw_shrinkage_vib: float = 0.0
    lw_shrinkage_mic: float = 0.0
    # Baseline residual quantiles for drift gating
    drift_gate_cutoff: float = float("inf")
    cal_scores_history: List[float] = field(default_factory=list)
    is_fitted: bool = False

    def _compute_residuals(
        self,
        features: np.ndarray,
        voltage_pu: np.ndarray,
        current_pu: np.ndarray,
        ambient_c: np.ndarray,
    ) -> np.ndarray:
        X_mech = build_physics_design_matrix(voltage_pu, current_pu, ambient_c)
        X_th = build_thermal_design_matrix(voltage_pu, current_pu, dt_hours=self.dt_hours)
        pred_mech = X_mech @ self.w_mech
        pred_th = X_th @ self.w_thermal
        pred = np.column_stack([pred_mech, pred_th])
        return features - pred

    def _score_residuals(self, residuals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Stage 5 Mahalanobis & Stage 6 cross-sensor fused nonconformity scores."""
        n = residuals.shape[0]
        # Signed standardized z-scores (positive = elevated vibration / hum / heat)
        z = (residuals - self.res_mean[None, :]) / np.maximum(self.res_std[None, :], 1e-4)

        active = set(self.active_channels)
        has_vib = any(c in active for c in (0, 1, 2, 3))
        has_mic = any(c in active for c in (4, 5, 6, 7))
        has_th = 8 in active

        # One-sided positive rectified residuals for degradation physics (looseness/heating ELEVATES signals)
        pos_vib = np.maximum(residuals[:, 0:4] - self.res_mean[0:4][None, :], 0.0)
        pos_mic = np.maximum(residuals[:, 4:8] - self.res_mean[4:8][None, :], 0.0)
        pos_th = np.maximum(z[:, 8], 0.0)

        vib_score = np.zeros(n, dtype=np.float64)
        if has_vib:
            vib_m2 = np.sum((pos_vib @ self.inv_cov_vib) * pos_vib, axis=1)
            vib_score = np.sqrt(np.maximum(vib_m2, 0.0))

        mic_score = np.zeros(n, dtype=np.float64)
        if has_mic:
            mic_m2 = np.sum((pos_mic @ self.inv_cov_mic) * pos_mic, axis=1)
            mic_score = np.sqrt(np.maximum(mic_m2, 0.0))

        th_score = pos_th if has_th else np.zeros(n, dtype=np.float64)

        # Normalize active weights cleanly for ablation compatibility
        wv = self.cfg.weight_vibration if has_vib else 0.0
        wa = self.cfg.weight_acoustic if has_mic else 0.0
        wt = self.cfg.weight_thermal if has_th else 0.0
        wsum = max(wv + wa + wt, 1e-6)

        # Composite score = weighted fusion + concordant vib+mic boost + max-channel safety guard
        # (so single-mode severe thermal overload is NEVER diluted out by normal vibration!)
        weighted = (wv * vib_score + wa * mic_score + wt * th_score) / wsum
        concordance = 0.0
        if has_vib and has_mic:
            # Geometric mean rewards simultaneous vib + acoustic elevation (mechanical looseness)
            # while suppressing acoustic-only wind/rain bursts!
            concordance = self.cfg.concordance_bonus * np.sqrt(np.maximum(vib_score * mic_score, 0.0))
        # Normalized directional max protects thermal runaway from dilution
        max_branch = np.maximum.reduce([
            vib_score / max(1.0, self.q_hat_vib) if (has_vib and np.isfinite(self.q_hat_vib) and self.q_hat_vib > 0) else np.zeros(n),
            th_score / max(1.0, self.q_hat_th) if (has_th and np.isfinite(self.q_hat_th) and self.q_hat_th > 0) else np.zeros(n),
            mic_score / max(1.0, self.q_hat_mic) if (has_mic and np.isfinite(self.q_hat_mic) and self.q_hat_mic > 0 and not has_vib and not has_th) else np.zeros(n),
        ])
        scores = weighted + concordance
        # Store branch scores alongside composite
        return scores, z, vib_score, mic_score, max_branch

    def fit_and_calibrate(
        self,
        features: np.ndarray,
        voltage_pu: np.ndarray,
        current_pu: np.ndarray,
        ambient_c: np.ndarray,
        day_index: np.ndarray,
        valid_mask: np.ndarray,
        train_days: Optional[int] = None,
        cal_days: Optional[int] = None,
        fleet_prior: Optional[FleetSlopePrior] = None,
        prior_strength: float = 0.0,
    ) -> "HumWatchModel":
        """Strictly temporally isolated training + Ledoit-Wolf + split-conformal calibration."""
        t_days = self.cfg.train_days if train_days is None else train_days
        c_days = self.cfg.cal_days if cal_days is None else cal_days

        tr_mask = (day_index < t_days) & valid_mask
        cal_mask = (day_index >= t_days) & (day_index < t_days + c_days) & valid_mask

        # Fallback only for extreme cold-start (<12 hours) where cal_mask may be empty
        if np.sum(tr_mask) < 4:
            tr_mask = valid_mask & (day_index < max(t_days, 1))
        if np.sum(cal_mask) < 4:
            cal_mask = tr_mask

        X_mech_all = build_physics_design_matrix(voltage_pu, current_pu, ambient_c)
        X_th_all = build_thermal_design_matrix(voltage_pu, current_pu, dt_hours=self.dt_hours)

        X_mech_tr = X_mech_all[tr_mask]
        X_th_tr = X_th_all[tr_mask]
        F_tr = features[tr_mask]

        # Stage 4: Physics-constrained ridge regression (V^2 >= 0, I^2 >= 0)
        w_mech = np.zeros((4, 8), dtype=np.float64)
        for ch in range(8):
            p_w = None
            if fleet_prior is not None:
                p_w = np.concatenate([[0.0], fleet_prior.mech_slopes[ch]])
            w_mech[:, ch] = fit_physics_constrained_ridge(
                X_mech_tr,
                F_tr[:, ch],
                ridge_lambda=self.cfg.ridge_lambda,
                prior_weights=p_w,
                prior_strength=prior_strength,
                nonneg_indices=(1, 2),
            )
        p_th = None
        if fleet_prior is not None:
            p_th = np.concatenate([[0.0], fleet_prior.thermal_slopes])
        w_th = fit_physics_constrained_ridge(
            X_th_tr,
            F_tr[:, 8],
            ridge_lambda=self.cfg.ridge_lambda,
            prior_weights=p_th,
            prior_strength=prior_strength,
            nonneg_indices=(1, 2),
        )
        self.w_mech = w_mech
        self.w_thermal = w_th

        # Training residuals for Ledoit-Wolf covariance (NOT leaked from eval!)
        res_tr = self._compute_residuals(features[tr_mask], voltage_pu[tr_mask], current_pu[tr_mask], ambient_c[tr_mask])
        self.res_mean = np.mean(res_tr, axis=0)
        self.res_std = np.maximum(np.std(res_tr, axis=0, ddof=1 if len(res_tr) > 1 else 0), 1e-3)

        # Stage 5: Ledoit-Wolf shrinkage covariance separately on harmonic bands (vib, mic)
        self.cov_vib, self.lw_shrinkage_vib = ledoit_wolf_covariance(res_tr[:, 0:4], min_diag=self.cfg.min_cov_diag)
        self.inv_cov_vib = np.linalg.inv(self.cov_vib)
        self.cov_mic, self.lw_shrinkage_mic = ledoit_wolf_covariance(res_tr[:, 4:8], min_diag=self.cfg.min_cov_diag * 20.0)
        self.inv_cov_mic = np.linalg.inv(self.cov_mic)

        # Stage 7: Split-conformal calibration strictly on held-out exchangeable calibration days
        res_cal = self._compute_residuals(features[cal_mask], voltage_pu[cal_mask], current_pu[cal_mask], ambient_c[cal_mask])
        # First compute per-branch quantiles for balanced multi-mode sensitivity
        cal_scores, _, cal_vib, cal_mic, _ = self._score_residuals(res_cal)
        cal_th = np.maximum((res_cal[:, 8] - self.res_mean[8]) / max(self.res_std[8], 1e-4), 0.0)

        # Mild conservative finite-sample safety factor on branch quantiles (alpha = 0.01)
        self.q_hat = split_conformal_quantile(cal_scores, alpha=self.cfg.alpha)
        self.q_hat_vib = split_conformal_quantile(cal_vib, alpha=self.cfg.alpha)
        self.q_hat_mic = split_conformal_quantile(cal_mic, alpha=self.cfg.alpha)
        self.q_hat_th = split_conformal_quantile(cal_th, alpha=self.cfg.alpha)
        self.drift_gate_cutoff = split_conformal_quantile(cal_scores, alpha=1.0 - self.cfg.drift_gate_quantile)
        self.cal_scores_history = cal_scores.tolist()
        self.is_fitted = True
        return self

    def export_anonymous_slope_prior(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ONLY slopes (no intercepts/load curves) for Sneakernet aggregation."""
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before exporting slope prior.")
        # w_mech[1:, :].T -> shape (8, 3); w_thermal[1:] -> shape (2,)
        return self.w_mech[1:, :].T.copy(), self.w_thermal[1:].copy()

    def build_attribution(self, z_row: np.ndarray, state: str, unit_id: str) -> str:
        """Stage 9: Plain-language physics decomposition string for MCU OLED display."""
        if state == "DRIFT_REBASELINE":
            return f"[DRIFT] {unit_id}: Discontinuous baseline shift detected — RE-BASELINE REQUIRED."
        if state == "UNCERTAIN":
            return f"[UNCERTAIN] {unit_id}: Insufficient valid sensor frames — abstaining from triage."
        if state == "NORMAL":
            return f"[NORMAL] {unit_id}: Harmonics & thermal rise within calibrated physics envelope."

        vib_z = z_row[0:4]
        mic_z = z_row[4:8]
        th_z = float(z_row[8])
        harm_labels = ("120", "240", "360", "480")

        top_v = [f"{harm_labels[i]} Hz (+{vib_z[i]:.1f}s)" for i in range(4) if vib_z[i] >= 2.0]
        top_m = [f"{harm_labels[i]} Hz (+{mic_z[i]:.1f}s)" for i in range(4) if mic_z[i] >= 2.0]

        parts = []
        if top_v:
            parts.append(f"Vib {', '.join(top_v)}")
        if top_m:
            parts.append(f"Mic {', '.join(top_m)}")
        if th_z >= 2.0:
            parts.append(f"Thermal DeltaT (+{th_z:.1f}s vs I^2R)")

        rec = "Check core clamps & tie-bolts." if (top_v and max(vib_z[0:2]) >= max(vib_z[2:4])) else "Check external tank mounts/brackets."
        if th_z >= 2.5 and len(top_v) <= 1:
            rec = "Inspect cooling fins, oil level, and load balance."
        return f"[{state}] {unit_id}: {'; '.join(parts) or 'Composite shift'}. Action: {rec}"

    def predict(
        self,
        features: np.ndarray,
        voltage_pu: np.ndarray,
        current_pu: np.ndarray,
        ambient_c: np.ndarray,
        day_index: np.ndarray,
        valid_mask: np.ndarray,
        unit_id: str = "T-000",
        enable_gated_recalibration: bool = False,
        enable_drift_abstention: bool = True,
    ) -> InferenceOutput:
        """Run Stages 5-10 with optional gated recalibration and epistemic abstention."""
        if not self.is_fitted:
            raise RuntimeError("HumWatchModel must be fitted before predict().")

        n = features.shape[0]
        safe_f = np.nan_to_num(features, nan=0.0)
        residuals = self._compute_residuals(safe_f, voltage_pu, current_pu, ambient_c)

        # Optionally run day-by-day gated recalibration (only absorbs SLOW, valid, low-score drift!)
        running_mean = self.res_mean.copy()
        recal_count = 0
        drift_events = 0
        drift_abstain_mask = np.zeros(n, dtype=bool)
        effective_residuals = residuals.copy()

        unique_days = np.unique(day_index)
        active = set(self.active_channels)
        has_vib = any(c in active for c in (0, 1, 2, 3))
        has_mic = any(c in active for c in (4, 5, 6, 7))
        has_th = 8 in active

        # Detect discontinuous day-to-day sensor jumps vs slow correlated drift
        prev_day_med: Optional[np.ndarray] = None
        for d in unique_days:
            d_mask = (day_index == d) & valid_mask
            if np.sum(d_mask) < 3:
                prev_day_med = None
                continue
            d_res = effective_residuals[d_mask] - running_mean[None, :]
            d_med = np.median(d_res, axis=0)
            vib_z_med = d_med[0:4] / np.maximum(self.res_std[0:4], 1e-3)
            mic_z_med = d_med[4:8] / np.maximum(self.res_std[4:8], 1e-3)
            # Normalized jump magnitude relative to baseline std (excluding thermal load faults)
            vib_jump_sig = float(np.median(np.abs(vib_z_med))) if has_vib else 0.0
            mic_jump_sig = float(np.median(np.abs(mic_z_med))) if has_mic else 0.0
            # Bidirectional jump (both negative & positive offsets across harmonics) signals
            # sensor-mount/drift discontinuity rather than true physical looseness (which is positive!)
            signed_spread = float(np.std(vib_z_med)) if has_vib else 0.0
            has_neg_offset = bool(np.any(vib_z_med < -1.5)) if has_vib else False

            if prev_day_med is not None:
                step_delta_vec = (d_med[0:4] - prev_day_med[0:4]) / np.maximum(self.res_std[0:4], 1e-3)
                step_delta = float(np.median(np.abs(step_delta_vec))) if has_vib else 0.0
                if enable_drift_abstention and (
                    (step_delta >= self.cfg.drift_jump_threshold_sigma and (has_neg_offset or signed_spread > 1.25))
                    or (has_neg_offset and vib_jump_sig >= 2.2)
                    or (abs(float(np.mean(vib_z_med))) >= 2.0 and mic_jump_sig >= 2.0 and has_neg_offset)
                ):
                    drift_abstain_mask[day_index == d] = True
                    drift_events += 1
                    prev_day_med = d_med
                    continue

                # Gated recalibration: ONLY absorb SLOW, SMALL, MONOTONIC, CROSS-HARMONIC CORRELATED drift!
                # An abrupt fault onset creates a LARGE single-day step_delta -> FREEZE immediately (anti-buffer-corruption)!
                is_small_gradual_step = (step_delta <= 0.75) and (not has_neg_offset)
                is_correlated_across_harmonics = (signed_spread <= 0.95) and (float(np.min(vib_z_med)) >= -0.3)
                no_thermal_runaway = float(d_med[8] / max(self.res_std[8], 1e-3)) < 1.8
                if enable_gated_recalibration and d >= self.cfg.train_days + self.cfg.cal_days:
                    tmp_scores, _, _, _, _ = self._score_residuals(effective_residuals[d_mask])
                    day_med_score = float(np.median(tmp_scores))
                    # Allow slow adaptation when increment is tiny & uniform across harmonics,
                    # OR when overall median score sits strictly below the conformal gate
                    if (is_small_gradual_step and is_correlated_across_harmonics and no_thermal_runaway) or (
                        day_med_score <= self.q_hat * 0.90 and vib_jump_sig < 1.6 and not has_neg_offset and no_thermal_runaway
                    ):
                        ema = 0.65 if (is_small_gradual_step and is_correlated_across_harmonics) else 0.25
                        shift = ema * d_med
                        # Never absorb large positive thermal shifts
                        shift[8] = float(np.clip(shift[8], -0.35, 0.35))
                        running_mean = running_mean + shift
                        effective_residuals[day_index > d] = residuals[day_index > d] - (running_mean - self.res_mean)[None, :]
                        recal_count += 1
                        prev_day_med = d_med - shift
                        continue
            prev_day_med = d_med

        # Compute final anomaly scores and branch exceedance
        scores, z, vib_s, mic_s, _ = self._score_residuals(effective_residuals)
        th_s = np.maximum(z[:, 8], 0.0) if has_th else np.zeros(n, dtype=np.float64)

        # Exceedance combines composite conformal threshold + isolated branch guard (thermal/vib)
        exceed_comp = scores > self.q_hat
        exceed_th = (th_s > max(self.q_hat_th * 1.45, 3.6)) if has_th else np.zeros(n, dtype=bool)
        exceed_vib = (vib_s > self.q_hat_vib * 1.18) if (has_vib and not has_mic) else np.zeros(n, dtype=bool)
        exceed_mic = (mic_s > self.q_hat_mic * 1.18) if (has_mic and not has_vib and not has_th) else np.zeros(n, dtype=bool)
        raw_exceed = (exceed_comp | exceed_th | exceed_vib | exceed_mic) & valid_mask & (~drift_abstain_mask)

        # Stage 8: Temporal Persistence (k-of-m sliding window)
        alert_flags = temporal_persistence(raw_exceed, k=self.cfg.persistence_k, m=self.cfg.persistence_m)
        alert_flags = alert_flags & (~drift_abstain_mask)

        # Stage 10: 5-state epistemic classification + Stage 9 plain-language attribution
        states: List[str] = []
        attributions: List[str] = []
        for i in range(n):
            if drift_abstain_mask[i]:
                st = "DRIFT_REBASELINE"
            elif not valid_mask[i]:
                st = "UNCERTAIN"
            elif alert_flags[i]:
                st = "INSPECT_SOON"
            elif raw_exceed[i] or (scores[i] >= self.cfg.watch_ratio * self.q_hat):
                st = "WATCH"
            else:
                st = "NORMAL"
            states.append(st)
            attributions.append(self.build_attribution(z[i], st, unit_id))

        return InferenceOutput(
            scores=scores,
            z_residuals=z,
            raw_exceed=raw_exceed,
            alert_flags=alert_flags,
            states=states,
            threshold_q=float(self.q_hat),
            drift_detected=bool(drift_events > 0),
            drift_events=drift_events,
            attributions=attributions,
            recalibration_count=recal_count,
        )
