"""Stage 2 Plausibility & Signal Quality Gate.

Designed for symmetric application across Hum Watch and all comparison baselines
to guarantee zero benchmarking asymmetry (Epistemic Charter Rule #4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import PipelineConfig


@dataclass
class QualityGateResult:
    """Output mask and rejection diagnostics for a single transformer stream."""

    valid_mask: np.ndarray  # shape (T,) bool
    n_dropout: int
    n_clipped: int
    n_transient: int
    n_invalid_physics: int

    @property
    def valid_fraction(self) -> float:
        return float(np.mean(self.valid_mask)) if len(self.valid_mask) > 0 else 0.0


def fit_robust_reference(features_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute leak-free training-set median and MAD for causal quality gating."""
    finite_mask = np.all(np.isfinite(features_train), axis=1)
    clean = features_train[finite_mask]
    if len(clean) == 0:
        return np.zeros(features_train.shape[1]), np.ones(features_train.shape[1])
    med = np.median(clean, axis=0)
    mad = np.maximum(np.median(np.abs(clean - med), axis=0), 1e-3)
    return med, mad


def apply_quality_gate(
    features: np.ndarray,
    voltage_pu: np.ndarray,
    current_pu: np.ndarray,
    cfg: PipelineConfig = PipelineConfig(),
    reference_mad: Tuple[np.ndarray, np.ndarray] | None = None,
) -> QualityGateResult:
    """Reject dropouts, electrical clipping, out-of-range physics, and transient spikes.

    When reference_mad=(median, mad) is passed from training days only, external
    rain/vehicle acoustic spikes are filtered causally without future leakage.
    """
    n = features.shape[0]
    dropout = ~np.all(np.isfinite(features), axis=1) | ~np.isfinite(voltage_pu) | ~np.isfinite(current_pu)

    safe_f = np.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
    clipped = np.any(safe_f[:, 0:4] >= cfg.clip_vib_g, axis=1) | np.any(safe_f[:, 4:8] >= cfg.clip_audio_db, axis=1)
    invalid_phys = (
        (voltage_pu < 0.70)
        | (voltage_pu > 1.30)
        | (current_pu < 0.0)
        | (current_pu > 2.5)
        | (safe_f[:, 8] < -15.0)
        | (safe_f[:, 8] > 140.0)
    )

    transient = np.zeros(n, dtype=bool)
    if reference_mad is not None:
        med, mad = reference_mad
        mad_safe = np.maximum(mad, np.array([0.05] * 4 + [0.25] * 4 + [0.25]))
        mic_z = np.median((safe_f[:, 4:8] - med[4:8]) / (1.4826 * mad_safe[4:8]), axis=1)
        vib_z = np.median((safe_f[:, 0:4] - med[0:4]) / (1.4826 * mad_safe[0:4]), axis=1)
        transient = (mic_z > 5.5) & ((mic_z - vib_z) > cfg.max_transient_spike_ratio)
    else:
        mic_vals = safe_f[:, 4:8][~(dropout | clipped | invalid_phys)]
        vib_vals = safe_f[:, 0:4][~(dropout | clipped | invalid_phys)]
        if len(mic_vals) >= 10:
            mic_med = np.median(mic_vals, axis=0)
            mic_mad = np.maximum(np.median(np.abs(mic_vals - mic_med), axis=0), 0.25)
            vib_med = np.median(vib_vals, axis=0)
            vib_mad = np.maximum(np.median(np.abs(vib_vals - vib_med), axis=0), 0.05)
            mic_z = np.median((safe_f[:, 4:8] - mic_med) / (1.4826 * mic_mad), axis=1)
            vib_z = np.median((safe_f[:, 0:4] - vib_med) / (1.4826 * vib_mad), axis=1)
            transient = (mic_z > 6.0) & ((mic_z - vib_z) > cfg.max_transient_spike_ratio)

    valid = ~(dropout | clipped | invalid_phys | transient)
    return QualityGateResult(
        valid_mask=valid,
        n_dropout=int(np.sum(dropout)),
        n_clipped=int(np.sum(clipped)),
        n_transient=int(np.sum(transient)),
        n_invalid_physics=int(np.sum(invalid_phys)),
    )
