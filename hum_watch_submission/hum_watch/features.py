"""Stage 3 Spectral FFT Feature Extraction & Physics Design Matrix Builder."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .config import PhysicsConstants


def extract_harmonic_spectrum(
    waveform: np.ndarray,
    fs: int = 1000,
    phys: PhysicsConstants = PhysicsConstants(),
    bandwidth_hz: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hann-windowed FFT peak extraction at 120, 240, 360, and 480 Hz."""
    n = len(waveform)
    window = np.hanning(n)
    coherent_gain = max(float(np.sum(window)) / 2.0, 1e-9)
    spec = np.abs(np.fft.rfft(waveform * window)) / coherent_gain
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))

    peaks = np.zeros(len(phys.harmonics_hz), dtype=np.float64)
    for idx, h_freq in enumerate(phys.harmonics_hz):
        band = np.abs(freqs - h_freq) <= bandwidth_hz
        if np.any(band):
            peaks[idx] = float(np.max(spec[band]))
    return freqs, spec, peaks


def build_physics_design_matrix(
    voltage_pu: np.ndarray,
    current_pu: np.ndarray,
    ambient_c: np.ndarray,
) -> np.ndarray:
    """Build physics-conditioned basis X = [1, V^2, I^2, T_amb_centered].

    Grounded in:
      - Core magnetostriction force proportional to B^2 ~ V^2
      - Winding electrodynamic Lorentz force & Joule heating proportional to I^2
      - Mild thermal oil-viscosity/ambient coupling
    """
    v2 = voltage_pu ** 2
    i2 = current_pu ** 2
    amb_c = (ambient_c - 18.0) / 10.0  # scaled for numerical conditioning
    return np.column_stack([np.ones_like(v2), v2, i2, amb_c])


def build_thermal_design_matrix(
    voltage_pu: np.ndarray,
    current_pu: np.ndarray,
    dt_hours: float = 1.0,
    tau_lag_hours: float = 2.4,
    oil_exp_inv: float = 1.0526,
) -> np.ndarray:
    """Build IEEE C57.91-informed thermal basis with exponential RC load memory + oil exponent.

    Applies a causal first-order discrete exponential filter to V^2 and I^2 and raises
    the filtered copper loss term to the IEEE C57.91 natural-convection exponent proxy
    so heavy-load evaluation surges do NOT trigger false thermal overload alarms!
    """
    alpha = 1.0 - float(np.exp(-dt_hours / max(tau_lag_hours, 0.25)))
    v2_raw = voltage_pu ** 2
    i2_raw = current_pu ** 2
    v2_filt = np.empty_like(v2_raw)
    i2_filt = np.empty_like(i2_raw)
    v2_filt[0] = v2_raw[0]
    i2_filt[0] = i2_raw[0]
    for k in range(1, len(v2_raw)):
        v2_filt[k] = v2_filt[k - 1] + alpha * (v2_raw[k] - v2_filt[k - 1])
        i2_filt[k] = i2_filt[k - 1] + alpha * (i2_raw[k] - i2_filt[k - 1])
    # Include IEEE C57.91 nonlinear copper heating term (I^2)^n_inv accounting for R(T) rise
    i2_nl = np.maximum(i2_filt, 0.0) ** oil_exp_inv
    return np.column_stack([np.ones_like(i2_filt), v2_filt, i2_nl])
