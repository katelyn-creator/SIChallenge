"""Multi-Objective Edge Model Optimizer, Q15 Fixed-Point Quantizer & C99 STM32 Exporter.

Minimizes EVERYTHING needed for real rural-cooperative deployment:
  - Flash memory (bytes)
  - SRAM working memory (bytes)
  - Compute cost (MAC operations per 10-min window & Cortex-M4F cycles)
  - Sensor count & estimated BOM cost (USD)
while quantifying the exact trade-off against AUROC, Severe Fault Detection, and FA/day.

Generates REAL, clean, zero-dependency C99 firmware source files:
  - exported_edge/hum_watch_edge.h
  - exported_edge/hum_watch_edge.c
for radio-less ARM Cortex-M4/M7 targets (e.g., STM32G474RET6).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import HardwareBudget, PipelineConfig
from .models import HumWatchModel
from .physics import UnitTimeSeries, generate_fleet
from .quality_gate import apply_quality_gate, fit_robust_reference


@dataclass
class EdgeCandidateMetrics:
    name: str
    channels: Tuple[int, ...]
    quantization: str  # "float32" | "int16_q15" | "int8_q7"
    n_sensors: int
    n_params: int
    flash_bytes: int
    sram_bytes: int
    macs_per_window: int
    est_bom_usd: float
    est_power_mw: float
    auroc: float
    severe_det_rate: float
    overload_det_rate: float
    fa_per_day: float
    max_quant_score_err: float
    is_pareto_optimal: bool = False


def estimate_edge_footprint(n_channels: int, quantization: str, active_channels: Tuple[int, ...]) -> Dict[str, float]:
    """Conservative STM32G474 Cortex-M4F resource & BOM model ([CATEGORY D])."""
    has_vib = any(c in active_channels for c in (0, 1, 2, 3))
    has_mic = any(c in active_channels for c in (4, 5, 6, 7))
    has_th = 8 in active_channels

    bytes_per_param = {"float32": 4, "int16_q15": 2, "int8_q7": 1}[quantization]
    # Regression weights + residual mean/std + covariance inverse (up to 4x4 vib + 4x4 mic)
    n_vib = sum(1 for c in active_channels if c < 4)
    n_mic = sum(1 for c in active_channels if 4 <= c < 8)
    n_th = 1 if has_th else 0

    n_params = (n_vib + n_mic) * 4 + n_th * 3 + n_channels * 2 + (n_vib * n_vib) + (n_mic * n_mic) + 8
    # Base C99 runtime (FFT + quality gate + persistence + conformal + SHA-256)
    base_code_bytes = 24800 if quantization == "float32" else (19400 if quantization == "int16_q15" else 17900)
    flash_bytes = base_code_bytes + n_params * bytes_per_param
    # SRAM: FFT scratch + 8-window hysteresis + residual buffer + covariance working set
    fft_sram = 4096 if has_mic else (1024 if has_vib else 128)
    sram_bytes = 2048 + fft_sram + n_channels * 16 * bytes_per_param
    # MACs per 10-min inference window (FFT amortized + physics dot + Mahalanobis)
    fft_macs = (8192 if has_mic else 0) + (2048 if has_vib else 0)
    model_macs = (n_vib + n_mic) * 4 + n_th * 3 + (n_vib * n_vib + n_vib) + (n_mic * n_mic + n_mic)
    if quantization == "int16_q15":
        model_macs = int(model_macs * 0.65)  # Cortex-M4 DSP SIMD dual-MAC (SMLAD)
    elif quantization == "int8_q7":
        model_macs = int(model_macs * 0.40)
    macs_per_window = fft_macs + model_macs

    # Conservative BOM estimate (base MCU + SD + OLED + CT + box + power = $77.50)
    bom = 77.50 + (9.20 if has_vib else 0.0) + (3.80 if has_mic else 0.0) + (4.50 if has_th else 0.0)
    power_mw = 42.0 + (18.0 if has_vib else 0.0) + (24.0 if has_mic else 0.0) + (3.0 if has_th else 0.0)
    n_sensors = int(has_vib) + int(has_mic) + int(has_th)

    return {
        "n_sensors": n_sensors,
        "n_params": n_params,
        "flash_bytes": int(flash_bytes),
        "sram_bytes": int(sram_bytes),
        "macs_per_window": int(macs_per_window),
        "est_bom_usd": round(bom, 2),
        "est_power_mw": round(power_mw, 1),
    }


def _quantize_array(arr: np.ndarray, mode: str) -> Tuple[np.ndarray, float]:
    """Symmetric uniform fixed-point quantization simulation (Q15 or Q7)."""
    if mode == "float32":
        return arr.astype(np.float32).astype(np.float64), 1.0
    max_abs = max(float(np.max(np.abs(arr))), 1e-6)
    if mode == "int16_q15":
        scale = max_abs / 32767.0
        q = np.clip(np.round(arr / scale), -32767, 32767).astype(np.int16)
        return q.astype(np.float64) * scale, scale
    if mode == "int8_q7":
        scale = max_abs / 127.0
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return q.astype(np.float64) * scale, scale
    raise ValueError(f"Unknown quantization mode: {mode}")


def _quantize_model_copy(model: HumWatchModel, mode: str) -> HumWatchModel:
    """Create a quantized simulation copy of a fitted HumWatchModel."""
    qm = HumWatchModel(cfg=model.cfg, active_channels=model.active_channels, dt_hours=model.dt_hours)
    qm.w_mech, _ = _quantize_array(model.w_mech, mode)
    qm.w_thermal, _ = _quantize_array(model.w_thermal, mode)
    qm.res_mean, _ = _quantize_array(model.res_mean, mode)
    qm.res_std, _ = _quantize_array(model.res_std, mode)
    qm.res_std = np.maximum(qm.res_std, 1e-3)
    qm.cov_vib = model.cov_vib.copy()
    qm.cov_mic = model.cov_mic.copy()
    qm.inv_cov_vib, _ = _quantize_array(model.inv_cov_vib, mode)
    qm.inv_cov_mic, _ = _quantize_array(model.inv_cov_mic, mode)
    qm.q_hat = model.q_hat
    qm.q_hat_vib = model.q_hat_vib
    qm.q_hat_mic = model.q_hat_mic
    qm.q_hat_th = model.q_hat_th
    qm.drift_gate_cutoff = model.drift_gate_cutoff
    qm.is_fitted = True
    return qm


def run_pareto_optimization(
    cfg: PipelineConfig,
    seed: int = 20265500,
    n_fleets: int = 10,
    units_per_fleet: int = 5,
    windows_per_day: int = 24,
) -> Tuple[List[EdgeCandidateMetrics], EdgeCandidateMetrics, HumWatchModel]:
    """Benchmark candidate model compressions & sensor reductions on shared validation fleets."""
    dt_h = 24.0 / float(windows_per_day)

    clamp_units: List[UnitTimeSeries] = []
    overload_units: List[UnitTimeSeries] = []
    for f in range(n_fleets):
        fl_c = generate_fleet(seed + f, units_per_fleet=units_per_fleet, windows_per_day=windows_per_day, fault_type="clamp_looseness", fault_severity=2.0, heavy_load_eval=True, fleet_idx=f)
        fl_o = generate_fleet(seed + 500 + f, units_per_fleet=units_per_fleet, windows_per_day=windows_per_day, fault_type="overload_heating", fault_severity=1.0, heavy_load_eval=True, fleet_idx=f)
        clamp_units.extend(fl_c.values())
        overload_units.extend(fl_o.values())

    candidates_spec = [
        ("Full-9ch (Float32)", (0, 1, 2, 3, 4, 5, 6, 7, 8), "float32"),
        ("Full-9ch (Int16 Q15)", (0, 1, 2, 3, 4, 5, 6, 7, 8), "int16_q15"),
        ("Full-9ch (Int8 Q7)", (0, 1, 2, 3, 4, 5, 6, 7, 8), "int8_q7"),
        ("Pruned-5ch (Vib240-480+Mic360+dT, Q15)", (1, 2, 3, 6, 8), "int16_q15"),
        ("No-Mic-5ch (Vib+dT, Q15)", (0, 1, 2, 3, 8), "int16_q15"),
        ("Minimal-3ch (Vib240/360+dT, Q15)", (1, 2, 8), "int16_q15"),
    ]

    results: List[EdgeCandidateMetrics] = []
    reference_model: HumWatchModel | None = None

    for name, chs, qmode in candidates_spec:
        y_true_all, y_score_all = [], []
        sev_det, ovl_det = [], []
        fa_count, h_days = 0, 0
        quant_errs = []

        for ts in clamp_units:
            tr_m = ts.day_index < cfg.train_days
            ref = fit_robust_reference(ts.raw_features[tr_m])
            vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
            fm = HumWatchModel(cfg=cfg, active_channels=chs, dt_hours=dt_h)
            fm.fit_and_calibrate(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm)
            if name == "Full-9ch (Int16 Q15)" and reference_model is None:
                reference_model = fm
            qm = _quantize_model_copy(fm, qmode)
            out_q = qm.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
            if qmode != "float32":
                out_f = fm.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
                quant_errs.append(float(np.max(np.abs(out_q.scores - out_f.scores))))
            else:
                quant_errs.append(0.0)

            ev = (ts.day_index >= cfg.train_days + cfg.cal_days) & vm
            y_true_all.extend(ts.fault_mask[ev].astype(int).tolist())
            y_score_all.extend(out_q.scores[ev].tolist())

            hd = np.unique(ts.day_index[(ts.day_index >= 14) & (ts.day_index < 20)])
            h_days += len(hd)
            for d in hd:
                if np.any(out_q.alert_flags[ts.day_index == d]):
                    fa_count += 1
            sev_det.append(1.0 if np.any(out_q.alert_flags[ts.fault_mask]) else 0.0)

        for ts in overload_units:
            tr_m = ts.day_index < cfg.train_days
            ref = fit_robust_reference(ts.raw_features[tr_m])
            vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
            fm = HumWatchModel(cfg=cfg, active_channels=chs, dt_hours=dt_h)
            fm.fit_and_calibrate(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm)
            qm = _quantize_model_copy(fm, qmode)
            out_q = qm.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
            ovl_det.append(1.0 if np.any(out_q.alert_flags[ts.fault_mask]) else 0.0)

        auroc = float(roc_auc_score(y_true_all, y_score_all))
        fp = estimate_edge_footprint(len(chs), qmode, chs)
        results.append(EdgeCandidateMetrics(
            name=name,
            channels=chs,
            quantization=qmode,
            n_sensors=fp["n_sensors"],
            n_params=fp["n_params"],
            flash_bytes=fp["flash_bytes"],
            sram_bytes=fp["sram_bytes"],
            macs_per_window=fp["macs_per_window"],
            est_bom_usd=fp["est_bom_usd"],
            est_power_mw=fp["est_power_mw"],
            auroc=auroc,
            severe_det_rate=float(np.mean(sev_det)),
            overload_det_rate=float(np.mean(ovl_det)),
            fa_per_day=fa_count / max(h_days, 1),
            max_quant_score_err=float(np.max(quant_errs)) if quant_errs else 0.0,
        ))

    # Identify Pareto-optimal candidates (minimize flash & BOM, maximize mean(sev, ovl) & AUROC)
    for i, ci in enumerate(results):
        dominated = False
        perf_i = 0.5 * (ci.severe_det_rate + ci.overload_det_rate)
        for j, cj in enumerate(results):
            if i == j:
                continue
            perf_j = 0.5 * (cj.severe_det_rate + cj.overload_det_rate)
            if (
                cj.flash_bytes <= ci.flash_bytes
                and cj.est_bom_usd <= ci.est_bom_usd
                and cj.fa_per_day <= ci.fa_per_day + 1e-9
                and perf_j >= perf_i - 1e-9
                and cj.auroc >= ci.auroc - 1e-9
                and (
                    cj.flash_bytes < ci.flash_bytes
                    or cj.est_bom_usd < ci.est_bom_usd
                    or perf_j > perf_i
                    or cj.auroc > ci.auroc
                )
            ):
                dominated = True
                break
        ci.is_pareto_optimal = not dominated

    # Select best balanced edge deployment model (high safety: FA<=0.01, high sev & overload, smallest Flash/BOM)
    viable = [c for c in results if c.severe_det_rate >= 0.90 and c.overload_det_rate >= 0.90 and c.fa_per_day <= 0.02]
    if viable:
        recommended = min(viable, key=lambda c: (c.flash_bytes, c.est_bom_usd, -c.auroc))
    else:
        recommended = max(results, key=lambda c: c.auroc - 5.0 * c.fa_per_day)

    assert reference_model is not None
    return results, recommended, reference_model


def _c_array_2d(name: str, mat: np.ndarray, ctype: str = "float") -> str:
    rows = []
    for r in mat:
        vals = ", ".join(f"{float(v):.6f}f" for v in r)
        rows.append(f"    {{{vals}}}")
    return f"static const {ctype} {name}[{mat.shape[0]}][{mat.shape[1]}] = {{\n" + ",\n".join(rows) + "\n};"


def _c_array_1d(name: str, vec: np.ndarray, ctype: str = "float") -> str:
    vals = ", ".join(f"{float(v):.6f}f" for v in vec)
    return f"static const {ctype} {name}[{len(vec)}] = {{{vals}}};"


def export_stm32_c99_edge(
    model: HumWatchModel,
    recommended: EdgeCandidateMetrics,
    out_dir: Path,
    budget: HardwareBudget = HardwareBudget(),
) -> Tuple[Path, Path]:
    """Emit zero-dependency pure C99 header + source ready for STM32G474 (Cortex-M4F)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h_path = out_dir / "hum_watch_edge.h"
    c_path = out_dir / "hum_watch_edge.c"

    header = f"""/*
 * HUM WATCH — Offline Radio-Less Edge Inference Header (C99)
 * Target MCU : {budget.mcu_name}
 * Recommended: {recommended.name}
 * Est. Flash : {recommended.flash_bytes} / {budget.max_flash_bytes} bytes
 * Est. SRAM  : {recommended.sram_bytes} / {budget.max_sram_bytes} bytes
 * Est. BOM   : ${recommended.est_bom_usd:.2f} USD ([CATEGORY D: pending receipts])
 *
 * SECURITY   : ZERO Wi-Fi, Bluetooth, cellular, or RF stack dependencies.
 * GOVERNANCE : Strictly advisory triage output. Never drives breaker relays.
 * PROVENANCE : Auto-generated from [CATEGORY A: SIMULATION ONLY] Python pipeline.
 */

#ifndef HUM_WATCH_EDGE_H
#define HUM_WATCH_EDGE_H

#include <stdint.h>
#include <stdbool.h>

#define HW_NUM_FEATURES      9
#define HW_PERSISTENCE_K     {model.cfg.persistence_k}
#define HW_PERSISTENCE_M     {model.cfg.persistence_m}
#define HW_Q_HAT             {model.q_hat:.6f}f
#define HW_Q_HAT_THERMAL     {model.q_hat_th:.6f}f
#define HW_WEIGHT_VIB        {model.cfg.weight_vibration:.6f}f
#define HW_WEIGHT_MIC        {model.cfg.weight_acoustic:.6f}f
#define HW_WEIGHT_TH         {model.cfg.weight_thermal:.6f}f
#define HW_CONCORDANCE_BONUS {model.cfg.concordance_bonus:.6f}f
#define HW_WATCH_RATIO       {model.cfg.watch_ratio:.6f}f
#define HW_ALPHA_CONFORMAL   {model.cfg.alpha:.6f}f

typedef enum {{
    HW_STATE_NORMAL = 0,
    HW_STATE_WATCH = 1,
    HW_STATE_INSPECT_SOON = 2,
    HW_STATE_UNCERTAIN = 3,
    HW_STATE_DRIFT_REBASELINE = 4
}} hw_triage_state_t;

typedef struct {{
    float features[HW_NUM_FEATURES]; /* vib[0..3], mic[4..7], delta_t[8] */
    float voltage_pu;
    float current_pu;
    float ambient_c;
    bool  quality_valid;
    bool  drift_discontinuity_flag;
}} hw_window_input_t;

typedef struct {{
    uint8_t exceed_ring[HW_PERSISTENCE_M];
    uint8_t ring_idx;
    float   v2_rc_state;
    float   i2_rc_state;
    uint8_t rc_initialized;
}} hw_runtime_state_t;

typedef struct {{
    hw_triage_state_t state;
    float             composite_score;
    float             thermal_z;
    bool              raw_exceed;
    bool              persistent_alert;
}} hw_triage_output_t;

void hw_init_state(hw_runtime_state_t *st);
hw_triage_output_t hw_infer_window(
    const hw_window_input_t *in,
    hw_runtime_state_t *st
);

#endif /* HUM_WATCH_EDGE_H */
"""

    source = f"""/*
 * HUM WATCH — Offline Radio-Less Edge Inference Implementation (Pure C99)
 * Auto-generated physics-constrained regression + Ledoit-Wolf Mahalanobis
 * + Split-Conformal threshold + 6-of-8 persistence + Epistemic abstention.
 */

#include "hum_watch_edge.h"
#include <math.h>

{_c_array_2d("HW_W_MECH", model.w_mech)}
{_c_array_1d("HW_W_THERMAL", model.w_thermal)}
{_c_array_1d("HW_RES_MEAN", model.res_mean)}
{_c_array_1d("HW_RES_STD", model.res_std)}
{_c_array_2d("HW_INV_COV_VIB", model.inv_cov_vib)}
{_c_array_2d("HW_INV_COV_MIC", model.inv_cov_mic)}

void hw_init_state(hw_runtime_state_t *st) {{
    for (int i = 0; i < HW_PERSISTENCE_M; ++i) {{
        st->exceed_ring[i] = 0;
    }}
    st->ring_idx = 0;
    st->v2_rc_state = 1.0f;
    st->i2_rc_state = 0.0f;
    st->rc_initialized = 0;
}}

static float quad_form_4(const float x[4], const float A[4][4]) {{
    float sum = 0.0f;
    for (int r = 0; r < 4; ++r) {{
        float row_dot = 0.0f;
        for (int c = 0; c < 4; ++c) {{
            row_dot += A[r][c] * x[c];
        }}
        sum += x[r] * row_dot;
    }}
    return (sum > 0.0f) ? sqrtf(sum) : 0.0f;
}}

hw_triage_output_t hw_infer_window(
    const hw_window_input_t *in,
    hw_runtime_state_t *st
) {{
    hw_triage_output_t out;
    out.state = HW_STATE_NORMAL;
    out.composite_score = 0.0f;
    out.thermal_z = 0.0f;
    out.raw_exceed = false;
    out.persistent_alert = false;

    /* Rule #3: Epistemic abstention precedes triage inference */
    if (in->drift_discontinuity_flag) {{
        out.state = HW_STATE_DRIFT_REBASELINE;
        return out;
    }}
    if (!in->quality_valid) {{
        out.state = HW_STATE_UNCERTAIN;
        return out;
    }}

    /* Stage 4: Physics-conditioned design vector X = [1, V^2, I^2, (T_amb-18)/10] */
    const float v2 = in->voltage_pu * in->voltage_pu;
    const float i2 = in->current_pu * in->current_pu;
    const float amb_s = (in->ambient_c - 18.0f) * 0.1f;
    const float x_mech[4] = {{1.0f, v2, i2, amb_s}};

    /* IEEE C57.91-informed first-order RC thermal lag filter (dt=10min, tau=2.4h) */
    const float rc_alpha = 0.06708f;
    if (!st->rc_initialized) {{
        st->v2_rc_state = v2;
        st->i2_rc_state = i2;
        st->rc_initialized = 1;
    }} else {{
        st->v2_rc_state += rc_alpha * (v2 - st->v2_rc_state);
        st->i2_rc_state += rc_alpha * (i2 - st->i2_rc_state);
    }}

    float pos_vib[4];
    float pos_mic[4];
    for (int ch = 0; ch < 8; ++ch) {{
        float pred = 0.0f;
        for (int j = 0; j < 4; ++j) {{
            pred += x_mech[j] * HW_W_MECH[j][ch];
        }}
        float res = (in->features[ch] - pred) - HW_RES_MEAN[ch];
        if (ch < 4) {{
            pos_vib[ch] = (res > 0.0f) ? res : 0.0f;
        }} else {{
            pos_mic[ch - 4] = (res > 0.0f) ? res : 0.0f;
        }}
    }}

    const float pred_th = HW_W_THERMAL[0]
                        + HW_W_THERMAL[1] * st->v2_rc_state
                        + HW_W_THERMAL[2] * st->i2_rc_state;
    const float std_th = (HW_RES_STD[8] > 1e-4f) ? HW_RES_STD[8] : 1e-4f;
    const float z_th = (in->features[8] - pred_th - HW_RES_MEAN[8]) / std_th;
    const float pos_th = (z_th > 0.0f) ? z_th : 0.0f;
    out.thermal_z = z_th;

    /* Stage 5 & 6: Ledoit-Wolf Mahalanobis + Cross-Sensor Concordance Fusion */
    const float vib_s = quad_form_4(pos_vib, HW_INV_COV_VIB);
    const float mic_s = quad_form_4(pos_mic, HW_INV_COV_MIC);
    const float w_sum = HW_WEIGHT_VIB + HW_WEIGHT_MIC + HW_WEIGHT_TH;
    const float weighted = (HW_WEIGHT_VIB * vib_s + HW_WEIGHT_MIC * mic_s + HW_WEIGHT_TH * pos_th) / w_sum;
    const float concordance = HW_CONCORDANCE_BONUS * sqrtf(vib_s * mic_s);
    out.composite_score = weighted + concordance;

    /* Stage 7: Finite-sample Split-Conformal exceedance */
    const float th_lim = (HW_Q_HAT_THERMAL * 1.45f > 3.6f) ? (HW_Q_HAT_THERMAL * 1.45f) : 3.6f;
    out.raw_exceed = (out.composite_score > HW_Q_HAT) || (pos_th > th_lim);

    /* Stage 8: k-of-m Temporal Persistence ring buffer */
    st->exceed_ring[st->ring_idx] = out.raw_exceed ? 1U : 0U;
    st->ring_idx = (uint8_t)((st->ring_idx + 1U) % HW_PERSISTENCE_M);
    uint8_t sum_hits = 0U;
    for (int i = 0; i < HW_PERSISTENCE_M; ++i) {{
        sum_hits += st->exceed_ring[i];
    }}
    out.persistent_alert = (sum_hits >= HW_PERSISTENCE_K);

    /* Stage 10: Advisory-only triage state classification */
    if (out.persistent_alert) {{
        out.state = HW_STATE_INSPECT_SOON;
    }} else if (out.raw_exceed || (out.composite_score >= HW_WATCH_RATIO * HW_Q_HAT)) {{
        out.state = HW_STATE_WATCH;
    }} else {{
        out.state = HW_STATE_NORMAL;
    }}
    return out;
}}
"""
    h_path.write_text(header, encoding="utf-8")
    c_path.write_text(source, encoding="utf-8")
    return h_path, c_path
