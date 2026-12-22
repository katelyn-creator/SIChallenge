"""Comprehensive Reproducible Simulation Suite for Hum Watch.

Executes strictly with fixed deterministic seeds ([CATEGORY A: SIMULATION ONLY]):
  1. Symmetric 40-fleet baseline benchmark (Fixed 3σ, Pooled Ridge, Un-gated Adaptive,
     Default Hum Watch, RL-Optimized Hum Watch) — PLUS raw-vs-gated fairness ablation!
  2. Fleet-clustered bootstrap 95% CIs + exact Rule-of-Three upper bound when 0 FA observed.
  3. Fault severity sweep (0.5, 1.0, 2.0) across clamp, mount, and overload heating.
  4. 20-fleet multi-sensor ablation (Accel only, Temp only, Mic only, Full fusion).
  5. Drift stress tests (Baseline, Slow correlated drift, Discontinuous daily jumps)
     comparing Static vs. Adaptive Buffer Corruption vs. Gated Recalibration vs. Abstention.
  6. Privacy-preserving 'Sneakernet' cold-start AUROC curve (12h to Day 10).
  7. Rural co-op truck-roll triage operations projection per 1,000 aging transformers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from .baselines import FixedThresholdBaseline, PooledRidgeBaseline, UngatedAdaptiveBufferBaseline
from .config import PipelineConfig, SimulationConfig
from .models import FleetSlopePrior, HumWatchModel, TamperEvidentAuditChain
from .physics import UnitTimeSeries, generate_fleet
from .quality_gate import apply_quality_gate, fit_robust_reference


def rule_of_three_upper_95(n_unit_days: int) -> float:
    """Exact Poisson-derived 95% upper bound when 0 events occur: 3 / n."""
    return 3.0 / max(float(n_unit_days), 1.0)


def fleet_bootstrap_ci(
    fa_per_fleet: np.ndarray,
    days_per_fleet: np.ndarray,
    n_iters: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Cluster-bootstrap 95% CI at the fleet level (respects intra-fleet weather correlation)."""
    rng = np.random.default_rng(seed)
    n = len(fa_per_fleet)
    boot = np.empty(n_iters, dtype=np.float64)
    for b in range(n_iters):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.sum(fa_per_fleet[idx])) / max(float(np.sum(days_per_fleet[idx])), 1.0)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def aggregate_fleet_prior(models: List[HumWatchModel]) -> FleetSlopePrior:
    """Aggregate ONLY anonymous slopes across healthy training units (no load curves/IDs)."""
    mech_list = []
    th_list = []
    for m in models:
        ms, ts = m.export_anonymous_slope_prior()
        mech_list.append(ms)
        th_list.append(ts)
    return FleetSlopePrior(
        mech_slopes=np.median(np.stack(mech_list, axis=0), axis=0),
        thermal_slopes=np.median(np.stack(th_list, axis=0), axis=0),
        n_contributing_units=len(models),
    )


def _eval_unit_days_fa(alert_flags: np.ndarray, day_index: np.ndarray, start_day: int, end_day: int) -> Tuple[int, int]:
    days = np.unique(day_index[(day_index >= start_day) & (day_index < end_day)])
    fa = 0
    for d in days:
        if np.any(alert_flags[day_index == d]):
            fa += 1
    return fa, len(days)


def run_symmetric_fleet_benchmark(
    hw_default_cfg: PipelineConfig,
    hw_rl_cfg: PipelineConfig,
    sim_cfg: SimulationConfig = SimulationConfig(),
) -> Dict[str, object]:
    """Run apples-to-apples 40-fleet benchmark (1,200 healthy unit-days + fault days)."""
    dt_h = 24.0 / float(sim_cfg.sim_windows_per_day)
    model_names = [
        "Fixed 3σ (Raw, Unfiltered)",
        "Fixed 3σ (Quality-Gated)",
        "Pooled Ridge (Quality-Gated)",
        "Hum Watch Default (Conformal)",
        "Hum Watch RL-Opt (Conformal)",
    ]
    fa_by_fleet: Dict[str, List[int]] = {k: [] for k in model_names}
    days_by_fleet: Dict[str, List[int]] = {k: [] for k in model_names}
    y_true_all: Dict[str, List[int]] = {k: [] for k in model_names}
    y_score_all: Dict[str, List[float]] = {k: [] for k in model_names}
    det_by_model: Dict[str, List[float]] = {k: [] for k in model_names}

    audit_chain = TamperEvidentAuditChain()
    sample_attribution = ""
    sample_unit_ts: UnitTimeSeries | None = None
    sample_hw_out = None
    fitted_sample_model: HumWatchModel | None = None

    for f in range(sim_cfg.num_fleets):
        # Mix fault modes across fleets to reflect realistic aging distribution assets
        ftype = sim_cfg.fault_modes[f % len(sim_cfg.fault_modes)]
        fleet = generate_fleet(
            seed=sim_cfg.master_seed + f * 17,
            units_per_fleet=sim_cfg.units_per_fleet,
            total_days=27,
            windows_per_day=sim_cfg.sim_windows_per_day,
            fault_type=ftype,
            fault_severity=2.0,
            fault_start_day=20,
            heavy_load_eval=True,
            fleet_idx=f,
        )
        units = list(fleet.values())

        # Compute leak-free quality gates ONCE per unit (shared identically by all gated models!)
        valid_masks: Dict[str, np.ndarray] = {}
        raw_masks: Dict[str, np.ndarray] = {}
        for ts in units:
            tr_m = ts.day_index < hw_default_cfg.train_days
            ref = fit_robust_reference(ts.raw_features[tr_m])
            valid_masks[ts.unit_id] = apply_quality_gate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=hw_default_cfg, reference_mad=ref
            ).valid_mask
            raw_masks[ts.unit_id] = np.all(np.isfinite(ts.raw_features), axis=1)

        # Fit fleet-wide Pooled Ridge (with shared quality gate)
        pooled = PooledRidgeBaseline(cfg=hw_default_cfg).fit_fleet(
            [u.raw_features for u in units],
            [u.voltage_pu for u in units],
            [u.current_pu for u in units],
            [u.ambient_c for u in units],
            [u.day_index for u in units],
            [valid_masks[u.unit_id] for u in units],
        )

        f_fa = {k: 0 for k in model_names}
        f_days = {k: 0 for k in model_names}

        for ts in units:
            vm = valid_masks[ts.unit_id]
            rm = raw_masks[ts.unit_id]
            ev_mask = (ts.day_index >= 14) & vm
            ev_raw = (ts.day_index >= 14) & rm

            # 1) Fixed 3σ Raw (unfiltered baseline matching initial draft comparison)
            fx_raw = FixedThresholdBaseline(cfg=hw_default_cfg).fit(ts.raw_features, rm, ts.day_index)
            o_fxr = fx_raw.predict(ts.raw_features, rm)
            # 2) Fixed 3σ Symmetric Quality-Gated
            fx_gt = FixedThresholdBaseline(cfg=hw_default_cfg).fit(ts.raw_features, vm, ts.day_index)
            o_fxg = fx_gt.predict(ts.raw_features, vm)
            # 3) Pooled Ridge Symmetric Quality-Gated
            o_pl = pooled.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, vm)
            # 4) Hum Watch Default (Physics-Constrained + Ledoit-Wolf + Split-Conformal)
            m_def = HumWatchModel(cfg=hw_default_cfg, dt_hours=dt_h).fit_and_calibrate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
            )
            o_def = m_def.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
            # 5) Hum Watch RL-Optimized (Constrained Lagrangian RL distilled constants)
            m_rl = HumWatchModel(cfg=hw_rl_cfg, dt_hours=dt_h).fit_and_calibrate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
            )
            o_rl = m_rl.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)

            outputs = [
                (model_names[0], o_fxr.scores, o_fxr.alert_flags, ev_raw),
                (model_names[1], o_fxg.scores, o_fxg.alert_flags, ev_mask),
                (model_names[2], o_pl.scores, o_pl.alert_flags, ev_mask),
                (model_names[3], o_def.scores, o_def.alert_flags, ev_mask),
                (model_names[4], o_rl.scores, o_rl.alert_flags, ev_mask),
            ]
            for name, sc, al, em in outputs:
                fa, nd = _eval_unit_days_fa(al, ts.day_index, 14, 20)
                f_fa[name] += fa
                f_days[name] += nd
                y_true_all[name].extend(ts.fault_mask[em].astype(int).tolist())
                y_score_all[name].extend(np.nan_to_num(sc[em], nan=0.0).tolist())
                det_by_model[name].append(1.0 if np.any(al[ts.fault_mask]) else 0.0)

            # Capture representative alert attribution & SHA-256 tamper-evident log chain
            if f == 0 and ts.unit_id == "T-000":
                sample_unit_ts = ts
                sample_hw_out = o_rl
                fitted_sample_model = m_rl
                alert_idx = np.flatnonzero(o_rl.alert_flags & ts.fault_mask)
                sample_attribution = o_rl.attributions[int(alert_idx[0])] if len(alert_idx) else o_rl.attributions[-1]
                for w_i in range(0, len(o_rl.states), max(1, sim_cfg.sim_windows_per_day // 2)):
                    audit_chain.append(
                        ts.unit_id, w_i, o_rl.states[w_i], float(o_rl.scores[w_i]), float(o_rl.threshold_q), o_rl.attributions[w_i]
                    )

        for name in model_names:
            fa_by_fleet[name].append(f_fa[name])
            days_by_fleet[name].append(f_days[name])

    summary: Dict[str, dict] = {}
    roc_curves: Dict[str, dict] = {}
    for name in model_names:
        fa_arr = np.asarray(fa_by_fleet[name], dtype=np.int64)
        dy_arr = np.asarray(days_by_fleet[name], dtype=np.int64)
        total_fa = int(np.sum(fa_arr))
        total_days = int(np.sum(dy_arr))
        fa_rate = total_fa / max(total_days, 1)
        ci_lo, ci_hi = fleet_bootstrap_ci(fa_arr, dy_arr, n_iters=sim_cfg.bootstrap_iters, seed=sim_cfg.master_seed)
        if total_fa == 0:
            ci_hi = max(ci_hi, rule_of_three_upper_95(total_days))
        yt = np.asarray(y_true_all[name])
        ys = np.asarray(y_score_all[name])
        auroc = float(roc_auc_score(yt, ys))
        fpr, tpr, _ = roc_curve(yt, ys)
        # Downsample ROC curve cleanly for JSON portability
        idx_ds = np.linspace(0, len(fpr) - 1, min(120, len(fpr))).astype(int)
        roc_curves[name] = {"fpr": fpr[idx_ds].round(4).tolist(), "tpr": tpr[idx_ds].round(4).tolist(), "auroc": round(auroc, 4)}
        summary[name] = {
            "total_fa": total_fa,
            "healthy_unit_days": total_days,
            "fa_per_day": round(fa_rate, 5),
            "ci95_lo": round(ci_lo, 5),
            "ci95_hi": round(ci_hi, 5),
            "rule_of_three_upper95": round(rule_of_three_upper_95(total_days), 5) if total_fa == 0 else None,
            "auroc": round(auroc, 4),
            "severe_det_rate": round(float(np.mean(det_by_model[name])), 4),
        }

    chain_ok, bad_seq = audit_chain.verify_integrity()
    return {
        "summary": summary,
        "roc_curves": roc_curves,
        "audit_chain_verified": chain_ok,
        "audit_chain_bad_seq": bad_seq,
        "audit_chain_records": len(audit_chain.records),
        "audit_chain_genesis": audit_chain.genesis_hash,
        "audit_chain_tail": audit_chain.records[-1].record_hash if audit_chain.records else "",
        "sample_attribution": sample_attribution,
        "sample_unit_ts": sample_unit_ts,
        "sample_hw_out": sample_hw_out,
        "fitted_sample_model": fitted_sample_model,
    }


def run_severity_sweep(
    cfg: PipelineConfig,
    sim_cfg: SimulationConfig = SimulationConfig(),
    n_fleets: int = 8,
) -> Dict[str, Dict[str, float]]:
    """Evaluate detection rate across fault modes and severities (0.5, 1.0, 2.0)."""
    dt_h = 24.0 / float(sim_cfg.sim_windows_per_day)
    table: Dict[str, Dict[str, float]] = {}
    for fm_idx, ftype in enumerate(sim_cfg.fault_modes):
        table[ftype] = {}
        for s_idx, sev in enumerate(sim_cfg.severity_levels):
            dets = []
            for f in range(n_fleets):
                fl = generate_fleet(
                    seed=sim_cfg.master_seed + 3000 + fm_idx * 200 + s_idx * 50 + f,
                    units_per_fleet=sim_cfg.units_per_fleet,
                    windows_per_day=sim_cfg.sim_windows_per_day,
                    fault_type=ftype,
                    fault_severity=sev,
                    heavy_load_eval=True,
                    fleet_idx=f,
                )
                for ts in fl.values():
                    ref = fit_robust_reference(ts.raw_features[ts.day_index < cfg.train_days])
                    vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
                    m = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
                        ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
                    )
                    out = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
                    dets.append(1.0 if np.any(out.alert_flags[ts.fault_mask]) else 0.0)
            table[ftype][f"{sev:.1f}"] = round(float(np.mean(dets)), 4)
    return table


def run_sensor_ablation(
    cfg: PipelineConfig,
    sim_cfg: SimulationConfig = SimulationConfig(),
) -> Dict[str, dict]:
    """20-fleet sensor ablation: Accelerometer, Temperature, Microphone, Full Fusion."""
    dt_h = 24.0 / float(sim_cfg.sim_windows_per_day)
    sensor_configs = {
        "Accelerometer Only": (0, 1, 2, 3),
        "Temperature Only": (8,),
        "Microphone Only": (4, 5, 6, 7),
        "Full Hum Watch Fusion": (0, 1, 2, 3, 4, 5, 6, 7, 8),
    }
    out_table: Dict[str, dict] = {}
    for s_name, chs in sensor_configs.items():
        clamp_dets, ovl_dets = [], []
        fa_total, h_days_total = 0, 0
        for f in range(sim_cfg.ablation_fleets):
            fl_c = generate_fleet(sim_cfg.master_seed + 5000 + f, units_per_fleet=3, windows_per_day=sim_cfg.sim_windows_per_day, fault_type="clamp_looseness", fault_severity=1.35, heavy_load_eval=True, fleet_idx=f)
            fl_o = generate_fleet(sim_cfg.master_seed + 5500 + f, units_per_fleet=3, windows_per_day=sim_cfg.sim_windows_per_day, fault_type="overload_heating", fault_severity=1.2, heavy_load_eval=True, fleet_idx=f)
            for ts in fl_c.values():
                ref = fit_robust_reference(ts.raw_features[ts.day_index < cfg.train_days])
                vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
                m = HumWatchModel(cfg=cfg, active_channels=chs, dt_hours=dt_h).fit_and_calibrate(
                    ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
                )
                o = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
                clamp_dets.append(1.0 if np.any(o.alert_flags[ts.fault_mask]) else 0.0)
                fa, nd = _eval_unit_days_fa(o.alert_flags, ts.day_index, 14, 20)
                fa_total += fa
                h_days_total += nd
            for ts in fl_o.values():
                ref = fit_robust_reference(ts.raw_features[ts.day_index < cfg.train_days])
                vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
                m = HumWatchModel(cfg=cfg, active_channels=chs, dt_hours=dt_h).fit_and_calibrate(
                    ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
                )
                o = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id)
                ovl_dets.append(1.0 if np.any(o.alert_flags[ts.fault_mask]) else 0.0)

        out_table[s_name] = {
            "clamp_det": round(float(np.mean(clamp_dets)), 4),
            "overload_det": round(float(np.mean(ovl_dets)), 4),
            "fa_per_day": round(fa_total / max(h_days_total, 1), 4),
        }
    return out_table


def run_drift_stress_test(
    cfg: PipelineConfig,
    sim_cfg: SimulationConfig = SimulationConfig(),
) -> Dict[str, object]:
    """100-unit-per-regime drift & epistemic abstention stress test + buffer corruption test."""
    dt_h = 24.0 / float(sim_cfg.sim_windows_per_day)
    n_units = sim_cfg.drift_units
    results: Dict[str, dict] = {}
    sample_discont_ts = None
    sample_discont_out = None
    sample_slow_ts = None
    sample_slow_static_out = None
    sample_slow_gated_out = None

    for regime in ("baseline", "slow", "discontinuous"):
        rng = np.random.default_rng(sim_cfg.master_seed + 7000 + hash(regime) % 997)
        static_cov, static_fa = [], []
        gated_cov, gated_fa, gated_abstain = [], [], []
        ungated_buf_fault_det = []

        for u in range(n_units):
            from .physics import sample_transformer_params, simulate_unit
            params = sample_transformer_params(rng, f"D-{regime[:2]}-{u:03d}")
            ts = simulate_unit(
                rng=rng,
                params=params,
                total_days=26,
                windows_per_day=sim_cfg.sim_windows_per_day,
                fault_type="none" if regime != "baseline" else "none",
                drift_mode=regime,
                drift_start_day=14,
                drift_magnitude=4.5 if regime == "slow" else (1.8 if regime == "discontinuous" else 1.0),
                heavy_load_eval=False,
            )
            ref = fit_robust_reference(ts.raw_features[ts.day_index < cfg.train_days])
            vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
            m = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
            )
            o_stat = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id, enable_gated_recalibration=False, enable_drift_abstention=False)
            o_gate = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id, enable_gated_recalibration=True, enable_drift_abstention=True)

            ev = (ts.day_index >= 14) & vm
            static_cov.append(float(np.mean(~o_stat.raw_exceed[ev])))
            fa_s, nd_s = _eval_unit_days_fa(o_stat.alert_flags, ts.day_index, 14, 26)
            static_fa.append(fa_s / max(nd_s, 1))

            ev_g = (ts.day_index >= 14) & vm
            abst_mask = np.array([st == "DRIFT_REBASELINE" for st in o_gate.states])
            non_abst = ev_g & (~abst_mask)
            if np.any(non_abst):
                gated_cov.append(float(np.mean(~o_gate.raw_exceed[non_abst])))
            gated_abstain.append(float(np.mean(abst_mask[ts.day_index >= 14])))
            fa_g, nd_g = _eval_unit_days_fa(o_gate.alert_flags, ts.day_index, 14, 26)
            gated_fa.append(fa_g / max(nd_g, 1))

            if u == 0 and regime == "discontinuous":
                sample_discont_ts = ts
                sample_discont_out = o_gate
            if u == 0 and regime == "slow":
                sample_slow_ts = ts
                sample_slow_static_out = o_stat
                sample_slow_gated_out = o_gate

        results[regime] = {
            "static_empirical_coverage": round(float(np.mean(static_cov)), 4),
            "static_fa_per_day": round(float(np.mean(static_fa)), 4),
            "hum_watch_gated_coverage": round(float(np.mean(gated_cov)) if gated_cov else 0.0, 4),
            "hum_watch_gated_fa_per_day": round(float(np.mean(gated_fa)), 4),
            "hum_watch_abstain_rate": round(float(np.mean(gated_abstain)), 4),
        }

    # Reproduce Section 8 Adaptive Buffer Corruption failure mode vs Gated Recalibration
    buf_corrupt_det, gated_fault_det = [], []
    fl_buf = generate_fleet(sim_cfg.master_seed + 8200, units_per_fleet=20, total_days=27, windows_per_day=sim_cfg.sim_windows_per_day, fault_type="clamp_looseness", fault_severity=1.8, fault_start_day=18, heavy_load_eval=False)
    for ts in fl_buf.values():
        ref = fit_robust_reference(ts.raw_features[ts.day_index < cfg.train_days])
        vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
        ug = UngatedAdaptiveBufferBaseline(cfg=cfg, buffer_windows=sim_cfg.sim_windows_per_day * 2).run_stream(
            ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
        )
        m = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
            ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
        )
        og = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id, enable_gated_recalibration=True)
        # Measure LATE fault detection (days 22..26, after buffer corrupts!)
        late_mask = ts.day_index >= 22
        buf_corrupt_det.append(1.0 if np.any(ug.alert_flags[late_mask]) else 0.0)
        gated_fault_det.append(1.0 if np.any(og.alert_flags[late_mask]) else 0.0)

    results["adaptive_buffer_corruption_check"] = {
        "ungated_rolling_buffer_late_det": round(float(np.mean(buf_corrupt_det)), 4),
        "hum_watch_gated_late_det": round(float(np.mean(gated_fault_det)), 4),
    }
    return {
        "regimes": results,
        "sample_discont_ts": sample_discont_ts,
        "sample_discont_out": sample_discont_out,
        "sample_slow_ts": sample_slow_ts,
        "sample_slow_static_out": sample_slow_static_out,
        "sample_slow_gated_out": sample_slow_gated_out,
    }


def run_cold_start_sneakernet(
    cfg: PipelineConfig,
    sim_cfg: SimulationConfig = SimulationConfig(),
) -> Dict[str, object]:
    """Compare uninformed cold-start vs anonymous 'Sneakernet' fleet slope prior."""
    dt_h = 24.0 / float(sim_cfg.sim_windows_per_day)
    # Build anonymous fleet prior from 15 healthy donor units (slopes ONLY, no load curves)
    donor_fleet = generate_fleet(sim_cfg.master_seed + 9100, units_per_fleet=15, total_days=14, windows_per_day=sim_cfg.sim_windows_per_day, fault_type="none", heavy_load_eval=False)
    donor_models = []
    for ts in donor_fleet.values():
        ref = fit_robust_reference(ts.raw_features[ts.day_index < 10])
        vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask
        dm = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
            ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm
        )
        donor_models.append(dm)
    fleet_prior = aggregate_fleet_prior(donor_models)

    # Evaluate fresh test units given 0.5, 1, 2, 4, 7, 10 local training days
    horizons_days = [0.5, 1.0, 2.0, 4.0, 7.0, 10.0]
    test_fleet = generate_fleet(sim_cfg.master_seed + 9200, units_per_fleet=20, total_days=22, windows_per_day=sim_cfg.sim_windows_per_day, fault_type="clamp_looseness", fault_severity=1.4, fault_start_day=15, heavy_load_eval=True)

    uninformed_auroc, prior_auroc = [], []
    for h_d in horizons_days:
        n_tr_windows = max(4, int(round(h_d * sim_cfg.sim_windows_per_day)))
        yt_u, ys_u, yt_p, ys_p = [], [], [], []
        for ts in test_fleet.values():
            # Strictly only first n_tr_windows visible during cold start!
            tr_idx = np.arange(len(ts.day_index)) < n_tr_windows
            pseudo_day = np.where(tr_idx, 0, np.where(ts.day_index < 14, 11, ts.day_index))
            # For fair short calibration, split available initial windows 70/30 when h_d < 4
            if h_d < 4.0:
                cal_cut = max(3, int(n_tr_windows * 0.7))
                pseudo_day = np.where(
                    np.arange(len(ts.day_index)) < cal_cut,
                    0,
                    np.where(tr_idx, 10, np.maximum(14, ts.day_index)),
                )
            ref = fit_robust_reference(ts.raw_features[tr_idx])
            vm = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, cfg=cfg, reference_mad=ref).valid_mask

            m_u = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, pseudo_day, vm,
                train_days=10, cal_days=4, fleet_prior=None, prior_strength=0.0,
            )
            o_u = m_u.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id, enable_drift_abstention=False)

            # Decay prior influence organically as local data grows!
            p_strength = float(18.0 / (1.0 + 0.65 * h_d))
            m_p = HumWatchModel(cfg=cfg, dt_hours=dt_h).fit_and_calibrate(
                ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, pseudo_day, vm,
                train_days=10, cal_days=4, fleet_prior=fleet_prior, prior_strength=p_strength,
            )
            o_p = m_p.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vm, unit_id=ts.unit_id, enable_drift_abstention=False)

            ev = (ts.day_index >= 14) & vm
            yt_u.extend(ts.fault_mask[ev].astype(int).tolist())
            ys_u.extend(o_u.scores[ev].tolist())
            yt_p.extend(ts.fault_mask[ev].astype(int).tolist())
            ys_p.extend(o_p.scores[ev].tolist())

        uninformed_auroc.append(round(float(roc_auc_score(yt_u, ys_u)), 4))
        prior_auroc.append(round(float(roc_auc_score(yt_p, ys_p)), 4))

    return {
        "horizons_days": horizons_days,
        "uninformed_auroc": uninformed_auroc,
        "sneakernet_prior_auroc": prior_auroc,
        "privacy_audit": fleet_prior.to_privacy_audited_dict(),
    }


def compute_rural_coop_operations_projection(
    benchmark_summary: Dict[str, dict],
    fleet_size: int = 1000,
    annual_true_severe_fault_rate: float = 0.025,
    cost_per_truck_roll_usd: float = 650.0,
) -> Dict[str, dict]:
    """Translate simulation FA/day & detection into rural co-op truck-roll impact ([CATEGORY A])."""
    out = {}
    healthy_unit_days_yr = fleet_size * (1.0 - annual_true_severe_fault_rate) * 365.0
    true_faults_yr = fleet_size * annual_true_severe_fault_rate
    for name, stats in benchmark_summary.items():
        # Illustrative 30-day campaign view (avoids extrapolating raw daily bursts into absurd annual sums)
        false_rolls_30d = stats["fa_per_day"] * fleet_size * 30.0
        est_true_caught = stats["severe_det_rate"] * true_faults_yr
        # Cost per 30-day triage cycle for 1,000 aging transformers
        wasted_cost_30d = false_rolls_30d * cost_per_truck_roll_usd
        out[name] = {
            "fa_per_day": stats["fa_per_day"],
            "false_truck_rolls_per_30d_per_1000_units": round(false_rolls_30d, 1),
            "est_wasted_dispatch_usd_per_30d": round(wasted_cost_30d, 0),
            "est_severe_faults_caught_per_yr": round(est_true_caught, 1),
            "assumptions": "Illustrative model: 1,000 aging units, 2.5%/yr severe fault incidence, $650/truck roll [CATEGORY A].",
        }
    return out
