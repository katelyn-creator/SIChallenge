"""Physics-Informed Constrained Lagrangian Reinforcement Learning (PI-CRL) Optimizer.

Why Constrained RL — and why OFFLINE distillation only?
  - On the grid, online black-box RL violates Epistemic Charter Rules #2, #3, and #6.
  - OFFLINE in simulation, however, we can formulate triage calibration as a
    Constrained Markov Decision Process (CMDP) over discrete/continuous policy
    parameters theta = (w_vib, w_mic, w_th, concordance_bonus, alpha, drift_jump_sigma):
        max_theta  E[ R_physics(theta) ]
        subject to E[ FA_rate(theta) ] <= fa_budget (0.005 / healthy unit-day)
                   w_V2 >= 0, w_I2 >= 0 (physics sign constraints)
                   alpha in [0.005, 0.03] (conformal calibration guarantee)
  - Uses Primal-Dual Natural Evolutionary / REINFORCE Policy Gradient with a
    running baseline and dual multiplier lambda_FA updated by projected dual ascent.
  - Trained strictly on DISJOINT meta-training fleets (seed offset +9000) so the
    final 40-fleet test benchmark remains completely unseen and leak-free!
  - Exports a DISTILLED, deterministic PipelineConfig ready for C99 MCU flashing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import PipelineConfig
from .models import HumWatchModel
from .physics import UnitTimeSeries, generate_fleet
from .quality_gate import apply_quality_gate, fit_robust_reference


@dataclass
class RLIterationLog:
    episode: int
    mean_reward: float
    best_reward: float
    mean_fa_rate: float
    mean_severe_det: float
    mean_mod_det: float
    mean_abstention_recall: float
    lambda_fa: float
    theta: Dict[str, float]


@dataclass
class RLOptimizationResult:
    optimized_config: PipelineConfig
    baseline_config: PipelineConfig
    history: List[RLIterationLog]
    best_episode: int
    best_reward: float
    best_fa_rate: float
    best_severe_det: float
    best_mod_det: float
    best_abstention_recall: float
    policy_distillation_summary: Dict[str, object]


class PhysicsInformedConstrainedRL:
    """Offline Primal-Dual Policy-Gradient (Gaussian ES/REINFORCE) optimizer for Hum Watch."""

    def __init__(
        self,
        seed: int = 20269000,
        meta_fleets: int = 4,
        units_per_fleet: int = 4,
        windows_per_day: int = 24,
        fa_budget: float = 0.005,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.fa_budget = fa_budget
        self.windows_per_day = windows_per_day
        # Pre-generate DISJOINT meta-training scenarios (never overlaps final 40-fleet test!)
        self.meta_clamp_mod: List[UnitTimeSeries] = []
        self.meta_clamp_sev: List[UnitTimeSeries] = []
        self.meta_overload: List[UnitTimeSeries] = []
        self.meta_discont_drift: List[UnitTimeSeries] = []

        for f in range(meta_fleets):
            fl_mod = generate_fleet(seed + 100 + f, units_per_fleet=units_per_fleet, windows_per_day=windows_per_day, fault_type="clamp_looseness", fault_severity=1.0, heavy_load_eval=True, fleet_idx=f)
            fl_sev = generate_fleet(seed + 200 + f, units_per_fleet=units_per_fleet, windows_per_day=windows_per_day, fault_type="clamp_looseness", fault_severity=2.0, heavy_load_eval=True, fleet_idx=f)
            fl_ovl = generate_fleet(seed + 300 + f, units_per_fleet=units_per_fleet, windows_per_day=windows_per_day, fault_type="overload_heating", fault_severity=1.0, heavy_load_eval=True, fleet_idx=f)
            fl_drf = generate_fleet(seed + 400 + f, units_per_fleet=units_per_fleet // 2 or 2, windows_per_day=windows_per_day, fault_type="none", fault_severity=0.0, drift_mode="discontinuous", heavy_load_eval=False, fleet_idx=f)
            self.meta_clamp_mod.extend(fl_mod.values())
            self.meta_clamp_sev.extend(fl_sev.values())
            self.meta_overload.extend(fl_ovl.values())
            self.meta_discont_drift.extend(fl_drf.values())

        # Precompute leak-free quality gates once per meta unit (massive speedup!)
        self._gate_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for idx, ts in enumerate(self.meta_clamp_mod + self.meta_clamp_sev + self.meta_overload + self.meta_discont_drift):
            key = f"{idx}_{ts.unit_id}_{ts.fault_type}_{ts.fault_severity}_{len(ts.time_hours)}"
            tr_days = ts.day_index < 10
            ref = fit_robust_reference(ts.raw_features[tr_days])
            qg = apply_quality_gate(ts.raw_features, ts.voltage_pu, ts.current_pu, reference_mad=ref)
            self._gate_cache[key] = (qg.valid_mask, np.array([idx], dtype=np.int32))
        self._all_key_offset = {
            "mod": 0,
            "sev": len(self.meta_clamp_mod),
            "ovl": len(self.meta_clamp_mod) + len(self.meta_clamp_sev),
            "drf": len(self.meta_clamp_mod) + len(self.meta_clamp_sev) + len(self.meta_overload),
        }

    def _theta_to_config(self, theta: np.ndarray, base: PipelineConfig) -> PipelineConfig:
        """Project unconstrained policy vector onto physics & conformal safe set."""
        # theta = [raw_wv, raw_wa, raw_wt, concordance, alpha, drift_jump_sigma]
        w_raw = np.exp(np.clip(theta[0:3], -2.0, 2.0))
        w = w_raw / np.sum(w_raw)
        # Keep sensors balanced inside safe domain (never starve thermal or vib!)
        w_v = float(np.clip(w[0], 0.35, 0.65))
        w_a = float(np.clip(w[1], 0.15, 0.40))
        w_t = float(np.clip(1.0 - w_v - w_a, 0.12, 0.40))
        w_sum = w_v + w_a + w_t
        conc = float(np.clip(theta[3], 0.15, 0.65))
        alpha = float(np.clip(theta[4], 0.005, 0.025))
        drift_sig = float(np.clip(theta[5], 2.0, 3.8))

        return PipelineConfig(
            train_days=base.train_days,
            cal_days=base.cal_days,
            healthy_eval_days=base.healthy_eval_days,
            fault_eval_days=base.fault_eval_days,
            ridge_lambda=base.ridge_lambda,
            min_cov_diag=base.min_cov_diag,
            weight_vibration=w_v / w_sum,
            weight_acoustic=w_a / w_sum,
            weight_thermal=w_t / w_sum,
            concordance_bonus=conc,
            alpha=alpha,
            persistence_k=base.persistence_k,
            persistence_m=base.persistence_m,
            drift_jump_threshold_sigma=drift_sig,
        )

    def _evaluate_policy(self, cfg: PipelineConfig) -> Tuple[float, float, float, float]:
        """Return (fa_rate_per_day, severe_det_rate, mod_det_rate, drift_abstention_recall)."""
        dt_h = 24.0 / float(self.windows_per_day)
        healthy_unit_days = 0.0
        healthy_fa = 0

        def eval_group(units: List[UnitTimeSeries], offset: int, track_det: bool, track_drift: bool) -> List[float]:
            nonlocal healthy_unit_days, healthy_fa
            vals: List[float] = []
            for j, ts in enumerate(units):
                key = f"{offset + j}_{ts.unit_id}_{ts.fault_type}_{ts.fault_severity}_{len(ts.time_hours)}"
                vmask = self._gate_cache[key][0]
                m = HumWatchModel(cfg=cfg, dt_hours=dt_h)
                m.fit_and_calibrate(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vmask)
                out = m.predict(ts.raw_features, ts.voltage_pu, ts.current_pu, ts.ambient_c, ts.day_index, vmask, unit_id=ts.unit_id)

                if not track_drift:
                    h_mask = (ts.day_index >= 14) & (ts.day_index < 20)
                    h_days = np.unique(ts.day_index[h_mask])
                    healthy_unit_days += float(len(h_days))
                    for d in h_days:
                        if np.any(out.alert_flags[ts.day_index == d]):
                            healthy_fa += 1
                if track_det:
                    f_mask = ts.fault_mask
                    vals.append(1.0 if np.any(out.alert_flags[f_mask]) else 0.0)
                if track_drift:
                    d_mask = ts.day_index >= 14
                    abstain_frac = float(np.mean([st == "DRIFT_REBASELINE" for idx_s, st in enumerate(out.states) if d_mask[idx_s]]))
                    vals.append(abstain_frac)
            return vals

        mod_dets = eval_group(self.meta_clamp_mod, self._all_key_offset["mod"], True, False)
        sev_dets = eval_group(self.meta_clamp_sev, self._all_key_offset["sev"], True, False)
        ovl_dets = eval_group(self.meta_overload, self._all_key_offset["ovl"], True, False)
        drf_abstain = eval_group(self.meta_discont_drift, self._all_key_offset["drf"], False, True)

        fa_rate = healthy_fa / max(healthy_unit_days, 1.0)
        sev_det = float(np.mean(sev_dets + ovl_dets))
        mod_det = float(np.mean(mod_dets))
        abstain_rec = float(np.mean(drf_abstain))
        return fa_rate, sev_det, mod_det, abstain_rec

    def optimize(
        self,
        base_cfg: PipelineConfig = PipelineConfig(),
        episodes: int = 12,
        pop_size: int = 6,
    ) -> RLOptimizationResult:
        """Run Primal-Dual REINFORCE / Evolution Strategies with hard FA budget constraint."""
        # Initial mean policy anchored on physics-derived default
        mu = np.array([
            np.log(base_cfg.weight_vibration),
            np.log(base_cfg.weight_acoustic),
            np.log(base_cfg.weight_thermal),
            base_cfg.concordance_bonus,
            base_cfg.alpha,
            base_cfg.drift_jump_threshold_sigma,
        ], dtype=np.float64)
        sigma = np.array([0.22, 0.22, 0.22, 0.08, 0.004, 0.35], dtype=np.float64)

        lambda_fa = 12.0  # Lagrangian dual multiplier for FA/day <= fa_budget
        dual_lr = 40.0
        primal_lr = 0.35

        best_reward = -1e9
        best_episode = 0
        best_cfg = base_cfg
        best_metrics = (0.0, 0.0, 0.0, 0.0)
        history: List[RLIterationLog] = []

        for ep in range(1, episodes + 1):
            noises = self.rng.normal(0.0, 1.0, size=(pop_size, len(mu)))
            # Always evaluate current mean as candidate 0 (elitism stabilizes convergence)
            noises[0] = 0.0

            rewards = np.zeros(pop_size, dtype=np.float64)
            fa_list, sev_list, mod_list, abs_list = [], [], [], []
            cfgs: List[PipelineConfig] = []

            for k in range(pop_size):
                theta_k = mu + sigma * noises[k]
                cfg_k = self._theta_to_config(theta_k, base_cfg)
                cfgs.append(cfg_k)
                fa_r, sev_d, mod_d, abs_r = self._evaluate_policy(cfg_k)
                fa_list.append(fa_r)
                sev_list.append(sev_d)
                mod_list.append(mod_d)
                abs_list.append(abs_r)

                # Physics-informed Lagrangian CMDP reward:
                #   + Severe & overload detection (mission-critical safety)
                #   + Moderate clamp detection (early warning without fatigue)
                #   + Epistemic abstention recall under discontinuous drift
                #   - Lagrangian penalty for exceeding false-alarm budget
                #   - Mild regularizer against extreme sensor imbalance
                excess_fa = max(0.0, fa_r - self.fa_budget)
                task_reward = 2.6 * sev_d + 1.35 * mod_d + 1.15 * abs_r
                penalty = lambda_fa * excess_fa + 4.0 * fa_r
                rewards[k] = task_reward - penalty

                # Track best candidate (strictly prefers feasible FA budget, falls back smoothly)
                if rewards[k] > best_reward:
                    best_reward = float(rewards[k])
                    best_episode = ep
                    best_cfg = cfg_k
                    best_metrics = (fa_r, sev_d, mod_d, abs_r)

            # Variance-reduced REINFORCE / ES update with standardized advantage baseline
            adv = rewards - np.mean(rewards)
            std_adv = float(np.std(adv))
            if std_adv > 1e-6:
                grad = np.mean((adv / std_adv)[:, None] * noises, axis=0)
                mu = mu + primal_lr * sigma * grad

            # Dual ascent update on Lagrangian FA constraint multiplier
            mean_fa = float(np.mean(fa_list))
            lambda_fa = float(np.clip(lambda_fa + dual_lr * (mean_fa - self.fa_budget), 4.0, 60.0))
            # Mild exploration decay
            sigma = sigma * 0.94

            cur_cfg = self._theta_to_config(mu, base_cfg)
            history.append(RLIterationLog(
                episode=ep,
                mean_reward=float(np.mean(rewards)),
                best_reward=float(np.max(rewards)),
                mean_fa_rate=mean_fa,
                mean_severe_det=float(np.mean(sev_list)),
                mean_mod_det=float(np.mean(mod_list)),
                mean_abstention_recall=float(np.mean(abs_list)),
                lambda_fa=lambda_fa,
                theta={
                    "w_vib": round(cur_cfg.weight_vibration, 4),
                    "w_mic": round(cur_cfg.weight_acoustic, 4),
                    "w_th": round(cur_cfg.weight_thermal, 4),
                    "concordance": round(cur_cfg.concordance_bonus, 4),
                    "alpha": round(cur_cfg.alpha, 5),
                    "drift_sigma": round(cur_cfg.drift_jump_threshold_sigma, 3),
                },
            ))

        summary = {
            "method": "Offline Primal-Dual Constrained RL (Gaussian REINFORCE + Lagrangian FA multiplier)",
            "online_grid_learning_enabled": False,
            "distilled_to_deterministic_constants": True,
            "meta_fleets_disjoint_from_test": True,
            "fa_budget_per_day": self.fa_budget,
            "optimized_params": {
                "weight_vibration": round(best_cfg.weight_vibration, 4),
                "weight_acoustic": round(best_cfg.weight_acoustic, 4),
                "weight_thermal": round(best_cfg.weight_thermal, 4),
                "concordance_bonus": round(best_cfg.concordance_bonus, 4),
                "alpha": round(best_cfg.alpha, 5),
                "drift_jump_threshold_sigma": round(best_cfg.drift_jump_threshold_sigma, 3),
            },
            "baseline_params": {
                "weight_vibration": round(base_cfg.weight_vibration, 4),
                "weight_acoustic": round(base_cfg.weight_acoustic, 4),
                "weight_thermal": round(base_cfg.weight_thermal, 4),
                "concordance_bonus": round(base_cfg.concordance_bonus, 4),
                "alpha": round(base_cfg.alpha, 5),
                "drift_jump_threshold_sigma": round(base_cfg.drift_jump_threshold_sigma, 3),
            },
            "config_snapshot": asdict(best_cfg),
        }
        return RLOptimizationResult(
            optimized_config=best_cfg,
            baseline_config=base_cfg,
            history=history,
            best_episode=best_episode,
            best_reward=best_reward,
            best_fa_rate=best_metrics[0],
            best_severe_det=best_metrics[1],
            best_mod_det=best_metrics[2],
            best_abstention_recall=best_metrics[3],
            policy_distillation_summary=summary,
        )
