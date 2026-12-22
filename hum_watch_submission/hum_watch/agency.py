"""High-Agency Autonomous Research & Verification Orchestrator for Hum Watch.

Autonomously executes the complete scientific development loop within strict
runtime (<24h wall-clock ceiling; actual runtime ~25-45s on CPU) and hard
Epistemic Guardrail constraints:
  Phase 1: Physics-Informed Constrained RL policy discovery (disjoint meta-fleets)
  Phase 2: Symmetric 40-fleet benchmark (Default vs RL-Opt vs Baselines + Raw ablation)
  Phase 3: Severity sweep + 20-fleet Sensor Ablation + 100-unit Drift & Buffer tests
  Phase 4: Privacy-Preserving 'Sneakernet' cold-start evaluation
  Phase 5: Multi-objective Edge Compression, Q15 Quantization & STM32 C99 Export
  Phase 6: Executable AI Guardrails (6 God Rules) + Legacy Policy Manifest registration
  Phase 7: Federal Executive Order Alignment Audit (EO 14154..14421)
  Phase 8: Offline 3+ LLM Red-Team / Policy / Physics Audit Council (Gemini, Claude, GPT, Ollama)
  Phase 9: Publication-Grade 8-Figure Generation + JSON Ledger + Executive Report
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .config import EVIDENCE_TAG, SCHEMA_VERSION, EvidenceLedger, HardwareBudget, PipelineConfig, SimulationConfig
from .council import MultiLLMCouncil
from .guardrails import EpistemicGuardrailEngine, LegacyPolicyManager
from .optimizer import export_stm32_c99_edge, run_pareto_optimization
from .plotting import (
    plot_01_architecture_pipeline,
    plot_02_physics_harmonics_thermal,
    plot_03_symmetric_benchmark_roc,
    plot_04_severity_and_ablation,
    plot_05_drift_and_abstention,
    plot_06_rl_training_and_pareto,
    plot_07_cold_start_sneakernet,
    plot_08_white_house_coops_impact,
)
from .policy import export_policy_report_dict
from .rl_agent import PhysicsInformedConstrainedRL
from .simulation import (
    compute_rural_coop_operations_projection,
    run_cold_start_sneakernet,
    run_drift_stress_test,
    run_sensor_ablation,
    run_severity_sweep,
    run_symmetric_fleet_benchmark,
)


class AutonomousHumWatchAgent:
    """High-agency bounded scientific pipeline that develops, optimizes, audits, and exports Hum Watch."""

    def __init__(self, project_root: Path, sim_cfg: SimulationConfig = SimulationConfig()) -> None:
        self.project_root = Path(project_root)
        self.out_dir = self.project_root / "outputs"
        self.fig_dir = self.out_dir / "figures"
        self.edge_dir = self.project_root / "exported_edge"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.edge_dir.mkdir(parents=True, exist_ok=True)
        self.sim_cfg = sim_cfg
        self.base_cfg = PipelineConfig()
        self.budget = HardwareBudget()
        self.agent_log: List[dict] = []

    def _log(self, phase: str, message: str, start_t: float) -> None:
        elapsed = time.perf_counter() - start_t
        entry = {"elapsed_s": round(elapsed, 2), "phase": phase, "message": message}
        self.agent_log.append(entry)
        print(f"[{elapsed:6.2f}s] [{phase}] {message}", flush=True)

    def _check_budget(self, start_t: float) -> None:
        if (time.perf_counter() - start_t) > self.sim_cfg.max_runtime_seconds:
            raise TimeoutError("Exceeded wall-clock runtime budget!")

    def run(self, rl_episodes: int = 10, rl_pop_size: int = 6, allow_live_llms: bool = True) -> Dict[str, object]:
        t0 = time.perf_counter()
        self._log("INIT", f"Starting Hum Watch Autonomous Pipeline (schema={SCHEMA_VERSION}, seed={self.sim_cfg.master_seed}, ceiling=24h)", t0)

        # Phase 1: Physics-Informed Constrained RL policy discovery on disjoint meta-fleets
        self._log("PHASE-1", "Running Offline Primal-Dual Physics-Informed Constrained RL (disjoint meta-fleets)...", t0)
        rl_opt = PhysicsInformedConstrainedRL(
            seed=self.sim_cfg.master_seed + 9000,
            meta_fleets=3,
            units_per_fleet=4,
            windows_per_day=self.sim_cfg.sim_windows_per_day,
            fa_budget=0.005,
        )
        rl_res = rl_opt.optimize(base_cfg=self.base_cfg, episodes=rl_episodes, pop_size=rl_pop_size)
        self._log("PHASE-1", f"RL converged (best ep={rl_res.best_episode}, reward={rl_res.best_reward:.3f}, meta_FA={rl_res.best_fa_rate:.4f}/d, alpha={rl_res.optimized_config.alpha:.4f})", t0)
        self._check_budget(t0)

        # Phase 2: Full symmetric 40-fleet benchmark
        self._log("PHASE-2", f"Running symmetric {self.sim_cfg.num_fleets}-fleet benchmark ({self.sim_cfg.num_fleets * self.sim_cfg.units_per_fleet * 6} healthy unit-days)...", t0)
        bench = run_symmetric_fleet_benchmark(self.base_cfg, rl_res.optimized_config, self.sim_cfg)
        hw_rl_stats = bench["summary"]["Hum Watch RL-Opt (Conformal)"]
        hw_def_stats = bench["summary"]["Hum Watch Default (Conformal)"]
        # Autonomous agent selection: pick best safety-compliant model (lowest FA, tie-break AUROC)
        if hw_rl_stats["fa_per_day"] <= hw_def_stats["fa_per_day"] + 1e-6 and hw_rl_stats["auroc"] >= hw_def_stats["auroc"] - 0.01:
            selected_name = "Hum Watch RL-Opt (Conformal)"
            selected_cfg = rl_res.optimized_config
            selected_stats = hw_rl_stats
        else:
            selected_name = "Hum Watch Default (Conformal)"
            selected_cfg = self.base_cfg
            selected_stats = hw_def_stats
        self._log("PHASE-2", f"Autonomous selection -> {selected_name}: FA={selected_stats['fa_per_day']:.4f}/d, AUROC={selected_stats['auroc']:.4f}, SevDet={selected_stats['severe_det_rate']:.4f}", t0)
        self._check_budget(t0)

        # Phase 3: Severity sweep, 20-fleet sensor ablation, 100-unit drift stress test
        self._log("PHASE-3", "Running fault severity sweep (0.5/1.0/2.0), 20-fleet sensor ablation, & 100-unit drift stress tests...", t0)
        sev_table = run_severity_sweep(selected_cfg, self.sim_cfg, n_fleets=8)
        ablation = run_sensor_ablation(selected_cfg, self.sim_cfg)
        drift_res = run_drift_stress_test(selected_cfg, self.sim_cfg)
        self._log("PHASE-3", f"Discontinuous drift abstention={drift_res['regimes']['discontinuous']['hum_watch_abstain_rate']:.3f}; Un-gated buffer late det={drift_res['regimes']['adaptive_buffer_corruption_check']['ungated_rolling_buffer_late_det']:.2f} vs gated={drift_res['regimes']['adaptive_buffer_corruption_check']['hum_watch_gated_late_det']:.2f}", t0)
        self._check_budget(t0)

        # Phase 4: Privacy-preserving Sneakernet cold start
        self._log("PHASE-4", "Evaluating anonymous 'Sneakernet' fleet slope prior cold-start curve...", t0)
        cold_res = run_cold_start_sneakernet(selected_cfg, self.sim_cfg)
        self._log("PHASE-4", f"12h Cold-Start AUROC: uninformed={cold_res['uninformed_auroc'][0]:.3f} -> Sneakernet={cold_res['sneakernet_prior_auroc'][0]:.3f}", t0)

        # Phase 5: Multi-objective Edge Compression, Q15 Quantization & STM32 C99 Export
        self._log("PHASE-5", "Running Pareto edge model compression & Q15 fixed-point quantization...", t0)
        candidates, recommended, ref_model = run_pareto_optimization(
            selected_cfg,
            seed=self.sim_cfg.master_seed + 5500,
            n_fleets=8,
            units_per_fleet=5,
            windows_per_day=self.sim_cfg.sim_windows_per_day,
        )
        h_path, c_path = export_stm32_c99_edge(ref_model, recommended, self.edge_dir, budget=self.budget)
        self._log("PHASE-5", f"Recommended edge model: {recommended.name} | Flash={recommended.flash_bytes} B | SRAM={recommended.sram_bytes} B | Est BOM=${recommended.est_bom_usd:.2f} | Exported {c_path.name}", t0)

        # Phase 6: Executable AI Guardrails + Legacy Policy Registry
        self._log("PHASE-6", "Executing 6 AI God Rules Guardrail audit & Legacy Policy registration...", t0)
        guard_engine = EpistemicGuardrailEngine()
        guard_report = guard_engine.run_full_audit(
            model=bench["fitted_sample_model"],
            attribution_sample=bench["sample_attribution"],
            seed=self.sim_cfg.master_seed,
            shared_quality_gate=True,
            shared_splits=True,
            shared_persistence=True,
            auto_breaker_control=False,
            auto_crew_dispatch=False,
            radio_enabled=False,
        )
        legacy = LegacyPolicyManager()
        legacy.register_version(
            version="2.0.0-baseline-conformal",
            config_payload=asdict(self.base_cfg),
            notes="Initial physics-constrained split-conformal baseline.",
            approved_by_human=True,
            promote_active=True,
        )
        legacy.register_version(
            version=SCHEMA_VERSION,
            config_payload=asdict(selected_cfg),
            notes=f"Autonomous pipeline candidate ({selected_name}); pending human bench sign-off for field promotion.",
            approved_by_human=False,
            promote_active=False,
        )
        self._log("PHASE-6", f"Guardrails all_passed={guard_report.all_passed}; Legacy active={legacy.active_version}, candidate={SCHEMA_VERSION}", t0)

        # Phase 7: Federal Executive Order Alignment & Rural Co-op Operations Impact
        self._log("PHASE-7", "Evaluating White House EO matrix (EO 14154..14421) & rural co-op operations projection...", t0)
        policy_report = export_policy_report_dict()
        ops_proj = compute_rural_coop_operations_projection(bench["summary"])

        # Phase 8: Offline 3+ LLM Red-Team / Physics / Policy Audit Council
        self._log("PHASE-8", "Running Multi-LLM Council (Gemini, Claude, OpenAI GPT, Local Ollama)...", t0)
        audit_payload = {
            "evidence_tag": EVIDENCE_TAG,
            "selected_model": selected_name,
            "hum_watch_metrics": {
                "fa_per_day": selected_stats["fa_per_day"],
                "auroc": selected_stats["auroc"],
                "severe_clamp_det": sev_table["clamp_looseness"]["2.0"],
                "overload_det": sev_table["overload_heating"]["1.0"],
            },
            "guardrails_all_passed": guard_report.all_passed,
            "discontinuous_drift_abstain_rate": drift_res["regimes"]["discontinuous"]["hum_watch_abstain_rate"],
            "recommended_bom_usd": recommended.est_bom_usd,
            "recommended_flash_bytes": recommended.flash_bytes,
            "audit_chain_verified": bench["audit_chain_verified"],
        }
        council = MultiLLMCouncil(include_local_ollama=True)
        council_report = council.run_audit(audit_payload, allow_live_apis=allow_live_llms)
        self._log("PHASE-8", f"Council consensus={council_report.consensus_decision} across {council_report.n_distinct_model_families} model families (all_live={council_report.all_live_apis})", t0)

        # Phase 9: Generate 8 Publication-Grade Figures
        self._log("PHASE-9", "Rendering 8 publication-grade PNG charts...", t0)
        figs = [
            plot_01_architecture_pipeline(self.fig_dir / "fig01_architecture_pipeline.png"),
            plot_02_physics_harmonics_thermal(bench["sample_unit_ts"], bench["sample_hw_out"], self.fig_dir / "fig02_physics_harmonics_thermal.png"),
            plot_03_symmetric_benchmark_roc(bench["summary"], bench["roc_curves"], self.fig_dir / "fig03_symmetric_benchmark_roc.png"),
            plot_04_severity_and_ablation(sev_table, ablation, self.fig_dir / "fig04_severity_and_ablation.png"),
            plot_05_drift_and_abstention(drift_res, self.fig_dir / "fig05_drift_and_abstention.png"),
            plot_06_rl_training_and_pareto(rl_res.history, candidates, self.fig_dir / "fig06_rl_training_and_pareto.png"),
            plot_07_cold_start_sneakernet(cold_res, self.fig_dir / "fig07_cold_start_sneakernet.png"),
            plot_08_white_house_coops_impact(ops_proj, self.fig_dir / "fig08_white_house_coops_impact.png"),
        ]

        total_elapsed = time.perf_counter() - t0
        ledger = EvidenceLedger()
        results_json = {
            "meta": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "schema_version": SCHEMA_VERSION,
                "evidence_tag": EVIDENCE_TAG,
                "master_seed": self.sim_cfg.master_seed,
                "total_runtime_seconds": round(total_elapsed, 2),
                "wall_clock_ceiling_hours": 24.0,
                "selected_model": selected_name,
            },
            "evidence_ledger": asdict(ledger),
            "rl_optimization": {
                "best_episode": rl_res.best_episode,
                "best_reward": round(rl_res.best_reward, 4),
                "best_fa_rate": round(rl_res.best_fa_rate, 5),
                "best_severe_det": round(rl_res.best_severe_det, 4),
                "best_mod_det": round(rl_res.best_mod_det, 4),
                "best_abstention_recall": round(rl_res.best_abstention_recall, 4),
                "distillation": rl_res.policy_distillation_summary,
                "history": [asdict(h) for h in rl_res.history],
            },
            "symmetric_benchmark": bench["summary"],
            "sample_attribution": bench["sample_attribution"],
            "audit_chain": {
                "verified": bench["audit_chain_verified"],
                "records": bench["audit_chain_records"],
                "genesis_hash": bench["audit_chain_genesis"],
                "tail_hash": bench["audit_chain_tail"],
            },
            "severity_sweep": sev_table,
            "sensor_ablation": ablation,
            "drift_stress_test": drift_res["regimes"],
            "cold_start_sneakernet": cold_res,
            "edge_optimization": {
                "recommended": asdict(recommended),
                "candidates": [asdict(c) for c in candidates],
                "exported_files": [str(h_path.name), str(c_path.name)],
            },
            "rural_coop_operations": ops_proj,
            "guardrails": guard_report.to_dict(),
            "legacy_policy_manifest": legacy.export_manifest(),
            "federal_policy": policy_report,
            "multi_llm_council": council_report.to_dict(),
            "figures": [str(p.name) for p in figs],
            "agent_execution_log": self.agent_log,
        }

        json_path = self.out_dir / "simulation_results.json"
        json_path.write_text(json.dumps(results_json, indent=2), encoding="utf-8")

        md_path = self.out_dir / "RUN_SUMMARY_REPORT.md"
        md_path.write_text(self._build_markdown_summary(results_json), encoding="utf-8")

        self._log("DONE", f"Complete end-to-end simulation finished in {total_elapsed:.2f}s (<24h ceiling!). Results saved to {json_path.name}", t0)
        return results_json

    @staticmethod
    def _build_markdown_summary(r: dict) -> str:
        lines = [
            "# Hum Watch — Automated End-to-End Simulation Summary",
            "",
            f"> **Evidence Notice (`{r['meta']['evidence_tag']}`):** Every quantitative metric below originates strictly from deterministic, fixed-seed computer simulation (seed `{r['meta']['master_seed']}`). Zero physical bench or utility field measurements are claimed.",
            "",
            f"- **Runtime:** `{r['meta']['total_runtime_seconds']} s` (wall-clock budget ceiling: `24.0 h`)",
            f"- **Autonomously Selected Model:** `{r['meta']['selected_model']}`",
            f"- **AI Guardrails (6 Epistemic God Rules):** `all_passed = {r['guardrails']['all_passed']}`",
            f"- **SHA-256 Micro-SD Audit Chain Verified:** `{r['audit_chain']['verified']}` (`{r['audit_chain']['records']}` records)",
            f"- **Multi-LLM Council Consensus:** `{r['multi_llm_council']['consensus_decision']}` ({r['multi_llm_council']['n_distinct_model_families']} families, `all_live_apis={r['multi_llm_council']['all_live_apis']}`)",
            "",
            "## 1. Symmetric Benchmark (40 Fleets, Heavy-Load Healthy Eval)",
            "",
            "| Model | FA / Healthy Day | 95% Fleet CI | AUROC | Severe Fault Det. |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, s in r["symmetric_benchmark"].items():
            lines.append(f"| {name} | {s['fa_per_day']:.4f} | [{s['ci95_lo']:.4f}, {s['ci95_hi']:.4f}] | {s['auroc']:.4f} | {s['severe_det_rate']:.4f} |")

        lines += [
            "",
            "## 2. Fault Severity Sweep (Selected Model)",
            "",
            "| Fault Mode | Severity 0.5 | Severity 1.0 | Severity 2.0 |",
            "|---|---:|---:|---:|",
        ]
        for mode, d in r["severity_sweep"].items():
            lines.append(f"| {mode.replace('_', ' ').title()} | {d['0.5']:.2f} | {d['1.0']:.2f} | {d['2.0']:.2f} |")

        lines += [
            "",
            "## 3. Sensor Ablation (20 Fleets)",
            "",
            "| Configuration | Clamp Det. | Overload Det. | FA / Day |",
            "|---|---:|---:|---:|",
        ]
        for cfg_name, a in r["sensor_ablation"].items():
            lines.append(f"| {cfg_name} | {a['clamp_det']:.2f} | {a['overload_det']:.2f} | {a['fa_per_day']:.4f} |")

        lines += [
            "",
            "## 4. Drift Stress Test & Adaptive Buffer Corruption Verification",
            "",
            "| Regime | Static Coverage | Static FA/day | Hum Watch Coverage | Hum Watch FA/day | Abstain Rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for rk in ("baseline", "slow", "discontinuous"):
            dr = r["drift_stress_test"][rk]
            lines.append(
                f"| {rk.title()} | {dr['static_empirical_coverage']:.3f} | {dr['static_fa_per_day']:.3f} | "
                f"{dr['hum_watch_gated_coverage']:.3f} | {dr['hum_watch_gated_fa_per_day']:.3f} | {dr['hum_watch_abstain_rate']:.3f} |"
            )
        bc = r["drift_stress_test"]["adaptive_buffer_corruption_check"]
        lines += [
            "",
            f"- **Un-gated Rolling Buffer Late Detection (Buffer Corruption):** `{bc['ungated_rolling_buffer_late_det']:.2f}` vs. **Hum Watch Gated:** `{bc['hum_watch_gated_late_det']:.2f}`",
            "",
            "## 5. Edge Model Compression & STM32 C99 Export",
            "",
            f"**Recommended Edge Model:** `{r['edge_optimization']['recommended']['name']}` "
            f"(Flash: `{r['edge_optimization']['recommended']['flash_bytes']} B`, "
            f"SRAM: `{r['edge_optimization']['recommended']['sram_bytes']} B`, "
            f"Est. BOM: `${r['edge_optimization']['recommended']['est_bom_usd']:.2f}` USD `[CATEGORY D]`)",
            "",
            "| Candidate | Quant | Sensors | Flash (B) | SRAM (B) | Est BOM ($) | AUROC | Sev Det | Ovl Det | FA/d | Pareto |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for c in r["edge_optimization"]["candidates"]:
            lines.append(
                f"| {c['name']} | {c['quantization']} | {c['n_sensors']} | {c['flash_bytes']} | {c['sram_bytes']} | "
                f"${c['est_bom_usd']:.2f} | {c['auroc']:.3f} | {c['severe_det_rate']:.2f} | {c['overload_det_rate']:.2f} | "
                f"{c['fa_per_day']:.4f} | {'YES' if c['is_pareto_optimal'] else 'no'} |"
            )

        lines += [
            "",
            "## 6. Sample Plain-Language Attribution Output",
            "",
            f"```\n{r['sample_attribution']}\n```",
            "",
            "## 7. Multi-LLM Council Verdicts",
            "",
            f"> {r['multi_llm_council']['provenance_notice']}",
            "",
            "| Provider | Model | Role | Mode | Decision |",
            "|---|---|---|---|---|",
        ]
        for v in r["multi_llm_council"]["verdicts"]:
            lines.append(f"| {v['provider']} | `{v['model_id']}` | {v['role']} | `{v['execution_mode']}` | **{v['decision']}** |")

        lines.append("")
        return "\n".join(lines)
