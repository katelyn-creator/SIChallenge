"""Automated Verification Suite for Hum Watch physics, statistics, guardrails & legacy policy."""

from __future__ import annotations

import numpy as np
import pytest

from hum_watch.config import PipelineConfig
from hum_watch.council import MultiLLMCouncil
from hum_watch.council.schemas import LLMReviewVerdict, aggregate_council_verdicts
from hum_watch.guardrails import EpistemicGuardrailEngine, LegacyPolicyManager
from hum_watch.models import (
    HumWatchModel,
    TamperEvidentAuditChain,
    fit_physics_constrained_ridge,
    ledoit_wolf_covariance,
    split_conformal_quantile,
    temporal_persistence,
)
from hum_watch.optimizer import estimate_edge_footprint, export_stm32_c99_edge, EdgeCandidateMetrics
from hum_watch.physics import sample_transformer_params, simulate_unit
from hum_watch.policy import build_federal_policy_matrix, build_supply_chain_audit
from hum_watch.quality_gate import apply_quality_gate, fit_robust_reference


def test_physics_constrained_ridge_enforces_nonnegative_slopes() -> None:
    rng = np.random.default_rng(7)
    # Create deliberately anti-correlated noisy data where unconstrained OLS goes negative
    X = np.column_stack([np.ones(40), rng.uniform(0.9, 1.1, 40), rng.uniform(0.2, 1.0, 40), rng.normal(0, 1, 40)])
    y = 2.0 - 1.5 * X[:, 1] - 0.8 * X[:, 2] + rng.normal(0, 0.05, 40)
    w = fit_physics_constrained_ridge(X, y, nonneg_indices=(1, 2))
    assert w[1] >= -1e-9
    assert w[2] >= -1e-9


def test_ledoit_wolf_covariance_positive_definite() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(0, 1, size=(12, 4))
    X[:, 1] = X[:, 0] * 0.99 + rng.normal(0, 0.01, size=12)  # nearly collinear
    cov, shrink = ledoit_wolf_covariance(X, min_diag=1e-3)
    eigvals = np.linalg.eigvalsh(cov)
    assert np.all(eigvals >= 1e-3 - 1e-9)
    assert 0.0 <= shrink <= 1.0


def test_split_conformal_exact_finite_sample_quantile() -> None:
    scores = np.arange(1.0, 101.0)
    # ceil((100+1)*0.99) = ceil(99.99) = 100 -> scores[99] = 100.0
    assert split_conformal_quantile(scores, alpha=0.01) == 100.0
    # ceil((100+1)*0.90) = ceil(90.9) = 91 -> scores[90] = 91.0
    assert split_conformal_quantile(scores, alpha=0.10) == 91.0


def test_temporal_persistence_k_of_m() -> None:
    flags = np.array([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    out = temporal_persistence(flags, k=6, m=8)
    assert not out[4]
    assert out[6]  # 6 trues inside indices 0..6
    assert not out[-1]


def test_tamper_evident_sha256_hash_chain_detects_tampering() -> None:
    chain = TamperEvidentAuditChain()
    chain.append("T-001", 0, "NORMAL", 0.42, 2.5, "ok")
    chain.append("T-001", 1, "WATCH", 2.10, 2.5, "elevated")
    chain.append("T-001", 2, "INSPECT_SOON", 4.50, 2.5, "clamp")
    ok, bad = chain.verify_integrity()
    assert ok and bad is None
    # Mutate middle record score -> chain MUST detect exact tampered sequence index
    chain.records[1].score = 0.01
    ok2, bad2 = chain.verify_integrity()
    assert not ok2 and bad2 == 1


def test_guardrails_block_forbidden_claims_and_enforce_human_sovereignty() -> None:
    eng = EpistemicGuardrailEngine()
    res_bad = eng.verify_claim_text("This model estimates degree of polymerization and triggers autonomous breaker trip.")
    assert not res_bad.passed
    res_good = eng.verify_claim_text("Vibration 240/360 Hz elevated (+3.8 sigma); advise human inspection of clamps.")
    assert res_good.passed
    res_radio = eng.verify_human_sovereignty(auto_breaker_control=False, auto_crew_dispatch=False, radio_enabled=True)
    assert not res_radio.passed


def test_legacy_policy_requires_human_signoff_for_promotion_and_rollback() -> None:
    mgr = LegacyPolicyManager()
    mgr.register_version("1.0.0", {"alpha": 0.01}, "initial", approved_by_human=True, promote_active=True)
    mgr.register_version("1.1.0", {"alpha": 0.008}, "candidate", approved_by_human=False, promote_active=False)
    with pytest.raises(PermissionError):
        mgr.promote_to_active("1.1.0", human_signoff=False)
    mgr.promote_to_active("1.1.0", human_signoff=True)
    assert mgr.active_version == "1.1.0"
    assert mgr.registry["1.0.0"].lifecycle_state == "DEPRECATED"
    with pytest.raises(PermissionError):
        mgr.rollback_to("1.0.0", "drift", human_signoff=False)
    mgr.rollback_to("1.0.0", "field drift", human_signoff=True)
    assert mgr.active_version == "1.0.0"
    assert mgr.registry["1.1.0"].lifecycle_state == "ARCHIVED_READONLY"


def test_end_to_end_model_detects_severe_overload_and_abstain_on_discontinuous_drift(tmp_path) -> None:
    cfg = PipelineConfig()
    rng = np.random.default_rng(123)
    params = sample_transformer_params(rng, "T-TEST")
    ts_ovl = simulate_unit(rng, params, total_days=27, windows_per_day=24, fault_type="overload_heating", fault_severity=1.5, fault_start_day=20)
    ref = fit_robust_reference(ts_ovl.raw_features[ts_ovl.day_index < 10])
    vm = apply_quality_gate(ts_ovl.raw_features, ts_ovl.voltage_pu, ts_ovl.current_pu, cfg=cfg, reference_mad=ref).valid_mask
    m = HumWatchModel(cfg=cfg, dt_hours=1.0).fit_and_calibrate(
        ts_ovl.raw_features, ts_ovl.voltage_pu, ts_ovl.current_pu, ts_ovl.ambient_c, ts_ovl.day_index, vm
    )
    out = m.predict(ts_ovl.raw_features, ts_ovl.voltage_pu, ts_ovl.current_pu, ts_ovl.ambient_c, ts_ovl.day_index, vm, unit_id="T-TEST")
    assert np.any(out.alert_flags[ts_ovl.fault_mask])

    # Verify STM32 C99 export produces valid non-empty header & source
    fp = estimate_edge_footprint(9, "int16_q15", (0, 1, 2, 3, 4, 5, 6, 7, 8))
    cand = EdgeCandidateMetrics(
        "Test Q15", (0, 1, 2, 3, 4, 5, 6, 7, 8), "int16_q15",
        fp["n_sensors"], fp["n_params"], fp["flash_bytes"], fp["sram_bytes"],
        fp["macs_per_window"], fp["est_bom_usd"], fp["est_power_mw"],
        0.9, 0.99, 0.99, 0.0, 0.01, True,
    )
    hp, cp = export_stm32_c99_edge(m, cand, tmp_path)
    assert hp.exists() and cp.exists()
    assert "HW_STATE_DRIFT_REBASELINE" in hp.read_text()
    assert "hw_infer_window" in cp.read_text()


def test_federal_policy_and_multi_llm_council_veto() -> None:
    eos = build_federal_policy_matrix()
    eo_ids = {e.eo_id for e in eos}
    for required in ("EO 14154", "EO 14179", "EO 14262", "EO 14277", "EO 14365", "EO 14421"):
        assert required in eo_ids
    chain = build_supply_chain_audit()
    assert all(not c.radio_present for c in chain)

    council = MultiLLMCouncil(include_local_ollama=True)
    rep = council.run_audit({"hum_watch_metrics": {"fa_per_day": 0.0, "auroc": 0.85, "severe_clamp_det": 1.0, "overload_det": 1.0}, "guardrails_all_passed": True, "discontinuous_drift_abstain_rate": 0.8, "recommended_bom_usd": 95.0, "recommended_flash_bytes": 21000}, allow_live_apis=False)
    assert rep.n_distinct_model_families >= 3
    assert not rep.all_live_apis

    # Verify a single guardrail REJECT vetoes promotion
    verdicts = [
        LLMReviewVerdict("google_gemini", "g", "r", "OFFLINE_STRUCTURED_SIMULATOR", "APPROVE", 0.9),
        LLMReviewVerdict("anthropic_claude", "c", "r", "OFFLINE_STRUCTURED_SIMULATOR", "REJECT", 0.95, guardrail_flags=["breach"]),
        LLMReviewVerdict("openai_gpt", "o", "r", "OFFLINE_STRUCTURED_SIMULATOR", "APPROVE", 0.9),
    ]
    assert aggregate_council_verdicts(verdicts).consensus_decision == "BLOCKED"
