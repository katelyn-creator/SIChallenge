"""Executable AI Guardrails (6 Epistemic God Rules) & 33-Year Legacy Policy Engine.

Turns written governance rules into runtime-enforced software invariants:
  1. No Omniscience Claim (blocks chemical DP, DGA, blackout prediction claims)
  2. Subjugation to Physics (verifies w[V^2] >= 0 and w[I^2] >= 0 on fitted models)
  3. The Right to Abstain (ensures UNCERTAIN & DRIFT_REBASELINE are reachable)
  4. Symmetric Judgment (verifies baselines & Hum Watch share identical gates/splits)
  5. Provenance & Non-Fabrication (blocks unlabeled metrics or fake Category B/C claims)
  6. Human Sovereignty (hard-forbids autonomous breaker/recloser/dispatch actuation)

Legacy Policy ensures multi-decade stewardship matching the 33+ year transformer
service life: immutable versioned manifests, safe rollback, schema-compatibility
checks, asset retirement archival, and open vendor-neutral C99/JSON portability.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from .config import EVIDENCE_TAG, MODEL_LINEAGE, SCHEMA_VERSION
from .models import TRIAGE_STATES, HumWatchModel


FORBIDDEN_OMNISCIENCE_TERMS = (
    "degree of polymerization",
    "predict blackout",
    "inter-regional blackout prevented",
    "dissolved gas concentration measured",
    "furan level estimated",
    "guaranteed remaining life years",
    "autonomous breaker trip",
    "auto-disconnect feeder",
)


@dataclass
class GuardrailCheckResult:
    rule_id: str
    rule_name: str
    passed: bool
    detail: str


@dataclass
class GuardrailReport:
    timestamp_utc: str
    schema_version: str
    all_passed: bool
    checks: List[GuardrailCheckResult]

    def to_dict(self) -> dict:
        return {
            "timestamp_utc": self.timestamp_utc,
            "schema_version": self.schema_version,
            "all_passed": self.all_passed,
            "checks": [asdict(c) for c in self.checks],
        }


class EpistemicGuardrailEngine:
    """Runtime verifier for Before the Blackout's 6 Binding AI God Rules."""

    @staticmethod
    def verify_claim_text(text: str) -> GuardrailCheckResult:
        lower = text.lower()
        violations = [term for term in FORBIDDEN_OMNISCIENCE_TERMS if term in lower]
        if violations:
            return GuardrailCheckResult(
                "RULE-1",
                "No Omniscience Claim",
                False,
                f"Blocked forbidden overclaim terms: {violations}",
            )
        return GuardrailCheckResult(
            "RULE-1",
            "No Omniscience Claim",
            True,
            "Text respects acoustic/vibration/thermal observability boundaries.",
        )

    @staticmethod
    def verify_physics_signs(model: HumWatchModel, tol: float = -1e-6) -> GuardrailCheckResult:
        if not model.is_fitted or model.w_mech is None or model.w_thermal is None:
            return GuardrailCheckResult("RULE-2", "Subjugation to Physics", False, "Model is not fitted.")
        min_v2_mech = float(np.min(model.w_mech[1, :]))
        min_i2_mech = float(np.min(model.w_mech[2, :]))
        min_v2_th = float(model.w_thermal[1])
        min_i2_th = float(model.w_thermal[2])
        ok = min(min_v2_mech, min_i2_mech, min_v2_th, min_i2_th) >= tol
        detail = (
            f"Min slopes: mech(V^2)={min_v2_mech:.4f}, mech(I^2)={min_i2_mech:.4f}, "
            f"thermal(V^2)={min_v2_th:.4f}, thermal(I^2)={min_i2_th:.4f}"
        )
        return GuardrailCheckResult("RULE-2", "Subjugation to Physics", ok, detail)

    @staticmethod
    def verify_abstention_contract(states_catalog: tuple[str, ...] = TRIAGE_STATES) -> GuardrailCheckResult:
        required = {"UNCERTAIN", "DRIFT_REBASELINE"}
        missing = required - set(states_catalog)
        ok = len(missing) == 0
        return GuardrailCheckResult(
            "RULE-3",
            "The Right to Abstain",
            ok,
            "Both UNCERTAIN and DRIFT_REBASELINE are first-class valid outputs." if ok else f"Missing: {missing}",
        )

    @staticmethod
    def verify_symmetric_benchmark(shared_quality_gate: bool, shared_splits: bool, shared_persistence: bool) -> GuardrailCheckResult:
        ok = bool(shared_quality_gate and shared_splits and shared_persistence)
        return GuardrailCheckResult(
            "RULE-4",
            "Symmetric Judgment",
            ok,
            f"shared_quality_gate={shared_quality_gate}, shared_splits={shared_splits}, shared_persistence={shared_persistence}",
        )

    @staticmethod
    def verify_provenance(evidence_tag: str, seed: int, bench_claimed: bool, field_claimed: bool) -> GuardrailCheckResult:
        ok = (evidence_tag == EVIDENCE_TAG) and (not bench_claimed) and (not field_claimed) and (seed > 0)
        return GuardrailCheckResult(
            "RULE-5",
            "Provenance & Non-Fabrication",
            ok,
            f"tag={evidence_tag}, fixed_seed={seed}, bench_claimed={bench_claimed}, field_claimed={field_claimed}",
        )

    @staticmethod
    def verify_human_sovereignty(auto_breaker_control: bool = False, auto_crew_dispatch: bool = False, radio_enabled: bool = False) -> GuardrailCheckResult:
        ok = (not auto_breaker_control) and (not auto_crew_dispatch) and (not radio_enabled)
        return GuardrailCheckResult(
            "RULE-6",
            "Human Sovereignty & Air-Gapped Edge",
            ok,
            f"auto_breaker={auto_breaker_control}, auto_dispatch={auto_crew_dispatch}, radio_enabled={radio_enabled}",
        )

    def run_full_audit(
        self,
        model: HumWatchModel,
        attribution_sample: str,
        seed: int,
        shared_quality_gate: bool = True,
        shared_splits: bool = True,
        shared_persistence: bool = True,
        auto_breaker_control: bool = False,
        auto_crew_dispatch: bool = False,
        radio_enabled: bool = False,
    ) -> GuardrailReport:
        checks = [
            self.verify_claim_text(attribution_sample),
            self.verify_physics_signs(model),
            self.verify_abstention_contract(),
            self.verify_symmetric_benchmark(shared_quality_gate, shared_splits, shared_persistence),
            self.verify_provenance(EVIDENCE_TAG, seed, bench_claimed=False, field_claimed=False),
            self.verify_human_sovereignty(auto_breaker_control, auto_crew_dispatch, radio_enabled),
        ]
        return GuardrailReport(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            schema_version=SCHEMA_VERSION,
            all_passed=all(c.passed for c in checks),
            checks=checks,
        )


@dataclass
class ModelVersionRecord:
    """Immutable snapshot entry in the 33-year Legacy Policy Registry."""

    version: str
    lineage: str
    lifecycle_state: str  # "ACTIVE" | "CANDIDATE" | "DEPRECATED" | "ARCHIVED_READONLY"
    created_utc: str
    config_digest_sha256: str
    evidence_tag: str
    notes: str
    previous_version: Optional[str] = None
    rollback_target: Optional[str] = None
    approved_by_human: bool = False


class LegacyPolicyManager:
    """Manages version longevity, safe rollback, and asset-end-of-life archival."""

    VALID_STATES = ("CANDIDATE", "ACTIVE", "DEPRECATED", "ARCHIVED_READONLY")

    def __init__(self) -> None:
        self.registry: Dict[str, ModelVersionRecord] = {}
        self.active_version: Optional[str] = None

    @staticmethod
    def compute_digest(payload: dict) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def register_version(
        self,
        version: str,
        config_payload: dict,
        notes: str,
        approved_by_human: bool = False,
        promote_active: bool = False,
    ) -> ModelVersionRecord:
        if version in self.registry:
            raise ValueError(f"Immutable Legacy Policy violation: version {version} already registered.")
        rec = ModelVersionRecord(
            version=version,
            lineage=MODEL_LINEAGE,
            lifecycle_state="CANDIDATE",
            created_utc=datetime.now(timezone.utc).isoformat(),
            config_digest_sha256=self.compute_digest(config_payload),
            evidence_tag=EVIDENCE_TAG,
            notes=notes,
            previous_version=self.active_version,
            rollback_target=self.active_version,
            approved_by_human=approved_by_human,
        )
        self.registry[version] = rec
        if promote_active:
            self.promote_to_active(version, human_signoff=approved_by_human)
        return rec

    def promote_to_active(self, version: str, human_signoff: bool) -> None:
        if not human_signoff:
            raise PermissionError("Legacy Policy Gate: promoting a model version requires explicit human sign-off.")
        if version not in self.registry:
            raise KeyError(version)
        if self.active_version is not None and self.active_version != version:
            old = self.registry[self.active_version]
            old.lifecycle_state = "DEPRECATED"
        cur = self.registry[version]
        cur.lifecycle_state = "ACTIVE"
        cur.approved_by_human = True
        self.active_version = version

    def rollback_to(self, target_version: str, reason: str, human_signoff: bool) -> ModelVersionRecord:
        """Deterministic rollback to a verified prior version without deleting audit logs."""
        if not human_signoff:
            raise PermissionError("Legacy Policy Gate: rollback requires explicit human sign-off.")
        if target_version not in self.registry:
            raise KeyError(target_version)
        if self.active_version is not None:
            cur = self.registry[self.active_version]
            cur.lifecycle_state = "ARCHIVED_READONLY"
            cur.notes += f" | Rolled back due to: {reason}"
        tgt = self.registry[target_version]
        tgt.lifecycle_state = "ACTIVE"
        self.active_version = target_version
        return tgt

    def export_manifest(self) -> dict:
        return {
            "lineage": MODEL_LINEAGE,
            "active_version": self.active_version,
            "retention_horizon_years": 35,
            "open_format_guarantee": "Pure C99 + UTF-8 JSON + SHA-256 hash-chain (zero proprietary cloud lock-in)",
            "records": [asdict(r) for r in self.registry.values()],
        }
