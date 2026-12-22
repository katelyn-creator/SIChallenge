"""Structured JSON review schemas and consensus engine for the Multi-LLM Council."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class LLMReviewVerdict:
    provider: str  # "google_gemini" | "anthropic_claude" | "openai_gpt" | "local_ollama"
    model_id: str
    role: str
    execution_mode: str  # "LIVE_API" | "OFFLINE_STRUCTURED_SIMULATOR"
    decision: str  # "APPROVE" | "APPROVE_WITH_NOTES" | "REJECT"
    confidence: float  # [0.0, 1.0]
    findings: List[str] = field(default_factory=list)
    recommended_actions: List[str] = field(default_factory=list)
    guardrail_flags: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CouncilConsensusReport:
    n_distinct_model_families: int
    verdicts: List[LLMReviewVerdict]
    consensus_decision: str  # "APPROVED" | "APPROVED_WITH_CONDITIONS" | "BLOCKED"
    agreement_ratio: float
    disagreements: List[str]
    all_live_apis: bool
    provenance_notice: str

    def to_dict(self) -> dict:
        return {
            "n_distinct_model_families": self.n_distinct_model_families,
            "consensus_decision": self.consensus_decision,
            "agreement_ratio": round(self.agreement_ratio, 4),
            "disagreements": self.disagreements,
            "all_live_apis": self.all_live_apis,
            "provenance_notice": self.provenance_notice,
            "verdicts": [v.to_dict() for v in self.verdicts],
        }


def aggregate_council_verdicts(verdicts: List[LLMReviewVerdict]) -> CouncilConsensusReport:
    """Deterministic majority + veto consensus (any REJECT with guardrail flag blocks promotion)."""
    families = {v.provider for v in verdicts}
    n_total = max(len(verdicts), 1)
    rejects = [v for v in verdicts if v.decision == "REJECT"]
    approves = [v for v in verdicts if v.decision in ("APPROVE", "APPROVE_WITH_NOTES")]

    disagreements: List[str] = []
    decisions_set = {v.decision for v in verdicts}
    if len(decisions_set) > 1:
        disagreements.append(
            "Cross-model decision variance observed: "
            + ", ".join(f"{v.provider}={v.decision}" for v in verdicts)
        )

    if rejects:
        consensus = "BLOCKED"
        agree = len(rejects) / n_total
    elif any(v.decision == "APPROVE_WITH_NOTES" for v in verdicts):
        consensus = "APPROVED_WITH_CONDITIONS"
        agree = len(approves) / n_total
    else:
        consensus = "APPROVED"
        agree = len(approves) / n_total

    all_live = all(v.execution_mode == "LIVE_API" for v in verdicts)
    notice = (
        "All verdicts obtained via live external LLM APIs."
        if all_live
        else (
            "PROVENANCE NOTICE: One or more API keys were absent; missing providers executed "
            "as deterministic OFFLINE_STRUCTURED_SIMULATOR checks computed directly from real "
            "simulation telemetry (NOT fabricated LLM responses). Export GEMINI_API_KEY, "
            "ANTHROPIC_API_KEY, and OPENAI_API_KEY (or start Ollama) for live multi-LLM inference."
        )
    )
    return CouncilConsensusReport(
        n_distinct_model_families=len(families),
        verdicts=verdicts,
        consensus_decision=consensus,
        agreement_ratio=agree,
        disagreements=disagreements,
        all_live_apis=all_live,
        provenance_notice=notice,
    )
