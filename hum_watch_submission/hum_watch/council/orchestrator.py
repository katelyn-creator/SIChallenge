"""Multi-LLM Council Orchestrator combining 4 distinct model families (3 cloud + 1 local)."""

from __future__ import annotations

from typing import Any, Dict, List

from .providers import ClaudeProvider, GeminiProvider, LocalOllamaProvider, OpenAIProvider
from .schemas import CouncilConsensusReport, LLMReviewVerdict, aggregate_council_verdicts


class MultiLLMCouncil:
    """Runs structured cross-model review across Gemini, Claude, OpenAI GPT, and Local Ollama."""

    def __init__(self, include_local_ollama: bool = True) -> None:
        self.providers = [
            GeminiProvider(),
            ClaudeProvider(),
            OpenAIProvider(),
        ]
        if include_local_ollama:
            self.providers.append(LocalOllamaProvider())

    def run_audit(self, audit_payload: Dict[str, Any], allow_live_apis: bool = True) -> CouncilConsensusReport:
        verdicts: List[LLMReviewVerdict] = []
        for provider in self.providers:
            verdicts.append(provider.review(audit_payload, allow_live=allow_live_apis))
        return aggregate_council_verdicts(verdicts)
