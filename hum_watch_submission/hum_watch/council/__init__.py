"""Offline Multi-LLM Audit & Red-Team Council (3+ distinct model families).

Architectural Separation Guarantee:
  - Deployed transformer MCU nodes remain 100% RADIO-LESS, ZERO-LLM, C99 only.
  - This council runs strictly OFFLINE during design, verification, policy auditing,
    and model compression before firmware is ever flashed onto an edge node.
"""

from .orchestrator import MultiLLMCouncil
from .schemas import CouncilConsensusReport, LLMReviewVerdict

__all__ = ["MultiLLMCouncil", "CouncilConsensusReport", "LLMReviewVerdict"]
