# Multi-LLM Audit Council Architecture (3+ Distinct Model Families)

## Critical Architectural Principle: Separation of Concerns

Hum Watch enforces an absolute boundary between **design-time AI auditing** and **field-deployed edge inference**:

- **Deployed Transformer Node (Field):** **ZERO LLMs. ZERO radios. ZERO cloud dependencies.** Executes pure, deterministic C99 math (`exported_edge/hum_watch_edge.c`) on a radio-less STM32 Cortex-M4F microcontroller.
- **Offline Design-Time Audit Council (Lab):** Combines **four distinct LLM families** (3 commercial cloud APIs + 1 air-gapped local open-weights option) to cross-examine physics assumptions, guardrail invariants, policy alignment, and edge optimization *before* a human engineer approves any firmware build.

| Provider Adapter | Default Model ID | Assigned Audit Role | Environment Variable |
|---|---|---|---|
| **Google Gemini** (`GeminiProvider`) | `gemini-2.5-pro` | Physics & Statistical Rigor Architect | `GEMINI_API_KEY` |
| **Anthropic Claude** (`ClaudeProvider`) | `claude-sonnet-4-20250514` | Epistemic Guardrail & Adversarial Red-Team Auditor | `ANTHROPIC_API_KEY` |
| **OpenAI GPT** (`OpenAIProvider`) | `gpt-4.1` | Federal EO Policy, Legacy Governance & Co-op Ops Reviewer | `OPENAI_API_KEY` |
| **Local Ollama** (`LocalOllamaProvider`) | `llama3.1:8b` | Air-Gapped Zero-Egress Edge Security Verifier | `OLLAMA_HOST` (e.g. `http://localhost:11434`) |

## Consensus & Veto Logic

Implemented in `hum_watch/council/schemas.py`:
- Every adapter returns a strict structured `LLMReviewVerdict` JSON schema (`decision`, `confidence`, `findings`, `recommended_actions`, `guardrail_flags`).
- **Any single `REJECT` verdict blocks release promotion** (`consensus_decision = "BLOCKED"`), giving the adversarial red-team auditor unilateral safety veto power.
- Cross-model disagreements are explicitly recorded inside `outputs/simulation_results.json`.

## Strict Non-Fabrication Guarantee (Epistemic Charter Rule #5)

Zero fake API outputs are ever generated. When a provider's API key is absent (for example, in an offline judge environment), the adapter executes a transparent deterministic rule auditor inspecting the **actual simulation telemetry** and stamps its verdict:

```
execution_mode = "OFFLINE_STRUCTURED_SIMULATOR"
```

When live API keys are exported in the shell:

```bash
export GEMINI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export OPENAI_API_KEY="..."
# Optional air-gapped DOE/federal lab mode:
export OLLAMA_HOST="http://localhost:11434"

python run_all.py
```

The adapters automatically invoke live HTTPS REST calls (zero third-party SDK dependencies; pure Python `urllib.request`) and stamp verdicts `"LIVE_API"`.
