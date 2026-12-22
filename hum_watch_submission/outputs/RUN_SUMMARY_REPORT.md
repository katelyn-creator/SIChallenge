# Hum Watch — Automated End-to-End Simulation Summary

> **Evidence Notice (`CATEGORY_A_SIMULATION_ONLY`):** Every quantitative metric below originates strictly from deterministic, fixed-seed computer simulation (seed `20261221`). Zero physical bench or utility field measurements are claimed.

- **Runtime:** `20.8 s` (wall-clock budget ceiling: `24.0 h`)
- **Autonomously Selected Model:** `Hum Watch RL-Opt (Conformal)`
- **AI Guardrails (6 Epistemic God Rules):** `all_passed = True`
- **SHA-256 Micro-SD Audit Chain Verified:** `True` (`54` records)
- **Multi-LLM Council Consensus:** `APPROVED_WITH_CONDITIONS` (4 families, `all_live_apis=False`)

## 1. Symmetric Benchmark (40 Fleets, Heavy-Load Healthy Eval)

| Model | FA / Healthy Day | 95% Fleet CI | AUROC | Severe Fault Det. |
|---|---:|---:|---:|---:|
| Fixed 3σ (Raw, Unfiltered) | 0.5892 | [0.5458, 0.6350] | 0.9112 | 1.0000 |
| Fixed 3σ (Quality-Gated) | 0.6100 | [0.5667, 0.6559] | 0.9885 | 1.0000 |
| Pooled Ridge (Quality-Gated) | 0.0717 | [0.0533, 0.0900] | 0.9895 | 0.9950 |
| Hum Watch Default (Conformal) | 0.0208 | [0.0108, 0.0308] | 0.9995 | 0.9650 |
| Hum Watch RL-Opt (Conformal) | 0.0192 | [0.0100, 0.0292] | 0.9994 | 0.9650 |

## 2. Fault Severity Sweep (Selected Model)

| Fault Mode | Severity 0.5 | Severity 1.0 | Severity 2.0 |
|---|---:|---:|---:|
| Clamp Looseness | 0.25 | 0.95 | 1.00 |
| Mount Looseness | 0.25 | 0.95 | 0.97 |
| Overload Heating | 0.97 | 1.00 | 1.00 |

## 3. Sensor Ablation (20 Fleets)

| Configuration | Clamp Det. | Overload Det. | FA / Day |
|---|---:|---:|---:|
| Accelerometer Only | 0.93 | 0.00 | 0.0000 |
| Temperature Only | 0.28 | 1.00 | 0.0583 |
| Microphone Only | 0.93 | 0.00 | 0.0000 |
| Full Hum Watch Fusion | 0.95 | 1.00 | 0.0083 |

## 4. Drift Stress Test & Adaptive Buffer Corruption Verification

| Regime | Static Coverage | Static FA/day | Hum Watch Coverage | Hum Watch FA/day | Abstain Rate |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.981 | 0.000 | 0.985 | 0.000 | 0.000 |
| Slow | 0.266 | 0.743 | 0.425 | 0.593 | 0.000 |
| Discontinuous | 0.212 | 0.905 | 0.154 | 0.018 | 0.977 |

- **Un-gated Rolling Buffer Late Detection (Buffer Corruption):** `0.00` vs. **Hum Watch Gated:** `0.95`

## 5. Edge Model Compression & STM32 C99 Export

**Recommended Edge Model:** `Minimal-3ch (Vib240/360+dT, Q15)` (Flash: `19458 B`, SRAM: `3168 B`, Est. BOM: `$91.20` USD `[CATEGORY D]`)

| Candidate | Quant | Sensors | Flash (B) | SRAM (B) | Est BOM ($) | AUROC | Sev Det | Ovl Det | FA/d | Pareto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Full-9ch (Float32) | float32 | 3 | 25172 | 6720 | $95.00 | 1.000 | 0.97 | 1.00 | 0.0042 | no |
| Full-9ch (Int16 Q15) | int16_q15 | 3 | 19586 | 6432 | $95.00 | 1.000 | 0.97 | 1.00 | 0.0042 | no |
| Full-9ch (Int8 Q7) | int8_q7 | 3 | 17993 | 6288 | $95.00 | 1.000 | 0.97 | 0.88 | 0.0958 | YES |
| Pruned-5ch (Vib240-480+Mic360+dT, Q15) | int16_q15 | 3 | 19494 | 6304 | $95.00 | 1.000 | 0.97 | 1.00 | 0.0042 | no |
| No-Mic-5ch (Vib+dT, Q15) | int16_q15 | 2 | 19506 | 3232 | $91.20 | 1.000 | 1.00 | 1.00 | 0.0042 | no |
| Minimal-3ch (Vib240/360+dT, Q15) | int16_q15 | 2 | 19458 | 3168 | $91.20 | 1.000 | 1.00 | 1.00 | 0.0042 | YES |

## 6. Sample Plain-Language Attribution Output

```
[INSPECT_SOON] T-000: Vib 120 Hz (+5.3s), 240 Hz (+8.1s), 360 Hz (+6.9s), 480 Hz (+4.4s); Mic 120 Hz (+6.0s), 240 Hz (+8.6s), 360 Hz (+9.6s), 480 Hz (+4.3s); Thermal DeltaT (+2.6s vs I^2R). Action: Check core clamps & tie-bolts.
```

## 7. Multi-LLM Council Verdicts

> PROVENANCE NOTICE: One or more API keys were absent; missing providers executed as deterministic OFFLINE_STRUCTURED_SIMULATOR checks computed directly from real simulation telemetry (NOT fabricated LLM responses). Export GEMINI_API_KEY, ANTHROPIC_API_KEY, and OPENAI_API_KEY (or start Ollama) for live multi-LLM inference.

| Provider | Model | Role | Mode | Decision |
|---|---|---|---|---|
| google_gemini | `gemini-2.5-pro` | Physics & Statistical Rigor Architect | `OFFLINE_STRUCTURED_SIMULATOR` | **APPROVE_WITH_NOTES** |
| anthropic_claude | `claude-sonnet-4-20250514` | Epistemic Guardrail & Adversarial Red-Team Auditor | `OFFLINE_STRUCTURED_SIMULATOR` | **APPROVE_WITH_NOTES** |
| openai_gpt | `gpt-4.1` | Federal EO Policy, Legacy Governance & Co-op Operations Reviewer | `OFFLINE_STRUCTURED_SIMULATOR` | **APPROVE_WITH_NOTES** |
| local_ollama | `llama3.1:8b` | Air-Gapped Zero-Egress Edge Security Verifier | `OFFLINE_STRUCTURED_SIMULATOR` | **APPROVE** |
