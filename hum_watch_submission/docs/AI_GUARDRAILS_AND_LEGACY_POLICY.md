# Hum Watch: AI Guardrails & 33-Year Legacy Policy

**Project Lineage:** `hum-watch-piml-conformal` | **Schema Version:** `2.1.0-physics-rl`  
**Team:** Before the Blackout | **Evidence Notice:** Quantitative simulation metrics are strictly `[CATEGORY A: SIMULATION ONLY]`.

---

## Part I: Binding AI Guardrails (6 Epistemic God Rules)

Unlike aspirational ethics checklists, Hum Watch enforces all six rules **in executable Python code** (`hum_watch/guardrails.py`) before any model candidate may be registered, exported to C99, or included in a submission report.

| Rule ID | Name | Software Enforcement Mechanism | Failure Consequence |
|---|---|---|---|
| **RULE-1** | **No Omniscience Claim** | `verify_claim_text()` scans outputs/attributions for forbidden overclaims (`degree of polymerization`, `predict blackout`, `furan level estimated`, `guaranteed remaining life years`, `autonomous breaker trip`, etc.). | Build & audit gate returns `passed=False`; Multi-LLM Council vetoes release. |
| **RULE-2** | **Subjugation to Physics** | Stage 4 uses L-BFGS-B constrained Ridge enforcing $w_{V^2} \ge 0$ and $w_{I^2} \ge 0$ across mechanical and IEEE C57.91-inspired RC thermal regressions. `verify_physics_signs()` audits every fitted tensor. | Rejects model if any excitation slope violates conservation/monotonicity. |
| **RULE-3** | **The Right to Abstain** | `TRIAGE_STATES` and C99 enum `hw_triage_state_t` elevate `HW_STATE_UNCERTAIN` and `HW_STATE_DRIFT_REBASELINE` as first-class valid outputs checked *before* scoring. | Cannot compile or promote an edge model without reachable abstention lanes. |
| **RULE-4** | **Symmetric Judgment** | `run_symmetric_fleet_benchmark()` passes identical leak-free quality-gate masks, temporal splits (Days 1–10 train, 11–14 cal, 15–20 healthy eval, 21–27 fault eval), and 6-of-8 persistence to every gated baseline. | Flags any unfair comparison asymmetry directly in `simulation_results.json`. |
| **RULE-5** | **Provenance & Non-Fabrication** | Fixed deterministic master seed (`20261221`), explicit `[CATEGORY A/B/C/D]` ledger attached to every output, and `OFFLINE_STRUCTURED_SIMULATOR` vs `LIVE_API` mode tags on Multi-LLM verdicts. | Blocks unlabeled or falsely attributed metrics. |
| **RULE-6** | **Human Sovereignty & Air-Gapped Edge** | Exported C99 firmware contains **zero** Wi-Fi, Bluetooth, cellular, RF, or relay-actuation interfaces. Advisory OLED/LED output only. | Any `auto_breaker_control`, `auto_crew_dispatch`, or `radio_enabled` flag fails gate. |

---

## Part II: Operational Drift & Safety Guardrails

1. **Anti-Buffer-Corruption Gating:** Adaptive rolling baselines are **frozen** whenever daily median nonconformity scores rise near the conformal threshold ($S_{\text{med}} > 0.92\,\hat{q}$) or show asymmetric harmonic shifts. This prevents persistent faults from silently poisoning the "normal" reference.
2. **Discontinuous Shift Fallback:** When daily sensor residuals jump bidirectionally (violating exchangeability), Hum Watch halts alert generation and emits `DRIFT_REBASELINE` (`RE-BASELINE REQUIRED`) rather than flooding utility crews with uncalibrated alarms.
3. **Phase-II Physical Bench Limits (≤24 V AC):** Future student hardware testing is hard-capped at `<= 24 V AC` current-limited supply, quick-blow fuses, emergency physical cutoff switch, `65 °C` thermal cutoff, Lexan containment shroud, and adult Team Leader supervision. No energized mains (`120/240 V`) or utility distribution (`>1 kV`) lines permitted.
4. **Tamper-Evident Micro-SD Audit Chain:** Every logged triage state is linked through a forward **SHA-256 hash chain** (`TamperEvidentAuditChain`), enabling instant detection of deleted or altered records during post-incident review. *(Verified in Python; firmware flashing pending Phase-II bench).*

---

## Part III: 33-Year Asset-Lifecycle Legacy Policy

Distribution transformers remain in service **33+ years**—far longer than typical cloud startups, AI SaaS vendors, or proprietary telemetry formats. Hum Watch therefore binds itself to an explicit **Legacy Policy** implemented in `LegacyPolicyManager`:

### 1. Zero Vendor Lock-In & Open Format Guarantee
- Edge runtime exported in **pure, zero-dependency C99** (`exported_edge/hum_watch_edge.h` / `.c`).
- All configuration manifests, simulation ledgers, and audit chains use **plain UTF-8 JSON** with standard **SHA-256** cryptographic digests (FIPS 180-4).
- No proprietary cloud API, closed firmware blob, or cellular carrier subscription may ever be required to read historical logs or inspect a node.

### 2. Immutable Version Lineage & Lifecycle States
Every deployed or simulated model version progresses through strictly one-way immutable states:
- `CANDIDATE` → Requires automated guardrail pass **and** explicit human sign-off (`approved_by_human=True`) to promote.
- `ACTIVE` → Currently authorized advisory configuration.
- `DEPRECATED` → Superseded cleanly; preserved verbatim with SHA-256 digest and timestamp for reproducibility.
- `ARCHIVED_READONLY` → Rolled back or retired; **never deleted**, retaining failure-mode notes for institutional memory.

### 3. Deterministic Rollback Protocol
If a promoted version exhibits unexpected drift, false alarms, or sensor incompatibility on a utility bench or yard-stock trial:
1. Automated software **cannot** silently downgrade or patch a unit.
2. A qualified human engineer executes `rollback_to(target_version, reason, human_signoff=True)`.
3. The retired version transitions to `ARCHIVED_READONLY` with its rollback reason permanently appended.
4. All prior micro-SD SHA-256 audit records remain verifiable under the historical genesis seed.

### 4. Asset Decommissioning & Retirement Archival
When an aging distribution transformer reaches end-of-life or is swapped out:
- Its anonymous **physics slope vector** ($w_1, w_2, \alpha$) may optionally be contributed to the cooperative's offline "Sneakernet" prior pool (zero customer load curves, timestamps, or GPS tags).
- Hardware enclosure and magnetic mount are non-invasively recovered, wiped, re-flashed with verified C99 firmware, and re-commissioned on the replacement asset.
- Historical SHA-256 logs are archived offline for utility maintenance record retention (minimum 35-year schema readability target).

### 5. Public Accountability & Sunset Review
- Every annual review evaluates whether the deployed physics model remains valid under evolving loads (e.g., EV charging, heat pumps, rural data-center spurs).
- If a model fails to meet calibrated coverage bounds on a physical bench/field cohort, it must be sunsetted cleanly—never patched by weakening Rule #2 (Physics) or Rule #3 (Abstention).
