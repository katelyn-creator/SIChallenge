"""U.S. Federal Law, White House Executive Order & Rural Grid Alignment Module.

Maps Hum Watch's technical architecture to verified 2025-2026 U.S. Executive Orders
and federal energy resilience priorities while strictly respecting legal asset
boundaries (distribution <=34.5 kV vs. Bulk-Power LPTs >100 MVA / >=69 kV).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ExecutiveOrderAlignment:
    eo_id: str
    title: str
    signed_date: str
    federal_objective: str
    hum_watch_alignment: str
    boundary_disclaimer: str
    compliance_status: str  # "ALIGNED_BY_DESIGN" | "PARTIAL_PENDING_BENCH" | "CONTEXT_ONLY"


@dataclass(frozen=True)
class SupplyChainCheckItem:
    component: str
    radio_present: bool
    open_firmware_verifiable: bool
    covered_foreign_entity_flag: str  # "PENDING_RECEIPT_AUDIT" | "OPEN_DOMESTIC_SOURCING_AVAILABLE"
    est_cost_usd: float


def build_federal_policy_matrix() -> List[ExecutiveOrderAlignment]:
    """Verified 2025-2026 White House Executive Order alignment matrix."""
    return [
        ExecutiveOrderAlignment(
            eo_id="EO 14154",
            title="Unleashing American Energy",
            signed_date="2025-01-20",
            federal_objective="Strengthen domestic energy abundance, affordability, and reliable delivery across American communities.",
            hum_watch_alignment="Extends functional monitoring of legacy domestic distribution assets via <$100 non-invasive edge nodes with zero recurring cloud fees — protecting rural co-op ratepayers.",
            boundary_disclaimer="Does not claim generation expansion; focuses strictly on maintenance triage of existing <=34.5 kV distribution transformers.",
            compliance_status="ALIGNED_BY_DESIGN",
        ),
        ExecutiveOrderAlignment(
            eo_id="EO 14179",
            title="Removing Barriers to American Leadership in Artificial Intelligence",
            signed_date="2025-01-23",
            federal_objective="Advance U.S. AI competitiveness free from ideological bias or unnecessary regulatory drag.",
            hum_watch_alignment="Purely objective, physics-grounded mathematics (V^2, I^2R, Ledoit-Wolf, split-conformal quantiles). Zero ideological scoring; open reproducible Python + C99 codebase.",
            boundary_disclaimer="Simulation metrics explicitly labeled [CATEGORY A]; no unverified performance marketing.",
            compliance_status="ALIGNED_BY_DESIGN",
        ),
        ExecutiveOrderAlignment(
            eo_id="EO 14262",
            title="Strengthening the Reliability and Security of the United States Electric Grid",
            signed_date="2025-04-08",
            federal_objective="Safeguard grid reliability and reserve margins under rapidly rising AI data-center and manufacturing loads.",
            hum_watch_alignment="Directly supports last-mile operational resilience for ~900 rural electric cooperatives by prioritizing severe clamp looseness and overload heating while suppressing false alarms.",
            boundary_disclaimer="Distribution-level advisory triage only; complements (does not replace) bulk-power reserve margin analysis.",
            compliance_status="ALIGNED_BY_DESIGN",
        ),
        ExecutiveOrderAlignment(
            eo_id="EO 14277",
            title="Advancing Artificial Intelligence Education for American Youth",
            signed_date="2025-04-23",
            federal_objective="Prepare American students for technology leadership via the Presidential AI / Super Intelligence Challenge.",
            hum_watch_alignment="Student-authored, open, auditable physics-informed AI project featuring explicit failed-hypothesis retrospectives, Epistemic Charter, and safe <=24V AC Phase-II bench plan.",
            boundary_disclaimer="Note: Program transitioned to 'Presidential Super Intelligence (SI) Challenge' branding in late 2026.",
            compliance_status="ALIGNED_BY_DESIGN",
        ),
        ExecutiveOrderAlignment(
            eo_id="EO 14365",
            title="Ensuring a National Policy Framework for Artificial Intelligence",
            signed_date="2025-12-11",
            federal_objective="Prevent fragmented state-by-state AI patchworks that hinder national interoperability.",
            hum_watch_alignment="Publishes a single open, hardware-agnostic C99 & UTF-8 JSON diagnostic standard plus SHA-256 log schema compatible across rural cooperatives in all 50 states.",
            boundary_disclaimer="Informational technical standard proposal — no claim of federal rulemaking authority.",
            compliance_status="ALIGNED_BY_DESIGN",
        ),
        ExecutiveOrderAlignment(
            eo_id="EO 14421",
            title="Declaring a National Emergency to Secure the United States Bulk-Power System",
            signed_date="2026-08-26",
            federal_objective="Mitigate national security threats, remote-access backdoors, and foreign-controlled firmware in critical grid equipment including substation transformers.",
            hum_watch_alignment="Cybersecurity by physical absence: zero Wi-Fi/BLE/cellular/RF transceivers, auditable open-source C99 firmware, and offline SD-card SHA-256 logging prevent remote intrusion.",
            boundary_disclaimer="Legally applies to Bulk-Power System (>100 MVA, >=69 kV), NOT <=34.5 kV distribution assets; Hum Watch proactively mirrors its security principle at the distribution edge.",
            compliance_status="PARTIAL_PENDING_BENCH",
        ),
    ]


def build_supply_chain_audit() -> List[SupplyChainCheckItem]:
    """Component-level security & procurement provenance template ([CATEGORY D])."""
    return [
        SupplyChainCheckItem("STM32G474 Cortex-M4F MCU (ST, France/EU)", False, True, "OPEN_DOMESTIC_SOURCING_AVAILABLE", 14.50),
        SupplyChainCheckItem("3-Axis Industrial MEMS Accelerometer", False, True, "PENDING_RECEIPT_AUDIT", 9.20),
        SupplyChainCheckItem("MEMS Acoustic Microphone (No DSP Cloud)", False, True, "PENDING_RECEIPT_AUDIT", 3.80),
        SupplyChainCheckItem("NTC Thermistor / RTD + Ambient Sensor", False, True, "OPEN_DOMESTIC_SOURCING_AVAILABLE", 4.50),
        SupplyChainCheckItem("Split-Core Current Transformer (CT)", False, True, "PENDING_RECEIPT_AUDIT", 14.00),
        SupplyChainCheckItem("Industrial Micro-SD Card + Socket", False, True, "PENDING_RECEIPT_AUDIT", 8.50),
        SupplyChainCheckItem("Monochrome OLED + LEDs + IP66 Box", False, True, "PENDING_RECEIPT_AUDIT", 24.00),
        SupplyChainCheckItem("Power Conditioning + Fuse + Mag Mount", False, True, "OPEN_DOMESTIC_SOURCING_AVAILABLE", 16.50),
    ]


def export_policy_report_dict() -> Dict[str, object]:
    matrix = build_federal_policy_matrix()
    chain = build_supply_chain_audit()
    return {
        "legal_asset_scope": "Low/medium-voltage distribution transformers (<=34.5 kV primary, <=600 V secondary, <=5,000 kVA). Excludes bulk-power LPTs.",
        "air_gapped_zero_radio_compliant": all(not x.radio_present for x in chain),
        "estimated_bom_usd": round(sum(x.est_cost_usd for x in chain), 2),
        "bom_evidence_status": "CATEGORY_D_PENDING_PROCUREMENT_RECEIPTS",
        "executive_orders": [asdict(e) for e in matrix],
        "supply_chain_audit": [asdict(c) for c in chain],
        "program_note": "Submitted for Presidential AI Challenge 2026-27 (rebranded in late 2026 as Presidential Super Intelligence / SI Challenge).",
    }
