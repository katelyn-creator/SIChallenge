"""Central immutable configuration for the Hum Watch physics, triage, and governance stack.

Every threshold and constant is explicitly documented and versioned to uphold
Epistemic Charter Rule #5 (Provenance & Non-Fabrication) and Legacy Policy
auditability requirements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


SCHEMA_VERSION = "2.1.0-physics-rl"
MODEL_LINEAGE = "hum-watch-piml-conformal"
EVIDENCE_TAG = "CATEGORY_A_SIMULATION_ONLY"


@dataclass(frozen=True)
class PhysicsConstants:
    """Physical constants for <=34.5 kV, <=5,000 kVA distribution transformers."""

    line_freq_hz: float = 60.0
    harmonics_hz: Tuple[int, ...] = (120, 240, 360, 480)
    copper_temp_coeff_per_c: float = 0.00393  # IEEE C57.91 copper resistance coeff
    ref_winding_temp_c: float = 20.0
    oil_exp_n: float = 0.8  # IEEE C57.91 natural convection ONAN exponent
    thermal_cutoff_c: float = 65.0  # Phase-II bench safety shutoff limit
    accel_sample_rate_hz: int = 1000
    audio_sample_rate_hz: int = 8000
    window_minutes: int = 10
    windows_per_day: int = 144  # 24 * 60 / 10
    # Nominal asset boundary (not bulk-power LPT)
    max_primary_kv: float = 34.5
    max_secondary_v: float = 600.0
    max_rated_kva: float = 5000.0


@dataclass(frozen=True)
class PipelineConfig:
    """Default 10-stage Hum Watch hyperparameters."""

    # Strict temporal isolation (zero future leakage)
    train_days: int = 10
    cal_days: int = 4
    healthy_eval_days: int = 6
    fault_eval_days: int = 7
    # Stage 4: Physics-informed constrained ridge regularization
    ridge_lambda: float = 1e-2
    # Stage 5: Ledoit-Wolf shrinkage covariance bounds
    min_cov_diag: float = 1e-3
    # Stage 6: Cross-sensor fusion weights (vib_120..480, audio_120..480, thermal)
    weight_vibration: float = 0.50
    weight_acoustic: float = 0.28
    weight_thermal: float = 0.22
    # Require concordant vib+acoustic energy for mechanical fault boost
    concordance_bonus: float = 0.35
    # Stage 7: Split-conformal target miscoverage (finite-sample exact)
    alpha: float = 0.01
    # Stage 8: Temporal persistence hysteresis (k of m 10-min windows)
    persistence_k: int = 6
    persistence_m: int = 8
    # Stage 2: Quality gate bounds
    clip_vib_g: float = 12.0
    clip_audio_db: float = 115.0
    max_transient_spike_ratio: float = 4.5
    min_valid_fraction: float = 0.70
    # Gated recalibration & epistemic abstention
    drift_gate_quantile: float = 0.90
    rebaseline_consec_days: int = 2
    drift_jump_threshold_sigma: float = 2.75
    watch_ratio: float = 0.80
    uncertain_missing_frac: float = 0.35
    # Feature channels (order matters for C99 export)
    feature_names: Tuple[str, ...] = (
        "vib_120",
        "vib_240",
        "vib_360",
        "vib_480",
        "mic_120",
        "mic_240",
        "mic_360",
        "mic_480",
        "delta_t",
    )


@dataclass(frozen=True)
class HardwareBudget:
    """Target radio-less ARM Cortex-M4/M7 edge hardware constraints."""

    mcu_name: str = "STM32G474RET6 (ARM Cortex-M4F, 170 MHz, radio-less)"
    max_flash_bytes: int = 512 * 1024
    max_sram_bytes: int = 128 * 1024
    max_bom_usd: float = 100.0
    # Conservative component estimates — NOT procurement receipts ([CATEGORY D])
    estimated_bom_breakdown_usd: Tuple[Tuple[str, float], ...] = (
        ("STM32G474 Cortex-M4F MCU board (no RF)", 14.50),
        ("3-axis digital MEMS accelerometer (>=1 kHz)", 9.20),
        ("I2S/analog MEMS microphone (20 Hz-4 kHz)", 3.80),
        ("Tank thermistor + ambient temp sensor", 4.50),
        ("Split-core CT load proxy + burden circuit", 14.00),
        ("Industrial micro-SD slot + 8GB card", 8.50),
        ("Monochrome OLED + LEDs + harness + IP66 box", 24.00),
        ("Power conditioning + fuse + magnetic mount", 16.50),
    )

    @property
    def estimated_total_bom_usd(self) -> float:
        return sum(price for _, price in self.estimated_bom_breakdown_usd)


@dataclass(frozen=True)
class SimulationConfig:
    """Deterministic simulation configuration (reproducible fixed seeds)."""

    master_seed: int = 20261221
    num_fleets: int = 40
    units_per_fleet: int = 5
    ablation_fleets: int = 20
    drift_units: int = 100
    bootstrap_iters: int = 1000
    # Fast resolution option: 24 windows/day preserves full diurnal physics & thermal ODE
    # while running 40 fleets + RL + optimization in <30 seconds on CPU; 144 supported too.
    sim_windows_per_day: int = 24
    # Wall-clock runtime ceiling (user requested < 24 hours; actual run < 60 seconds)
    max_runtime_seconds: float = 24.0 * 3600.0
    fault_modes: Tuple[str, ...] = (
        "clamp_looseness",
        "mount_looseness",
        "overload_heating",
    )
    severity_levels: Tuple[float, ...] = (0.5, 1.0, 2.0)


@dataclass
class EvidenceLedger:
    """Machine-readable scientific provenance ledger attached to every output."""

    simulation_only: list[str] = field(default_factory=lambda: [
        "All quantitative fleet metrics (FA/day, AUROC, detection rates, drift coverage).",
        "Coupled magnetostriction + Lorentz + IEEE C57.91-inspired thermal ODE waveforms.",
        "Physics-informed RL policy tuning and Q15 quantization error analysis.",
        "Rural cooperative truck-roll dispatch efficiency projection.",
    ])
    physical_bench: list[str] = field(default_factory=lambda: [
        "NONE COMPLETED TO DATE — zero physical accelerometer or bench measurements claimed.",
    ])
    external_utility_field: list[str] = field(default_factory=lambda: [
        "NONE — zero utility pilots or energized field deployments conducted.",
    ])
    unverified_engineering: list[str] = field(default_factory=lambda: [
        "BOM <$100 USD target pending physical procurement receipts.",
        "SHA-256 micro-SD hash-chain firmware tested in Python simulator only (unflashed on MCU).",
        "GRID20/20 patents US 12,019,125 and US 10,209,288 detailed claim boundary review pending.",
        "Live 3-LLM API execution requires user-supplied API keys; offline runs use deterministic mock council.",
    ])
