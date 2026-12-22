"""Publication-Grade Matplotlib Figure Generator (8 crisp PNGs).

Every quantitative chart carries an explicit [CATEGORY A: SIMULATION ONLY] subtitle
to maintain complete scientific transparency and Epistemic Charter Rule #5 compliance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .optimizer import EdgeCandidateMetrics
from .physics import UnitTimeSeries
from .rl_agent import RLIterationLog


# Cohesive publication palette (colorblind-safe inspired by Okabe-Ito + Google palette)
NAVY = "#0F2942"
BLUE = "#1A73E8"
TEAL = "#00897B"
AMBER = "#E37400"
RED = "#C5221F"
PURPLE = "#7B1FA2"
SLATE = "#5F6368"
LIGHT_BG = "#F8FAFC"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def plot_01_architecture_pipeline(out_path: Path) -> Path:
    """Clean architecture diagram: Radio-less 10-stage Edge MCU + Offline 3+ LLM Audit Council."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(7.0, 6.75, "HUM WATCH: Air-Gapped Edge Triage + Offline Multi-LLM Audit Architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)
    ax.text(7.0, 6.35, "Radio-less STM32 Cortex-M4F (<$100 est. BOM, zero RF attack surface)  |  Offline Council strictly pre-deployment",
            ha="center", va="center", fontsize=9.5, color=SLATE)

    # Top Zone: Air-Gapped Transformer Edge Node (10 Stages)
    edge_box = mpatches.FancyBboxPatch((0.3, 2.55), 13.4, 3.35, boxstyle="round,pad=0.12",
                                       facecolor="#EEF5FC", edgecolor=BLUE, linewidth=1.8)
    ax.add_patch(edge_box)
    ax.text(0.55, 5.62, "AIR-GAPPED DISTRIBUTION TRANSFORMER EDGE NODE (<=34.5 kV, ZERO Wi-Fi / BLE / Cellular / LLM)",
            fontsize=9.2, fontweight="bold", color=BLUE, va="center")

    stages_row1 = [
        ("1. Sampling", "1 kHz Accel\n8 kHz Mic\nTemp + CT"),
        ("2. Quality Gate", "Drop Clipping\nRain/Truck\nDropouts"),
        ("3. FFT Spectral", "120/240/360/\n480 Hz Peaks\n+ DeltaT"),
        ("4. Physics Ridge", "w_V2 >= 0\nw_I2 >= 0\nRC Thermal Lag"),
        ("5. Mahalanobis", "Ledoit-Wolf\nShrinkage\nCovariance"),
    ]
    stages_row2 = [
        ("6. Sensor Fusion", "Vib + Acoustic\nConcordance +\nThermal Branch"),
        ("7. Conformal Cal.", "Split-Conformal\nq_hat (alpha=.01)\nExact Quantile"),
        ("8. Persistence", "6-of-8 Window\nHysteresis\n(1-hr Sustained)"),
        ("9. Attribution", "Plain-Text z\nDecomposition\nOLED Display"),
        ("10. Triage State", "NORMAL | WATCH\nINSPECT SOON\nUNCERTAIN | DRIFT"),
    ]

    for i, (title, body) in enumerate(stages_row1):
        x = 0.65 + i * 2.58
        rect = mpatches.FancyBboxPatch((x, 4.25), 2.15, 1.05, boxstyle="round,pad=0.06",
                                       facecolor="white", edgecolor=NAVY, linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + 1.075, 4.98, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
        ax.text(x + 1.075, 4.56, body, ha="center", va="center", fontsize=7.6, color=SLATE)
        if i < 4:
            ax.annotate("", xy=(x + 2.56, 4.77), xytext=(x + 2.19, 4.77),
                        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))

    # Connector down from Stage 5 to Stage 6 (via right side loop)
    ax.annotate("", xy=(11.95, 3.85), xytext=(11.95, 4.22),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.4))

    for idx_r, (title, body) in enumerate(stages_row2):
        # Right to left flow for intuitive snaking
        i = 4 - idx_r
        x = 0.65 + i * 2.58
        col = TEAL if idx_r == 4 else NAVY
        fc = "#E6F4EA" if idx_r == 4 else "white"
        rect = mpatches.FancyBboxPatch((x, 2.80), 2.15, 1.05, boxstyle="round,pad=0.06",
                                       facecolor=fc, edgecolor=col, linewidth=1.4 if idx_r == 4 else 1.2)
        ax.add_patch(rect)
        ax.text(x + 1.075, 3.53, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        ax.text(x + 1.075, 3.11, body, ha="center", va="center", fontsize=7.6, color=SLATE)
        if idx_r < 4:
            ax.annotate("", xy=(x - 0.04, 3.32), xytext=(x - 0.40, 3.32),
                        arrowprops=dict(arrowstyle="<-", color=NAVY, lw=1.4))

    # Bottom Zone: Offline Design-Time Multi-LLM Council + PI-CRL + Governance
    gov_box = mpatches.FancyBboxPatch((0.3, 0.35), 13.4, 1.85, boxstyle="round,pad=0.12",
                                      facecolor="#FEF7E0", edgecolor=AMBER, linewidth=1.6)
    ax.add_patch(gov_box)
    ax.text(0.55, 1.92, "OFFLINE PRE-DEPLOYMENT LAB & GOVERNANCE STACK (Zero Field Network Connectivity — One-Way SD-Card / C99 Flash)",
            fontsize=8.9, fontweight="bold", color="#B06000", va="center")

    bottom_cards = [
        ("Physics-Informed CRL", "Primal-Dual RL tunes\nfusion & conformal alpha\nDistilled to C99 constants", PURPLE),
        ("Edge Compressor", "Q15/Int16 Quantization\nChannel Pruning + Pareto\nSTM32 C99 Export", TEAL),
        ("3+ LLM Audit Council", "Gemini | Claude | GPT\n+ Local Ollama Air-Gap\nRed-Team & EO Review", BLUE),
        ("Guardrails & Legacy", "6 AI God Rules + Human\nSign-Off + SHA-256 Chain\n33-Yr Archival Policy", RED),
    ]
    for i, (t, b, c) in enumerate(bottom_cards):
        x = 0.65 + i * 3.22
        r = mpatches.FancyBboxPatch((x, 0.58), 2.85, 1.08, boxstyle="round,pad=0.06",
                                    facecolor="white", edgecolor=c, linewidth=1.3)
        ax.add_patch(r)
        ax.text(x + 1.425, 1.35, t, ha="center", va="center", fontsize=8.8, fontweight="bold", color=c)
        ax.text(x + 1.425, 0.91, b, ha="center", va="center", fontsize=7.6, color=SLATE)

    # One-way arrow upwards (human-approved firmware flash) — placed cleanly in white gap
    ax.annotate("", xy=(7.0, 2.55), xytext=(7.0, 2.20),
                arrowprops=dict(arrowstyle="->", color=RED, lw=2.0))
    ax.text(7.0, 2.375, "  One-Way Human-Approved Firmware & Prior Flash  ",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=RED, lw=1.0))

    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_02_physics_harmonics_thermal(ts: UnitTimeSeries, hw_out, out_path: Path) -> Path:
    """Visualize V^2, I^2, harmonic vibration, thermal RC rise, and conformal score timeline."""
    _apply_style()
    fig, axes = plt.subplots(4, 1, figsize=(12, 9.2), sharex=True)
    days = ts.time_hours / 24.0

    # Panel 1: V^2 & I^2 loading
    axes[0].plot(days, ts.voltage_pu ** 2, color=BLUE, lw=1.2, label="Voltage² ($V^2$, p.u.)")
    axes[0].plot(days, ts.current_pu ** 2, color=AMBER, lw=1.2, alpha=0.85, label="Current² ($I^2$, p.u.)")
    axes[0].axvspan(20, days[-1], color=RED, alpha=0.08, label=f"Injected Fault ({ts.fault_type})")
    axes[0].set_ylabel("p.u.²")
    axes[0].legend(loc="upper left", ncol=3, frameon=True)
    axes[0].set_title(f"Synthetic Transformer Physics & Triage Timeline — Unit {ts.unit_id}  [CATEGORY A: SIMULATION ONLY]")

    # Panel 2: Vibration Harmonics
    colors_h = [NAVY, BLUE, TEAL, PURPLE]
    for i, hz in enumerate((120, 240, 360, 480)):
        axes[1].plot(days, ts.clean_features[:, i], color=colors_h[i], lw=1.1, label=f"{hz} Hz Vib")
    axes[1].axvspan(20, days[-1], color=RED, alpha=0.08)
    axes[1].set_ylabel("Accel (g)")
    axes[1].legend(loc="upper left", ncol=4, frameon=True)

    # Panel 3: Thermal RC rise
    axes[2].plot(days, ts.clean_features[:, 8], color=RED, lw=1.3, label="Tank-Ambient ΔT (°C)")
    axes[2].axvspan(20, days[-1], color=RED, alpha=0.08)
    axes[2].set_ylabel("ΔT (°C)")
    axes[2].legend(loc="upper left", frameon=True)

    # Panel 4: Hum Watch Composite Nonconformity Score vs Conformal Threshold
    axes[3].plot(days, hw_out.scores, color=NAVY, lw=1.2, label="Composite Nonconformity Score S(t)")
    axes[3].axhline(hw_out.threshold_q, color=RED, ls="--", lw=1.5, label=f"Split-Conformal q̂ = {hw_out.threshold_q:.2f} (α=0.01)")
    alert_days = days[hw_out.alert_flags]
    if len(alert_days) > 0:
        axes[3].scatter(alert_days, hw_out.scores[hw_out.alert_flags], color=RED, s=16, zorder=5, label="Persistent Alert (INSPECT SOON)")
    axes[3].axvspan(0, 10, color=SLATE, alpha=0.08, label="Train (D1–10)")
    axes[3].axvspan(10, 14, color=TEAL, alpha=0.10, label="Cal (D11–14)")
    axes[3].axvspan(20, days[-1], color=RED, alpha=0.08)
    y_cap = max(float(np.quantile(hw_out.scores, 0.96)) * 1.45, hw_out.threshold_q * 4.5, 22.0)
    axes[3].set_ylim(0, y_cap)
    axes[3].text(0.99, 0.90, "Raw Stage-2 rejected impulses clipped off-scale",
                 transform=axes[3].transAxes, ha="right", va="top", fontsize=7.8, color=SLATE,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=SLATE, alpha=0.85))
    axes[3].set_ylabel("Score S(t)")
    axes[3].set_xlabel("Operating Day")
    axes[3].legend(loc="upper left", ncol=3, frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_03_symmetric_benchmark_roc(bench_summary: Dict[str, dict], roc_curves: Dict[str, dict], out_path: Path) -> Path:
    """Side-by-side False Alarm Rates (95% fleet bootstrap CI) and ROC Curves."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    names = list(bench_summary.keys())
    short = [n.replace(" (Quality-Gated)", "\n(Gated)").replace(" (Raw, Unfiltered)", "\n(Raw)").replace(" (Conformal)", "\n(Conformal)") for n in names]
    rates = [bench_summary[n]["fa_per_day"] for n in names]
    lo = [max(0.0, bench_summary[n]["fa_per_day"] - bench_summary[n]["ci95_lo"]) for n in names]
    hi = [max(0.0, bench_summary[n]["ci95_hi"] - bench_summary[n]["fa_per_day"]) for n in names]
    colors = [SLATE, AMBER, RED, BLUE, TEAL]

    x = np.arange(len(names))
    bars = ax1.bar(x, rates, color=colors[:len(names)], alpha=0.9, edgecolor=NAVY, linewidth=0.8)
    ax1.errorbar(x, rates, yerr=[lo, hi], fmt="none", ecolor=NAVY, capsize=4, lw=1.3)
    for bar, r, h_err, n in zip(bars, rates, hi, names):
        txt = f"{r:.3f}" if r > 0 else f"0.00\n(≤{bench_summary[n]['ci95_hi']:.3f}*)"
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + h_err + 0.014,
                 txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, max(r + h for r, h in zip(rates, hi)) * 1.15)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.0)
    ax1.set_ylabel("False Alarms / Healthy Unit-Day")
    ax1.set_title("Symmetric False Alarm Rate\n(95% Fleet-Bootstrap CI; *Rule-of-Three)")

    # ROC Curves
    for n, c in zip(names, colors):
        rc = roc_curves[n]
        ax2.plot(rc["fpr"], rc["tpr"], color=c, lw=2.0, label=f"{n} (AUC={rc['auroc']:.3f})")
    ax2.plot([0, 1], [0, 1], color=SLATE, ls=":", lw=1.2, label="Chance (0.500)")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("Window-Level ROC Curves\n(40 Fleets, Heavy-Load Healthy Eval)")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle("Symmetric Benchmarking: Hum Watch vs. Baselines  [CATEGORY A: SIMULATION ONLY]",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_04_severity_and_ablation(sev_table: Dict[str, Dict[str, float]], ablation: Dict[str, dict], out_path: Path) -> Path:
    """Detection rate vs fault severity heatmap + multi-sensor ablation grouped bars."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Heatmap
    modes = list(sev_table.keys())
    sevs = list(sev_table[modes[0]].keys())
    mat = np.array([[sev_table[m][s] for s in sevs] for m in modes], dtype=np.float64)
    im = ax1.imshow(mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
    ax1.set_xticks(range(len(sevs)))
    ax1.set_xticklabels([f"Severity {s}" for s in sevs], fontweight="bold")
    ax1.set_yticks(range(len(modes)))
    ax1.set_yticklabels([m.replace("_", " ").title() for m in modes], fontweight="bold")
    for r in range(len(modes)):
        for c in range(len(sevs)):
            val = mat[r, c]
            txt_color = "white" if val > 0.62 else NAVY
            ax1.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax1, label="Detection Rate")
    ax1.set_title("Detection Rate vs. Fault Severity\n(Deliberately Suppresses Incipient Noise)")

    # Right: Sensor Ablation
    s_names = list(ablation.keys())
    clamp_v = [ablation[k]["clamp_det"] for k in s_names]
    ovl_v = [ablation[k]["overload_det"] for k in s_names]
    fa_v = [ablation[k]["fa_per_day"] for k in s_names]
    x = np.arange(len(s_names))
    w = 0.27
    ax2.bar(x - w, clamp_v, w, color=BLUE, label="Clamp Looseness Det.")
    ax2.bar(x, ovl_v, w, color=RED, label="Overload Heating Det.")
    ax2.bar(x + w, np.array(fa_v) * 10.0, w, color=AMBER, label="FA/day (×10 scaled)")
    for i in range(len(s_names)):
        ax2.text(x[i] - w, clamp_v[i] + 0.02, f"{clamp_v[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(x[i], ovl_v[i] + 0.02, f"{ovl_v[i]:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(x[i] + w, fa_v[i] * 10.0 + 0.02, f"{fa_v[i]:.2f}", ha="center", fontsize=7.2, color="#9A4E00")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace(" ", "\n") for s in s_names], fontsize=8.2)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Rate (0–1)")
    ax2.set_title("20-Fleet Multi-Sensor Ablation Study\n(Why Fusion Beats Any Single Sensor)")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Physics Observability & Sensor Fusion Analysis  [CATEGORY A: SIMULATION ONLY]",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_05_drift_and_abstention(drift_res: Dict[str, object], out_path: Path) -> Path:
    """Drift stress testing: Slow drift coverage recovery + Discontinuous jump abstention."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    regimes = drift_res["regimes"]
    # Left: Slow vs Discontinuous vs Baseline FA/day comparison
    cats = ["Baseline\n(1× Drift)", "Slow Drift\n(Correlated)", "Discontinuous\n(Daily Jumps)"]
    keys = ["baseline", "slow", "discontinuous"]
    static_fa = [regimes[k]["static_fa_per_day"] for k in keys]
    gated_fa = [regimes[k]["hum_watch_gated_fa_per_day"] for k in keys]
    x = np.arange(len(cats))
    w = 0.34
    ax1.bar(x - w / 2, static_fa, w, color=RED, alpha=0.88, label="Static Baseline FA/day")
    ax1.bar(x + w / 2, gated_fa, w, color=TEAL, alpha=0.92, label="Hum Watch Gated / Abstain FA/day")
    for i in range(3):
        ax1.text(x[i] - w / 2, static_fa[i] + 0.02, f"{static_fa[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold")
        abst_note = f"{gated_fa[i]:.2f}\n(Abst {regimes[keys[i]]['hum_watch_abstain_rate']*100:.0f}%)" if keys[i] == "discontinuous" else f"{gated_fa[i]:.2f}"
        ax1.text(x[i] + w / 2, gated_fa[i] + 0.02, abst_note, ha="center", fontsize=7.6, fontweight="bold", color=TEAL)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylabel("False Alarms / Day (100 units/regime)")
    ax1.set_title("Drift Stress Test: False Alarm Suppression\n(Buffer Corruption Check Reported in Ledger)")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)

    # Right: Discontinuous Shift Epistemic Abstention Timeline
    dts = drift_res["sample_discont_ts"]
    dout = drift_res["sample_discont_out"]
    days = dts.time_hours / 24.0
    abst = np.array([st == "DRIFT_REBASELINE" for st in dout.states])
    ax2.plot(days, dout.scores, color=BLUE, lw=1.2, label="Nonconformity Score S(t)")
    ax2.axhline(dout.threshold_q, color=RED, ls="--", lw=1.3, label="Conformal q̂")
    if np.any(abst):
        ax2.fill_between(days, 0, np.max(dout.scores) * 1.05, where=abst, color=AMBER, alpha=0.25, label="Epistemic Abstention\n(DRIFT / RE-BASELINE)")
    ax2.axvline(14, color=NAVY, ls=":", lw=1.3, label="Discontinuous Drift Onset (D14)")
    ax2.set_xlabel("Operating Day")
    ax2.set_ylabel("Nonconformity Score")
    ax2.set_title("Discontinuous Jump Response\n(Unit Abstains Instead of Issuing Uncalibrated Alerts)")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Epistemic Boundary & Drift Resilience Testing  [CATEGORY A: SIMULATION ONLY]",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_06_rl_training_and_pareto(
    rl_history: List[RLIterationLog],
    candidates: List[EdgeCandidateMetrics],
    out_path: Path,
) -> Path:
    """Physics-Informed Constrained RL convergence + Edge Optimization Pareto frontier."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    eps = [h.episode for h in rl_history]
    best_r = [h.best_reward for h in rl_history]
    mean_r = [h.mean_reward for h in rl_history]
    lam = [h.lambda_fa for h in rl_history]

    ax1.plot(eps, best_r, marker="o", color=BLUE, lw=2.0, label="Best Episode Reward")
    ax1.plot(eps, mean_r, marker="s", color=TEAL, lw=1.6, ls="--", label="Population Mean Reward")
    ax1.set_xlabel("Offline Primal-Dual RL Episode")
    ax1.set_ylabel("Constrained CMDP Reward", color=NAVY)
    ax1_r = ax1.twinx()
    ax1_r.plot(eps, lam, color=AMBER, lw=1.6, ls=":", marker="^", label="Lagrangian Dual λ_FA")
    ax1_r.set_ylabel("Dual Multiplier λ_FA", color=AMBER)
    ax1_r.spines["top"].set_visible(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.0, frameon=True)
    ax1.set_title("Offline Physics-Informed Constrained RL\n(Distilled to Deterministic C99 Constants)")

    # Right: Pareto frontier Flash (KB) vs Mean(Severe, Overload) Detection, color = BOM USD
    flash_kb = [c.flash_bytes / 1024.0 for c in candidates]
    perf = [0.5 * (c.severe_det_rate + c.overload_det_rate) for c in candidates]
    boms = [c.est_bom_usd for c in candidates]
    sc = ax2.scatter(flash_kb, perf, c=boms, cmap="viridis_r", s=160, edgecolors=NAVY, linewidths=1.3, zorder=4)
    fig.colorbar(sc, ax=ax2, label="Est. BOM Cost (USD, Cat. D)")
    # Explicit collision-free annotation offsets with clean leader lines
    offsets = [
        (-4, -32),   # Full-9ch Float32
        (36, -24),   # Full-9ch Q15
        (6, -30),    # Full-9ch Q7
        (46, -50),   # Pruned-5ch Q15
        (62, 16),    # No-Mic-5ch Q15
        (-34, 28),   # Minimal-3ch Q15
    ]
    for idx_c, (c, fk, pf) in enumerate(zip(candidates, flash_kb, perf)):
        tag = "★ " if c.is_pareto_optimal else ""
        ox, oy = offsets[idx_c % len(offsets)]
        label = f"{tag}{c.name.split(' (')[0]} ({c.quantization.replace('int16_', '').replace('int8_', '')})"
        ax2.annotate(
            label,
            (fk, pf),
            textcoords="offset points",
            xytext=(ox, oy),
            ha="center",
            fontsize=7.3,
            fontweight="bold" if c.is_pareto_optimal else "normal",
            color=NAVY,
            arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.7, alpha=0.7),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.78),
        )
    ax2.set_xlabel("Estimated STM32 Flash Footprint (KB)")
    ax2.set_ylabel("Mean (Severe Clamp + Overload) Detection")
    ax2.set_xlim(min(flash_kb) - 1.2, max(flash_kb) + 1.4)
    ax2.set_ylim(min(0.72, min(perf) - 0.14), 1.11)
    ax2.set_title("Model Compression Pareto Frontier\n(★ = Pareto-Optimal; <5% of 512 KB MCU Flash)")

    fig.suptitle("Physics-Informed RL Tuning & Edge Compression  [CATEGORY A: SIMULATION ONLY]",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_07_cold_start_sneakernet(cold_res: Dict[str, object], out_path: Path) -> Path:
    """Privacy-preserving SD-card fleet slope prior cold-start curve."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    horizons = cold_res["horizons_days"]
    u_auc = cold_res["uninformed_auroc"]
    p_auc = cold_res["sneakernet_prior_auroc"]

    ax.plot(horizons, u_auc, marker="o", color=SLATE, lw=2.0, ls="--", label="Uninformed Per-Unit Cold Start")
    ax.plot(horizons, p_auc, marker="s", color=BLUE, lw=2.4, label="Anonymous 'Sneakernet' Fleet Prior (Slopes Only)")
    for h, u, p in zip(horizons, u_auc, p_auc):
        if p > u:
            ax.annotate(f"+{(p-u):.2f}", (h, p), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax.fill_between(horizons, u_auc, p_auc, where=np.array(p_auc) >= np.array(u_auc), color=TEAL, alpha=0.15, label="Cold-Start AUROC Gain")
    ax.set_xlabel("Local Observation History (Days)")
    ax.set_ylabel("Held-Out Fault AUROC")
    ax.set_title("Privacy-Preserving 'Sneakernet' Fleet Calibration  [CATEGORY A: SIMULATION ONLY]")
    ax.text(0.98, 0.05, "Zero customer load curves, GPS tags, or timestamps transferred",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E6F4EA", edgecolor=TEAL))
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.16), frameon=True)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_08_white_house_coops_impact(ops_proj: Dict[str, dict], out_path: Path) -> Path:
    """Illustrative rural cooperative truck-roll savings per 1,000 aging distribution transformers."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    names = list(ops_proj.keys())
    short = [
        n.replace(" (Quality-Gated)", "\n(Gated)")
         .replace(" (Raw, Unfiltered)", "\n(Raw)")
         .replace(" (Conformal)", "\n(Conformal)")
         .replace("Hum Watch ", "HW ")
        for n in names
    ]
    rolls = [ops_proj[n]["false_truck_rolls_per_30d_per_1000_units"] for n in names]
    costs_k = [ops_proj[n]["est_wasted_dispatch_usd_per_30d"] / 1000.0 for n in names]
    colors = [SLATE, AMBER, RED, BLUE, TEAL]

    x = np.arange(len(names))
    b1 = ax1.bar(x, rolls, color=colors[:len(names)], edgecolor=NAVY, linewidth=0.8)
    for bar, val in zip(b1, rolls):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(rolls) * 0.02 + 20, f"{val:,.0f}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, fontsize=8.0)
    ax1.set_ylabel("False Truck Rolls / 30 Days (per 1,000 Units)")
    ax1.set_title("Avoided False Maintenance Dispatches\n(Rural Co-op Operational Burden Proxy)")

    b2 = ax2.bar(x, costs_k, color=colors[:len(names)], edgecolor=NAVY, linewidth=0.8)
    for bar, val in zip(b2, costs_k):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + max(costs_k) * 0.02 + 12, f"${val:,.0f}k",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short, fontsize=8.0)
    ax2.set_ylabel("Est. Avoidable Dispatch Cost / 30 Days ($k USD)")
    ax2.set_title("Illustrative Ratepayer Savings Potential\n($650/roll assumption — EO 14154 & EO 14262 context)")

    fig.suptitle("National Rural Co-op Triage Impact Projection  [ILLUSTRATIVE SIMULATION ONLY]",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.03)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
