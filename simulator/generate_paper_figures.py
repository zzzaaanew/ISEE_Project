"""Generate publication-ready English figures (300 DPI PNG + vector PDF) for IISE 2027.

Option B narrative order:
  Fig 1: ML Model Comparison (5m High-Cadence: B2 Only, B1 Only, Dual Pareto, 5-Step Fusion)
  Fig 2: Empirical Risk Score Distribution (36.1M GPU-Epochs, lower-50% noise vs Top-50%)
  Fig 3: Top-p% Cutoff Elbow Curve (13 cutoffs: ML Capture vs 63-Day Rollback)
  Fig 2+3 Combined: 2-Panel Paper Figure (a) Distribution + (b) Cutoff Elbow
  Fig 4: 4-Algorithm Comparison (Greedy / SA / Tabu / MILP across S1, S2, S3)
  Fig 5: Final Proposed vs. Baselines (FIFO / LAS / Tiresias-2Q vs Proposed Pure Greedy)

Also runs the missing Risk-OFF baselines (`BL_LAS_OFF`, and `BL_FIFO_OFF` for exact daily rollback_gpu_s)
if not already cached on disk, and caches exact risk distribution histogram/quantiles.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
PARENT_ROOT = PROJECT_ROOT.parent
SIM_DIR = PROJECT_ROOT / "outputs" / "simulator"
OUT_DIR = PROJECT_ROOT / "outputs" / "paper_figures"
CACHE_NPZ = OUT_DIR / "risk_dist_cache.npz"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

# Colorblind-safe, high-contrast academic palette
BLUE = "#1d4ed8"       # Proposed / Hero
BLUE_MID = "#3b82f6"   # Intermediate Dual / Large stack
BLUE_LIGHT = "#dbeafe" # Soft shading
BLUE_PALE = "#eff6ff"
CHARCOAL = "#334155"   # Secondary series / SA
SLATE = "#475569"      # Tabu / B1
GRAY = "#94a3b8"       # Muted bars / MILP (S1/S2)
GRAY_LIGHT = "#cbd5e1" # Baseline OFF / Lower-50% noise
GRAY_EDGE = "#64748b"
GRID = "#e2e8f0"
INK = "#0f172a"
CRIMSON = "#b91c1c"    # MILP over-optimization highlight (S3)
CRIMSON_SOFT = "#fee2e2"

# Global publication typography (large, legible when shrunk into 6-page IISE columns)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12.5,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_p = OUT_DIR / f"{stem}.png"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_p, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_p, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [Saved] {png_p.name} ({png_p.stat().st_size/1024:.0f} KB) + .pdf", flush=True)


def _find_full_scores() -> Path:
    for p in (
        PARENT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
        PROJECT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
    ):
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("Could not locate integrated_5step_full_scores_5m.parquet")


def ensure_missing_baselines() -> None:
    """Run BL_LAS_OFF (and BL_FIFO_OFF for exact daily rollback_gpu_s) if not already saved."""
    needed = []
    if not (SIM_DIR / "runs" / "BL_LAS_OFF" / "daily_timeline.csv").exists():
        needed.append(("BL_LAS_OFF", "LAS-Default", "las", "guarded"))
    fifo_tl = SIM_DIR / "runs" / "BL_FIFO_OFF" / "daily_timeline.csv"
    if not fifo_tl.exists():
        needed.append(("BL_FIFO_OFF", "Reactive-FIFO", "fifo", "none"))
    if not needed:
        print("[Baselines] BL_LAS_OFF & BL_FIFO_OFF already cached.", flush=True)
        return

    print(f"[Baselines] Running {len(needed)} Risk-OFF baseline(s): {[x[0] for x in needed]}", flush=True)
    from run_blox_simulator import (
        SimulatorDataBundle, SimConfig, RiskLabBloxEngine, save_run_manifest,
    )
    bundle = SimulatorDataBundle.load_from_disk(None, load_temp=False, prefer_full_scores=True)
    for rid, pname, sched, pmode in needed:
        cfg = SimConfig(
            run_id=rid, policy_name=pname, scheduler=sched, preemption_mode=pmode,
            optimization_stage="single_stage", risk_source="none", placement_mode="consolidated",
            use_2opt_refine=False, top_pct=0.0, omega_node=0.5, node_agg="max",
            beta_risk=0.0, lambda_pack=0.001, allow_deferral=False,
            pm_enabled=False, pm_budget_k=0, seed=20261119,
        )
        t0 = time.perf_counter()
        jobs = bundle.job_feed.make_jobs(
            checkpoint_interval_s=cfg.checkpoint_interval_s,
            warmup_s=cfg.warmup_hours * 3600.0,
            load_scale=cfg.load_scale,
            seed=cfg.seed,
        )
        eng = RiskLabBloxEngine(bundle.topology, jobs, bundle.fault_feed, None, cfg, bundle.num_epochs)
        res = eng.run()
        res.summary["wall_time_s"] = round(time.perf_counter() - t0, 2)
        rdir = SIM_DIR / "runs" / rid
        rdir.mkdir(parents=True, exist_ok=True)
        save_run_manifest(rdir / "manifest.json", cfg, bundle.input_paths, res.summary)
        pd.DataFrame(res.daily_timeline).to_csv(rdir / "daily_timeline.csv", index=False)
        s = res.summary
        print(
            f"  [{rid}] {s['wall_time_s']:.1f}s | Rollback={int(round(s['checkpoint_rollback_gpu_s'])):,d} GPU-s | "
            f"Hits={s['active_xid_job_interruptions']} (ge8:{s['large_job_interruptions_ge8']}) | "
            f"MeanJCT={s['mean_jct_s']:.3f}s",
            flush=True,
        )


def load_or_compute_risk_dist() -> dict[str, Any]:
    """Stream exact fused_risk histogram (0..0.06, 0.001 step) & quantiles, cached to npz."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_NPZ.exists():
        d = np.load(CACHE_NPZ)
        return {k: d[k] for k in d.files}

    fp = _find_full_scores()
    print(f"[RiskDist] Streaming fused_risk from {fp.name} ...", flush=True)
    pf = pq.ParquetFile(fp)
    edges = np.linspace(0.0, 0.06, 61, dtype=np.float64)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    total = 0
    overflow = 0
    sample_chunks: list[np.ndarray] = []
    for batch in pf.iter_batches(batch_size=2_000_000, columns=["fused_risk"]):
        arr = batch.column("fused_risk").to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        total += len(arr)
        overflow += int((arr >= edges[-1]).sum())
        c, _ = np.histogram(arr, bins=edges)
        counts += c
        sample_chunks.append(arr)
    full = np.concatenate(sample_chunks)
    qs = np.array([0.0, 0.10, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 1.0])
    qvals = np.quantile(full, qs)
    pct_le_001 = float((full <= 0.01).mean() * 100.0)
    pct_le_002 = float((full <= 0.02).mean() * 100.0)
    pct_le_005 = float((full <= 0.05).mean() * 100.0)
    data = dict(
        edges=edges, counts=counts, total=np.array([total]), overflow=np.array([overflow]),
        qs=qs, qvals=qvals,
        pct_le_001=np.array([pct_le_001]),
        pct_le_002=np.array([pct_le_002]),
        pct_le_005=np.array([pct_le_005]),
        mean=np.array([float(full.mean())]),
    )
    np.savez_compressed(CACHE_NPZ, **data)
    print(f"  [RiskDist] Cached {total:,} values | Median={qvals[3]:.6f} | <=0.01: {pct_le_001:.2f}% | Max={qvals[-1]:.4f}", flush=True)
    return data


def paired_61d_stats(run_a: str, run_b: str, n_boot: int = 10_000) -> dict[str, float]:
    def _load(rid: str) -> np.ndarray:
        df = pd.read_csv(SIM_DIR / "runs" / rid / "daily_timeline.csv").sort_values("day_idx")
        ss = df[df["day_idx"] >= 2]
        return ss["rollback_gpu_s"].to_numpy(dtype=np.float64)

    da, db = _load(run_a), _load(run_b)
    diff = da - db
    rng = np.random.default_rng(20261231)
    bt = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].sum(axis=1)
    lo, hi = np.quantile(bt, [0.025, 0.975])
    nz = diff[np.abs(diff) > 1e-9]
    p_less = float(stats.wilcoxon(nz, alternative="less").pvalue) if len(nz) else 1.0
    p_two = float(stats.wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) else 1.0
    return dict(
        sum_a=float(da.sum()), sum_b=float(db.sum()), diff=float(diff.sum()),
        pct=100.0 * float(diff.sum()) / max(float(db.sum()), 1.0),
        ci_lo=float(lo), ci_hi=float(hi), p_less=p_less, p_two=p_two,
    )


def _clean_ax(ax: plt.Axes, keep_right: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


# =====================================================================
# FIG 1: ML Model Comparison (5m High-Cadence)
# =====================================================================
def make_fig1_ml() -> None:
    df = pd.read_csv(PROJECT_ROOT / "ML" / "reports" / "integrated_5step_30m_5m_benchmark.csv")
    d5 = df[df["cadence"].str.contains("5m", na=False)].copy()
    models = [
        (lambda x: x["model"].str.startswith("B2 Only"), "B2 Only\n(History)", GRAY_LIGHT),
        (lambda x: x["model"].str.startswith("B1 Only"), "B1 Only\n(Telemetry)", GRAY),
        (lambda x: x["model"].str.startswith("Dual Capped Pareto"), "Dual\nPareto", SLATE),
        (lambda x: x["model"].str.startswith("5-Step Integrated Dual") & (x["gamma"] == 1.0), "5-Step Fusion\n(Proposed)", BLUE),
    ]
    rows = [d5[pred(d5)].iloc[0] for pred, _, _ in models]
    labels = [lbl for _, lbl, _ in models]
    colors = [c for _, _, c in models]
    pr_auc = [float(r["mean_pr_auc"]) for r in rows]
    rec100 = [float(r["pooled_recall"]) * 100.0 for r in rows]
    churn = [float(r["hourly_churn"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.8))
    x = np.arange(len(models))
    bw = 0.60

    # (a) Mean PR-AUC
    _clean_ax(ax1)
    bars1 = ax1.bar(x, pr_auc, width=bw, color=colors, edgecolor=GRAY_EDGE, linewidth=0.9, zorder=3)
    ax1.set_title("(a) Mean PR-AUC (24h Onset)", pad=12)
    ax1.set_ylabel("Mean PR-AUC (Higher is Better)")
    ax1.set_ylim(0, 0.074)
    ax1.set_yticks([0.00, 0.02, 0.04, 0.06])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10.8, fontweight="bold")
    for i, (b, v) in enumerate(zip(bars1, pr_auc)):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.0018, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11.5, fontweight="bold",
                 color=BLUE if i == 3 else INK)
    gain_pr = 100.0 * (pr_auc[3] - pr_auc[1]) / pr_auc[1]
    ax1.text(3, pr_auc[3] + 0.0085, f"+{gain_pr:.1f}% vs. B1",
             ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.28", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.0))

    # (b) Pooled Recall@Top-100 (%)
    _clean_ax(ax2)
    bars2 = ax2.bar(x, rec100, width=bw, color=colors, edgecolor=GRAY_EDGE, linewidth=0.9, zorder=3)
    ax2.set_title("(b) Pooled Recall@Top-100 (%)", pad=12)
    ax2.set_ylabel("Recall@Top-100 (%) (Higher is Better)")
    ax2.set_ylim(0, 31.0)
    ax2.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10.8, fontweight="bold")
    for i, (b, v) in enumerate(zip(bars2, rec100)):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:.2f}%",
                 ha="center", va="bottom", fontsize=11.5, fontweight="bold",
                 color=BLUE if i == 3 else INK)
    ch_red = 100.0 * (churn[1] - churn[3]) / churn[1]
    ax2.text(1.5, 27.6, f"5-Step Fusion Churn: {churn[3]:.0f}/h  (−{ch_red:.1f}% vs. B1)",
             ha="center", va="center", fontsize=10.0, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.30", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.0))

    # Highlight Proposed x-label in blue
    for ax in (ax1, ax2):
        ax.get_xticklabels()[3].set_color(BLUE)

    fig.subplots_adjust(wspace=0.27, top=0.84, bottom=0.18, left=0.08, right=0.98)
    _save_fig(fig, "fig1_ml_comparison")


# =====================================================================
# Shared Panel Drawers for Fig 2 (Risk Dist) & Fig 3 (Cutoff Elbow)
# =====================================================================
def _draw_risk_dist(ax: plt.Axes, dist: dict[str, Any], show_title: str = "") -> None:
    edges = dist["edges"]
    counts = dist["counts"].astype(np.float64)
    total = float(dist["total"][0])
    qvals = dist["qvals"]
    median = float(qvals[3])       # 0.007166
    q90 = float(qvals[7])          # 0.020609
    q_max = float(qvals[-1])       # 0.535354
    pct_le_001 = float(dist["pct_le_001"][0])

    # Keep range [0, 0.050] (covers ~98.8% of mass)
    mask = edges[:-1] < 0.050
    e_lo = edges[:-1][mask]
    w = edges[1] - edges[0]
    pct = 100.0 * counts[mask] / total
    cdf = 100.0 * np.cumsum(counts[mask]) / total
    centers = e_lo + w * 0.5

    # Color bars: Lower 50% (center <= median) gray, Top 50% blue
    bar_colors = [GRAY_LIGHT if c <= median else BLUE_MID for c in centers]
    ax.bar(e_lo, pct, width=w * 0.92, align="edge", color=bar_colors, edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xlim(0.0, 0.050)
    ax.set_ylim(0.0, max(pct) * 1.56)
    ax.set_xlabel("Predicted Risk Score (fused_risk)")
    ax.set_ylabel("GPU-Epochs per 0.001 Bin (%)", color=INK)
    ax.set_xticks([0.00, 0.01, 0.02, 0.03, 0.04, 0.05])
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.85, zorder=0)
    ax.spines["top"].set_visible(False)

    # Median (Top-50% cutoff) vertical line
    ax.axvline(median, color=BLUE, linestyle="--", linewidth=2.2, zorder=5)

    # Right axis CDF
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(CHARCOAL)
    ax2.plot(e_lo + w, cdf, color=CHARCOAL, linewidth=2.3, linestyle="-", zorder=6, label="Empirical CDF (%)")
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Cumulative Share — CDF (%)", color=CHARCOAL)
    ax2.tick_params(axis="y", colors=CHARCOAL)

    # Mark 50% median point on CDF
    ax2.scatter([median], [50.0], color=BLUE, s=65, edgecolor="white", linewidth=1.3, zorder=7)
    # Mark <= 0.01 point on CDF
    ax2.scatter([0.01], [pct_le_001], color=CHARCOAL, s=50, edgecolor="white", linewidth=1.2, zorder=7)

    # Top-50% Cutoff callout placed strictly ABOVE peak & CDF curve (zero overlap)
    ax.text(median + 0.0010, max(pct) * 1.40,
            f"Top-50% Cutoff  (Median = {median:.4f})",
            fontsize=10.3, fontweight="bold", color=BLUE, va="center",
            bbox=dict(boxstyle="round,pad=0.28", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.0), zorder=8)

    ax2.annotate(
        f"{pct_le_001:.1f}% ≤ 0.01",
        xy=(0.01, pct_le_001), xytext=(0.0215, 48),
        fontsize=10.5, fontweight="bold", color=CHARCOAL,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=GRAY_EDGE, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=1.2, connectionstyle="arc3,rad=-0.10"),
    )
    ax2.text(0.0488, 12, f"90th pct = {q90:.3f}\nMax = {q_max:.3f}",
             ha="right", va="bottom", fontsize=10, color=SLATE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8fafc", edgecolor=GRID, lw=0.9))

    # Top horizontal legend strip outside plot area
    handles = [
        Patch(facecolor=GRAY_LIGHT, edgecolor=GRAY_EDGE, linewidth=0.6, label="Lower 50% (Noise Pool)"),
        Patch(facecolor=BLUE_MID, edgecolor=BLUE, linewidth=0.6, label="Active Top-50%"),
        plt.Line2D([0], [0], color=CHARCOAL, lw=2.3, label="CDF (%)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=3, frameon=False, fontsize=10.0, columnspacing=1.0, handletextpad=0.45, handlelength=1.4)
    if show_title:
        ax.set_title(show_title, pad=26)


def _draw_cutoff_elbow(ax: plt.Axes, show_title: str = "") -> None:
    df = pd.read_csv(SIM_DIR / "study_analysis" / "ml_vs_sim_top_pct.csv").sort_values("top_pct").reset_index(drop=True)
    x = np.arange(len(df))
    rb_m = df["rollback_gpu_s"].to_numpy(dtype=float) / 1e6
    rec = df["ml_24h_recall_pct"].to_numpy(dtype=float)
    node_cap = df["xid_onset_node_capture_pct"].to_numpy(dtype=float)
    xlabels = [f"{p:g}%" for p in df["top_pct"]]

    ax2 = ax.twinx()
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.85, zorder=0)
    ax.set_axisbelow(True)

    # Secondary curves first (behind hero curve)
    l_node, = ax2.plot(x, node_cap, color=SLATE, linestyle=":", linewidth=2.2, marker="^", markersize=5.5,
                       label="XID Node Capture (%)", zorder=3)
    l_rec, = ax2.plot(x, rec, color=CHARCOAL, linestyle="--", linewidth=2.0, marker="s", markersize=5.0,
                      label="ML 24h Recall (%)", zorder=3)
    ax2.set_ylabel("ML Failure Capture Rate (%)", color=CHARCOAL)
    ax2.set_ylim(0, 110)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="y", colors=CHARCOAL)

    # Hero curve: 63-day rollback
    l_rb, = ax.plot(x, rb_m, color=BLUE, linewidth=3.0, marker="o", markersize=7.0,
                    markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=1.0,
                    label="63d Rollback (×10⁶ GPU-s)", zorder=5)
    ax.set_ylabel("Checkpoint Rollback (×10⁶ GPU-s)", color=BLUE)
    ax.set_xlabel("Active Top-p% Risk Cutoff (out of 1,992 GPUs)")
    ax.set_ylim(0.35, 3.25)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.tick_params(axis="y", colors=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.8, rotation=30, ha="right")

    # Highlight Top-50% (index 7)
    oi = int(np.where(np.isclose(df["top_pct"].to_numpy(), 50.0))[0][0])
    ax.axvline(oi, color=BLUE, linestyle="-.", linewidth=1.6, alpha=0.65, zorder=2)
    ax.scatter([oi], [rb_m[oi]], color=BLUE, s=190, edgecolor="white", linewidth=2.0, zorder=6)
    ax.get_xticklabels()[oi].set_color(BLUE)
    ax.get_xticklabels()[oi].set_fontweight("bold")

    # Selective non-overlapping value labels on key points
    label_specs = {
        0:  (0, 0.14, "2.84M"),
        4:  (0, -0.22, "1.17M"),
        6:  (-0.12, -0.22, "0.83M"),
        7:  (0, -0.25, "0.75M"),
        8:  (0.05, 0.15, "1.20M"),
        11: (0, 0.14, "1.58M"),
        12: (0, -0.23, "1.23M"),
    }
    for idx, (dx, dy, txt) in label_specs.items():
        ax.text(idx + dx, rb_m[idx] + dy, txt, ha="center", va="center",
                fontsize=10.2 if idx != oi else 11.2, fontweight="bold", color=BLUE, zorder=7)

    # Callout box in completely open middle band (between rollback 0.75M and ML Recall ~2.3M)
    ax.annotate(
        "Optimal Elbow: Top-50%\n0.75M GPU-s (−73.5%)\nNode Capture: 95.0%",
        xy=(7.0, 0.87), xytext=(7.8, 1.72),
        ha="center", va="center", fontsize=9.4, fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.26", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.1),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
        zorder=8,
    )

    # Shared top legend outside plot box
    handles = [l_rb, l_rec, l_node]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=3, frameon=False, fontsize=9.8, columnspacing=1.0, handletextpad=0.45, handlelength=1.8)
    if show_title:
        ax.set_title(show_title, pad=26)


def make_fig2_fig3_and_combined(dist: dict[str, Any]) -> None:
    # Standalone Fig 2
    fig2, ax2 = plt.subplots(figsize=(8.0, 4.9))
    _draw_risk_dist(ax2, dist)
    fig2.subplots_adjust(top=0.88, bottom=0.15, left=0.11, right=0.88)
    _save_fig(fig2, "fig2_risk_distribution")

    # Standalone Fig 3
    fig3, ax3 = plt.subplots(figsize=(8.8, 5.0))
    _draw_cutoff_elbow(ax3)
    fig3.subplots_adjust(top=0.88, bottom=0.17, left=0.10, right=0.90)
    _save_fig(fig3, "fig3_cutoff_elbow")

    # Combined 2-panel paper figure (Fig 2 + Fig 3)
    figc, (axl, axr) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    _draw_risk_dist(axl, dist, show_title="(a) Empirical Risk Score Distribution (36.1M GPU-Epochs)")
    _draw_cutoff_elbow(axr, show_title="(b) Top-p% Cutoff Elbow Curve (13 Cutoffs)")
    figc.subplots_adjust(wspace=0.40, top=0.82, bottom=0.17, left=0.065, right=0.935)
    _save_fig(figc, "fig2_3_combined_dist_cutoff")


# =====================================================================
# FIG 4: Track B 4-Algorithm Comparison (3 Scenarios)
# =====================================================================
def make_fig4_algo() -> None:
    df = pd.read_csv(SIM_DIR / "summary_algo_compare.csv")
    rmap = {r["run_id"]: r for _, r in df.iterrows()}

    panels = [
        ("(a) S1: Top-50%, 1.0× (Nominal)", 3.35, [0, 1, 2, 3], [
            ("OFF", "—", "AC_S1_1x_OFF", GRAY_LIGHT),
            ("Greedy", "3.2 ms", "AC_S1_p50_1x_greedy", BLUE),
            ("SA", "16 ms", "AC_S1_p50_1x_sa", CHARCOAL),
            ("Tabu", "23 ms", "AC_S1_p50_1x_tabu", SLATE),
            ("MILP", "255 ms", "AC_S1_p50_1x_milp", GRAY),
        ]),
        ("(b) S2: Top-50%, 2.5× (High Load)", 9.1, [0, 2, 4, 6, 8], [
            ("OFF", "—", "AC_S2_25x_OFF", GRAY_LIGHT),
            ("Greedy", "5.1 ms", "AC_S2_p50_25x_greedy", BLUE),
            ("SA", "18 ms", "AC_S2_p50_25x_sa", CHARCOAL),
            ("Tabu", "29 ms", "AC_S2_p50_25x_tabu", SLATE),
            ("MILP", "366 ms", "AC_S2_p50_25x_milp", GRAY),
        ]),
        ("(c) S3: Top-100%, 1.0× (Dense Risk)", 3.35, [0, 1, 2, 3], [
            ("OFF", "—", "AC_S1_1x_OFF", GRAY_LIGHT),
            ("Greedy", "2.2 ms", "AC_S3_p100_1x_greedy", BLUE),
            ("SA", "11 ms", "AC_S3_p100_1x_sa", CHARCOAL),
            ("Tabu", "13 ms", "AC_S3_p100_1x_tabu", SLATE),
            ("MILP", "203 ms", "AC_S3_p100_1x_milp", CRIMSON),
        ]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.1))
    for pi, (ax, (title, ymax, yticks, bars)) in enumerate(zip(axes, panels)):
        _clean_ax(ax)
        x = np.arange(len(bars))
        vals = [float(rmap[rid]["checkpoint_rollback_gpu_hours"]) * 3600.0 / 1e6 for _, _, rid, _ in bars]
        cols = [c for _, _, _, c in bars]
        xlbls = [f"{lbl}\n{ms}" for lbl, ms, _, _ in bars]

        b_objs = ax.bar(x, vals, width=0.66, color=cols, edgecolor=GRAY_EDGE, linewidth=0.8, zorder=3)
        ax.set_title(title, pad=12, fontsize=12.8)
        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        if pi == 0:
            ax.set_ylabel("Checkpoint Rollback (×10⁶ GPU-s)")
        ax.set_xticks(x)
        ax.set_xticklabels(xlbls, fontsize=10.5, fontweight="bold")
        ax.get_xticklabels()[1].set_color(BLUE)
        if pi == 2:
            ax.get_xticklabels()[4].set_color(CRIMSON)

        for bi, (b, v) in enumerate(zip(b_objs, vals)):
            tcol = BLUE if bi == 1 else (CRIMSON if (pi == 2 and bi == 4) else INK)
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.2f}M",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=tcol)

        # Callout on S3 MILP over-optimization
        if pi == 2:
            ax.annotate(
                "Over-opt. noise\n+0.51M vs. Tabu\n(p = 0.0186*)",
                xy=(4, vals[4] + 0.19), xytext=(2.8, 2.75),
                ha="center", va="center", fontsize=10.0, fontweight="bold", color=CRIMSON,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=CRIMSON_SOFT, edgecolor="#fca5a5", lw=1.0),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.3),
            )

    legend_handles = [
        Patch(facecolor=GRAY_LIGHT, edgecolor=GRAY_EDGE, label="Risk OFF (Baseline)"),
        Patch(facecolor=BLUE, edgecolor=BLUE, label="Greedy (Proposed · 2–5 ms)"),
        Patch(facecolor=CHARCOAL, edgecolor=CHARCOAL, label="SA (11–18 ms)"),
        Patch(facecolor=SLATE, edgecolor=SLATE, label="Tabu (13–29 ms)"),
        Patch(facecolor=GRAY, edgecolor=GRAY_EDGE, label="MILP (203–366 ms)"),
        Patch(facecolor=CRIMSON, edgecolor=CRIMSON, label="MILP (S3 Degraded*)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=6, frameon=False, fontsize=10.5, columnspacing=1.1, handletextpad=0.45)
    fig.subplots_adjust(wspace=0.20, top=0.80, bottom=0.16, left=0.065, right=0.985)
    _save_fig(fig, "fig4_algo_comparison")


# =====================================================================
# FIG 5: Final Proposed vs. FIFO / LAS / Tiresias-2Q Baselines
# =====================================================================
def make_fig5_baselines() -> dict[str, dict[str, float]]:
    def _load_manifest(rid: str) -> dict[str, Any]:
        return json.loads((SIM_DIR / "runs" / rid / "manifest.json").read_text(encoding="utf-8"))["summary"]

    runs = [
        ("BL_FIFO_OFF", "FIFO\n(Risk OFF)", GRAY_LIGHT),
        ("BL_LAS_OFF", "LAS\n(Risk OFF)", GRAY_LIGHT),
        ("AC_S1_1x_OFF", "Tiresias-2Q\n(Risk OFF)", GRAY),
        ("AC_S1_p50_1x_greedy", "Proposed\n(Top-50%)", BLUE),
    ]
    sums = [_load_manifest(rid) for rid, _, _ in runs]
    labels = [lbl for _, lbl, _ in runs]
    colors = [c for _, _, c in runs]
    rb_m = [float(s["checkpoint_rollback_gpu_s"]) / 1e6 for s in sums]
    hits_tot = [int(s["active_xid_job_interruptions"]) for s in sums]
    hits_ge8 = [int(s["large_job_interruptions_ge8"]) for s in sums]
    hits_lt8 = [t - g for t, g in zip(hits_tot, hits_ge8)]

    stats_out: dict[str, dict[str, float]] = {}
    for rid, lbl, _ in runs[:3]:
        st = paired_61d_stats("AC_S1_p50_1x_greedy", rid)
        stats_out[rid] = st
        print(
            f"  [61d Test] Proposed vs {rid:14s}: diff={st['diff']:+10,.0f} GPU-s ({st['pct']:+.1f}%) "
            f"| 95%CI=[{st['ci_lo']:+10,.0f}, {st['ci_hi']:+10,.0f}] "
            f"| p_less={st['p_less']:.2e} | p_two={st['p_two']:.2e}",
            flush=True,
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.9))
    x = np.arange(len(runs))
    bw = 0.56

    # (a) 63-Day Checkpoint Rollback
    _clean_ax(ax1)
    bars1 = ax1.bar(x, rb_m, width=bw, color=colors, edgecolor=GRAY_EDGE, linewidth=0.9, zorder=3)
    ax1.set_title("(a) 63-Day Checkpoint Rollback", pad=12)
    ax1.set_ylabel("Checkpoint Rollback (×10⁶ GPU-s)")
    ax1.set_xlim(-0.55, 3.65)
    ymax1 = max(rb_m) * 1.30
    ax1.set_ylim(0, ymax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax1.get_xticklabels()[3].set_color(BLUE)
    for i, (b, v) in enumerate(zip(bars1, rb_m)):
        ax1.text(b.get_x() + b.get_width() / 2, v + ymax1 * 0.02, f"{v:.2f}M",
                 ha="center", va="bottom", fontsize=11.5, fontweight="bold",
                 color=BLUE if i == 3 else INK)

    # Reduction & significance callout positioned strictly above Proposed bar (zero overlap with Tiresias)
    red_tir = 100.0 * (rb_m[2] - rb_m[3]) / rb_m[2]
    red_fifo = 100.0 * (rb_m[0] - rb_m[3]) / rb_m[0]
    red_las = 100.0 * (rb_m[1] - rb_m[3]) / rb_m[1]
    max_p = max(stats_out[r]["p_two"] for r in stats_out)
    p_tag = "p < 0.0001***" if max_p < 1e-4 else (f"p = {max_p:.4f}***" if max_p < 1e-3 else f"p = {max_p:.4f}")
    ax1.text(
        3.0, rb_m[3] + ymax1 * 0.14,
        f"−{red_fifo:.1f}% vs. FIFO\n−{red_las:.1f}% vs. LAS\n−{red_tir:.1f}% vs. Tir.\n({p_tag})",
        ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=BLUE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.0),
    )

    # (b) Active XID Job Interruptions (Stacked: Large >=8 GPU vs Small <8 GPU)
    _clean_ax(ax2)
    lg_colors = ["#64748b", "#64748b", CHARCOAL, BLUE]
    sm_colors = ["#cbd5e1", "#cbd5e1", "#94a3b8", "#93c5fd"]
    ax2.bar(x, hits_ge8, width=bw, color=lg_colors, edgecolor=GRAY_EDGE, linewidth=0.8, zorder=3)
    ax2.bar(x, hits_lt8, bottom=hits_ge8, width=bw, color=sm_colors, edgecolor=GRAY_EDGE, linewidth=0.8, zorder=3)
    ax2.set_title("(b) Active XID Job Interruptions", pad=12)
    ax2.set_ylabel("Interrupted Jobs (Count)")
    ax2.set_xlim(-0.55, 3.65)
    ymax2 = max(hits_tot) * 1.30
    ax2.set_ylim(0, ymax2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax2.get_xticklabels()[3].set_color(BLUE)
    for i, (tot, ge8) in enumerate(zip(hits_tot, hits_ge8)):
        ax2.text(i, tot + ymax2 * 0.02, f"{tot}",
                 ha="center", va="bottom", fontsize=12, fontweight="bold",
                 color=BLUE if i == 3 else INK)
        if ge8 >= 12:
            ax2.text(i, ge8 / 2, f"{ge8}", ha="center", va="center",
                     fontsize=10.5, fontweight="bold", color="white")

    hit_red_tir = 100.0 * (hits_tot[2] - hits_tot[3]) / hits_tot[2]
    ax2.text(3.0, hits_tot[3] + ymax2 * 0.14, f"−{hit_red_tir:.1f}% vs. Tir.\n≥8 GPU:\n{hits_ge8[2]} → {hits_ge8[3]}",
             ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor=BLUE_PALE, edgecolor="#93c5fd", lw=1.0))

    leg2 = [
        Patch(facecolor=CHARCOAL, edgecolor=GRAY_EDGE, label="Large (≥8 GPU)"),
        Patch(facecolor="#cbd5e1", edgecolor=GRAY_EDGE, label="Small (<8 GPU)"),
    ]
    ax2.legend(handles=leg2, loc="upper right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=10.2)

    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.18, left=0.085, right=0.98)
    _save_fig(fig, "fig5_baseline_comparison")
    return stats_out


def main() -> None:
    print("=== Generating IISE 2027 Publication Figures (Option B Order) ===", flush=True)
    ensure_missing_baselines()
    dist = load_or_compute_risk_dist()
    make_fig1_ml()
    make_fig2_fig3_and_combined(dist)
    make_fig4_algo()
    stats_out = make_fig5_baselines()
    (OUT_DIR / "baseline_paired_tests.json").write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"=== All 6 figures (PNG + PDF) saved to {OUT_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
