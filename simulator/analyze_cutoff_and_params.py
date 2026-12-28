"""Task 1 & Task 2 Analyzer: ML Top-p% Coverage, 3-Step Hypothesis Tests & Publication Plots.

Consumes outputs from:
  python simulator/run_blox_simulator.py --mode param_study
  python simulator/run_blox_simulator.py --mode cutoff_study

Produces (under outputs/simulator/study_analysis/):
  - ml_vs_sim_top_pct.csv
  - hypothesis_tests.csv
  - CUTOFF_AND_PARAM_STUDY_REPORT.md
  - fig_cutoff_elbow.png
  - fig_noninferiority_forest.png
  - fig_param_cutoff_heatmap.png
"""
from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
PARENT_ROOT = PROJECT_ROOT.parent
STEP_NS = 300 * 1_000_000_000
NUM_GPUS_DEFAULT = 1992
CUTOFF_PCTS = (0.0, 2.5, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0)

# Visual palette ("보여줄 것만 색": monochrome + single accent blue)
BLUE = "#1d4ed8"
BLUE_LIGHT = "#dbeafe"
CHARCOAL = "#334155"
GRAY = "#94a3b8"
GRAY_LIGHT = "#cbd5e1"
RED_MUTED = "#b91c1c"


def _find_existing(cands: list[Path]) -> Path | None:
    for p in cands:
        if p.exists():
            return p.resolve()
    return None


def resolve_paths(risk_tape_override: Path | None = None) -> dict[str, Path | None]:
    return {
        "full_scores": risk_tape_override or _find_existing([
            PARENT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
            PROJECT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
        ]),
        "xid_onsets": _find_existing([
            PROJECT_ROOT / "data" / "xid_onsets_metadata.parquet",
            PARENT_ROOT / "data" / "xid_onsets_metadata.parquet",
        ]),
        "grid_meta": _find_existing([
            PROJECT_ROOT / "outputs" / "branch1" / "cache" / "grid_meta.npz",
            PARENT_ROOT / "outputs" / "branch1" / "cache" / "grid_meta.npz",
        ]),
    }


# =====================================================================
# 1. Statistical Testing Primitives (Paired 3-Day Block Bootstrap + Tests)
# =====================================================================
def to_block_sums(daily_vals: np.ndarray, block_days: int = 3) -> np.ndarray:
    """Aggregate daily steady-state values into consecutive non-overlapping block sums."""
    n = len(daily_vals)
    n_blocks = n // block_days
    if n_blocks <= 0:
        return np.asarray(daily_vals, dtype=np.float64)
    # Include any trailing remainder days proportionally by appending to last block if < block_days
    trimmed = daily_vals[: n_blocks * block_days].reshape(n_blocks, block_days).sum(axis=1)
    if n > n_blocks * block_days:
        trimmed = trimmed.copy()
        trimmed[-1] += float(daily_vals[n_blocks * block_days :].sum())
    return trimmed.astype(np.float64)


def paired_block_bootstrap(
    diff_blocks: np.ndarray, n_boot: int = 10_000, seed: int = 20261205
) -> dict[str, float]:
    """Paired bootstrap on total 61-day loss difference sum(d_b) = sum(L_b(A) - L_b(B))."""
    d = np.asarray(diff_blocks, dtype=np.float64)
    n_b = len(d)
    obs_total = float(d.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_b, size=(n_boot, n_b))
    boot_totals = d[idx].sum(axis=1)
    ci95_lo, ci95_hi = np.quantile(boot_totals, [0.025, 0.975])
    upper_95 = float(np.quantile(boot_totals, 0.95))   # one-sided 95% upper bound for Non-Inferiority
    boot_p_less = float((boot_totals >= 0.0).mean())
    return {
        "obs_diff_total": obs_total,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "upper_95_one_sided": upper_95,
        "boot_p_superior": boot_p_less,
    }


def paired_wilcoxon_one_sided(diff_blocks: np.ndarray, alternative: str = "less") -> float:
    """One-sided paired Wilcoxon signed-rank p-value handling all-zero edge cases."""
    d = np.asarray(diff_blocks, dtype=np.float64)
    nz = d[np.abs(d) > 1e-12]
    if len(nz) == 0:
        return 1.0
    try:
        res = stats.wilcoxon(nz, alternative=alternative, zero_method="wilcox")
        return float(res.pvalue)
    except ValueError:
        return 1.0


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiple-testing correction."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def run_three_step_hypothesis_tests(
    daily_loss_by_pct: dict[float, np.ndarray],
    xid_counts_by_day: np.ndarray | None = None,
    margin_pct: float = 3.0,
    block_days: int = 3,
    step2_block_days: int | None = None,
    n_boot: int = 10_000,
    seed: int = 20261205,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run Step 1 (Superiority vs 0%), Step 2 (Non-Inferiority vs 100%), Step 3 (Friedman + Surge-Drop)."""
    if 0.0 not in daily_loss_by_pct or 100.0 not in daily_loss_by_pct:
        raise ValueError("daily_loss_by_pct must include both 0.0 (Risk OFF) and 100.0 (Full).")

    s2_bd = block_days if step2_block_days is None else int(step2_block_days)
    pcts = sorted(daily_loss_by_pct.keys())
    base_off = daily_loss_by_pct[0.0]
    ref_full = daily_loss_by_pct[100.0]
    total_full = float(ref_full.sum())
    margin_h = (margin_pct / 100.0) * total_full

    b_off = to_block_sums(base_off, block_days)
    b_full_s2 = to_block_sums(ref_full, s2_bd)

    # Surge day index (for Step 3 Leave-One-Surge-Day-Out)
    surge_idx = int(np.argmax(xid_counts_by_day)) if (xid_counts_by_day is not None and len(xid_counts_by_day) == len(base_off)) else int(np.argmax(base_off))
    keep_no_surge = np.ones(len(base_off), dtype=bool)
    keep_no_surge[surge_idx] = False
    b_off_ns = to_block_sums(base_off[keep_no_surge], block_days)
    b_full_ns_s2 = to_block_sums(ref_full[keep_no_surge], s2_bd)
    margin_h_ns = (margin_pct / 100.0) * float(ref_full[keep_no_surge].sum())

    rows: list[dict[str, Any]] = []
    raw_p_sup: list[float] = []
    pos_pcts = [p for p in pcts if p > 0.0]

    for p in pos_pcts:
        b_p = to_block_sums(daily_loss_by_pct[p], block_days)
        b_p_s2 = to_block_sums(daily_loss_by_pct[p], s2_bd)
        # Step 1: Superiority vs 0% OFF
        sup = paired_block_bootstrap(b_p - b_off, n_boot=n_boot, seed=seed + int(p * 10))
        wp = paired_wilcoxon_one_sided(b_p - b_off, alternative="less")
        raw_p_sup.append(wp)

        # Step 2: Non-Inferiority & Superiority vs 100% Full (at step2_block_days resolution, e.g. 1 = all 61 days)
        diff_s2 = b_p_s2 - b_full_s2
        ni = paired_block_bootstrap(diff_s2, n_boot=n_boot, seed=seed + 1000 + int(p * 10))
        ni_pass = (p == 100.0) or (ni["upper_95_one_sided"] < margin_h)
        wp_full_less = 1.0 if p == 100.0 else paired_wilcoxon_one_sided(diff_s2, alternative="less")
        wp_full_ni = 0.0 if p == 100.0 else paired_wilcoxon_one_sided(diff_s2 - (margin_h / max(len(diff_s2), 1)), alternative="less")

        # Step 3: Leave-One-Surge-Day-Out
        b_p_ns = to_block_sums(daily_loss_by_pct[p][keep_no_surge], block_days)
        b_p_ns_s2 = to_block_sums(daily_loss_by_pct[p][keep_no_surge], s2_bd)
        sup_ns = paired_block_bootstrap(b_p_ns - b_off_ns, n_boot=n_boot, seed=seed + 2000 + int(p * 10))
        ni_ns = paired_block_bootstrap(b_p_ns_s2 - b_full_ns_s2, n_boot=n_boot, seed=seed + 3000 + int(p * 10))
        ni_pass_ns = (p == 100.0) or (ni_ns["upper_95_one_sided"] < margin_h_ns)

        rows.append({
            "top_pct": p,
            "total_loss_h": float(daily_loss_by_pct[p].sum()),
            "diff_vs_off_h": sup["obs_diff_total"],
            "diff_vs_off_ci95_lo": sup["ci95_lo"],
            "diff_vs_off_ci95_hi": sup["ci95_hi"],
            "wilcoxon_p_vs_off": wp,
            "diff_vs_full_h": ni["obs_diff_total"],
            "diff_vs_full_pct": (100.0 * ni["obs_diff_total"] / max(total_full, 1e-9)),
            "diff_vs_full_ci95_lo": ni["ci95_lo"],
            "diff_vs_full_ci95_hi": ni["ci95_hi"],
            "noninf_upper95_h": ni["upper_95_one_sided"],
            "noninf_margin_h": margin_h,
            "noninf_pass": bool(ni_pass),
            "wilcoxon_p_vs_full_less": wp_full_less,
            "wilcoxon_p_vs_full_noninf": wp_full_ni,
            "nosurge_diff_vs_off_ci95_hi": sup_ns["ci95_hi"],
            "nosurge_noninf_upper95_h": ni_ns["upper_95_one_sided"],
            "nosurge_noninf_pass": bool(ni_pass_ns),
        })

    adj_p = holm_bonferroni(raw_p_sup)
    for r, pa in zip(rows, adj_p):
        r["wilcoxon_p_adj_holm"] = pa
        r["superiority_pass"] = bool((r["diff_vs_off_ci95_hi"] < 0.0) and (pa < 0.05))
        r["selected_eligible"] = bool(r["superiority_pass"] and r["noninf_pass"])

    res_df = pd.DataFrame(rows)

    # Step 3 Omnibus Friedman across all tested p% block vectors
    block_vecs = [to_block_sums(daily_loss_by_pct[p], block_days) for p in pcts]
    try:
        f_stat, f_p = stats.friedmanchisquare(*block_vecs)
    except ValueError:
        f_stat, f_p = float("nan"), float("nan")

    elig = res_df[res_df["selected_eligible"]]
    opt_p = float(elig["top_pct"].min()) if not elig.empty else 100.0
    elig_ns = res_df[(res_df["nosurge_diff_vs_off_ci95_hi"] < 0.0) & res_df["nosurge_noninf_pass"]]
    opt_p_ns = float(elig_ns["top_pct"].min()) if not elig_ns.empty else 100.0

    meta = {
        "n_days": len(base_off),
        "block_days": block_days,
        "step2_block_days": s2_bd,
        "n_blocks": len(b_off),
        "n_blocks_step2": len(b_full_s2),
        "margin_pct": margin_pct,
        "margin_h": margin_h,
        "total_loss_off_h": float(base_off.sum()),
        "total_loss_full_h": total_full,
        "friedman_stat": float(f_stat),
        "friedman_p": float(f_p),
        "surge_day_pos": surge_idx,
        "optimal_p_star": opt_p,
        "optimal_p_star_no_surge": opt_p_ns,
    }
    return res_df, meta


# =====================================================================
# 2. ML Full-1,992 Top-p% Failure Capture Computation (Streaming)
# =====================================================================
def compute_ml_top_pct_coverage(
    full_scores_path: Path, xid_path: Path, grid_meta_path: Path, pcts: tuple[float, ...] = CUTOFF_PCTS
) -> pd.DataFrame:
    """Stream integrated_5step_full_scores_5m.parquet to compute exact ML Recall@p% & XID-onset capture."""
    meta = np.load(grid_meta_path, allow_pickle=True)
    gpu_ids = [str(g) for g in meta["gpu_ids"]]
    ng = len(gpu_ids)
    gpu_index = pd.Index(gpu_ids)

    pf = pq.ParquetFile(full_scores_path)
    cols = set(pf.schema_arrow.names)
    tc = next(c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in cols)
    gc = next(c for c in ["gpu_id", "gpu_uid"] if c in cols)
    rkc = next(c for c in ["risk_rank", "rank"] if c in cols)
    has_tgt = "target_24h" in cols

    ts_col = pq.read_table(full_scores_path, columns=[tc]).column(0).to_pandas()
    ts_all = pd.to_datetime(ts_col, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    t0_ns, t_end_ns = int(ts_all.min()), int(ts_all.max())
    num_epochs = int(round((t_end_ns - t0_ns) / float(STEP_NS))) + 1
    del ts_col, ts_all

    # Load actual XID onsets inside OOF window
    xid = pq.read_table(xid_path).to_pandas()
    xtc = next(c for c in ["onset_time", "xid_time_raw", "timestamp", "start_time"] if c in xid.columns)
    xgc = next(c for c in ["gpu_id", "gpu_uid"] if c in xid.columns)
    xid["onset_ns"] = pd.to_datetime(xid[xtc], utc=True).astype("datetime64[ns, UTC]").astype("int64")
    xid["gidx"] = gpu_index.get_indexer(xid[xgc].astype(str))
    xid = xid[(xid["gidx"] >= 0) & (xid["onset_ns"] > t0_ns) & (xid["onset_ns"] <= t_end_ns + STEP_NS)].copy()
    xid["ep"] = np.clip((xid["onset_ns"] - t0_ns - 1) // STEP_NS, 0, num_epochs - 1).astype(np.int32)
    xid["nidx"] = (xid["gidx"] // 8).astype(np.int32)

    # Map each epoch with XIDs -> list of (gpu_idx, node_idx)
    xid_by_ep: dict[int, list[tuple[int, int]]] = {}
    for ep_v, g_v, n_v in zip(xid["ep"].to_numpy(), xid["gidx"].to_numpy(), xid["nidx"].to_numpy()):
        xid_by_ep.setdefault(int(ep_v), []).append((int(g_v), int(n_v)))
    n_xid_total = len(xid)

    # Stream full parquet once to accumulate: (a) target_24h hits by rank bin, (b) exact rank on XID epochs
    pos_by_rank = np.zeros(ng + 2, dtype=np.int64)
    xid_gpu_ranks: list[int] = []
    xid_node_min_ranks: list[int] = []
    ep_rank_cache: dict[int, np.ndarray] = {}

    read_cols = [tc, gc, rkc] + (["target_24h"] if has_tgt else [])
    for batch in pf.iter_batches(batch_size=2_000_000, columns=read_cols):
        ts_b = pd.to_datetime(batch.column(tc).to_pandas(), utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
        ep_b = np.rint((ts_b - t0_ns) / float(STEP_NS)).astype(np.int32)
        g_b = gpu_index.get_indexer(batch.column(gc).to_pandas().astype(str))
        r_b = batch.column(rkc).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
        ok = (ep_b >= 0) & (ep_b < num_epochs) & (g_b >= 0) & (r_b >= 1) & (r_b <= ng)
        if not ok.any():
            continue
        if has_tgt:
            y_b = batch.column("target_24h").to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
            pos_m = ok & (y_b > 0)
            if pos_m.any():
                pos_by_rank += np.bincount(r_b[pos_m], minlength=ng + 2)
        # Capture ranks only for epochs containing at least one XID event
        ep_ok, g_ok, r_ok = ep_b[ok], g_b[ok], r_b[ok]
        for ep_u in np.unique(ep_ok):
            e_int = int(ep_u)
            if e_int in xid_by_ep:
                m_e = ep_ok == ep_u
                arr = ep_rank_cache.get(e_int)
                if arr is None:
                    arr = np.full(ng, ng + 1, dtype=np.int32)
                    ep_rank_cache[e_int] = arr
                arr[g_ok[m_e]] = r_ok[m_e]

    for e_int, ev_list in xid_by_ep.items():
        arr = ep_rank_cache.get(e_int)
        if arr is None:
            for _ in ev_list:
                xid_gpu_ranks.append(ng + 1)
                xid_node_min_ranks.append(ng + 1)
        else:
            node_min = arr.reshape(ng // 8, 8).min(axis=1)
            for g_v, n_v in ev_list:
                xid_gpu_ranks.append(int(arr[g_v]))
                xid_node_min_ranks.append(int(node_min[n_v]))

    xid_gpu_ranks_arr = np.array(xid_gpu_ranks, dtype=np.int32)
    xid_node_ranks_arr = np.array(xid_node_min_ranks, dtype=np.int32)
    total_pos = int(pos_by_rank.sum())
    cum_pos = np.cumsum(pos_by_rank)

    rows = []
    for p in pcts:
        k = 0 if p <= 0.0 else min(ng, int(math.ceil(p / 100.0 * ng)))
        hits_24h = int(cum_pos[k]) if k > 0 else 0
        rec_24h = (100.0 * hits_24h / max(total_pos, 1)) if total_pos > 0 else float("nan")
        lift_24h = (rec_24h / p) if (p > 0.0 and np.isfinite(rec_24h)) else 0.0
        g_hits = int((xid_gpu_ranks_arr <= k).sum()) if k > 0 else 0
        n_hits = int((xid_node_ranks_arr <= k).sum()) if k > 0 else 0
        rows.append({
            "top_pct": p,
            "k_gpus": k,
            "ml_24h_hits": hits_24h,
            "ml_24h_recall_pct": rec_24h,
            "ml_24h_lift": lift_24h,
            "xid_onset_gpu_hits": g_hits,
            "xid_onset_gpu_capture_pct": 100.0 * g_hits / max(n_xid_total, 1),
            "xid_onset_node_hits": n_hits,
            "xid_onset_node_capture_pct": 100.0 * n_hits / max(n_xid_total, 1),
            "total_xid_onsets": n_xid_total,
        })
    return pd.DataFrame(rows)


# =====================================================================
# 3. Publication Plots ("보여줄 것만 색": Monochrome + Single Blue)
# =====================================================================
def _metric_series_gpu_s(df: pd.DataFrame, metric: str = "rollback") -> np.ndarray:
    """Return operational loss column in GPU-seconds (Junho unit standard)."""
    if metric == "rollback":
        fallback = df["checkpoint_rollback_gpu_hours"].astype(float) * 3600.0
        if "checkpoint_rollback_gpu_s" in df.columns:
            return df["checkpoint_rollback_gpu_s"].astype(float).fillna(fallback).to_numpy(dtype=float)
        return fallback.to_numpy(dtype=float)
    fallback = df["job_failure_lost_gpu_hours"].astype(float) * 3600.0
    if "job_failure_lost_gpu_s" in df.columns:
        return df["job_failure_lost_gpu_s"].astype(float).fillna(fallback).to_numpy(dtype=float)
    return fallback.to_numpy(dtype=float)


def _fmt_gpu_s(val: float, signed: bool = False) -> str:
    return f"{int(round(val)):+,d}" if signed else f"{int(round(val)):,d}"


def plot_cutoff_elbow(
    merged_df: pd.DataFrame, h_df: pd.DataFrame, meta: dict[str, Any], out_path: Path, metric: str = "rollback",
) -> None:
    df = merged_df.sort_values("top_pct").copy()
    x = np.arange(len(df))
    labels = [f"{p:g}%\n({int(k)})" for p, k in zip(df["top_pct"], df["k_gpus"])]
    m_label = "Rollback (GPU-s)" if metric == "rollback" else "Total Lost (GPU-s)"

    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))
    ax2 = ax1.twinx()

    # Right axis: ML failure capture curves (subdued charcoal & gray)
    if "ml_24h_recall_pct" in df.columns and df["ml_24h_recall_pct"].notna().any():
        ax2.plot(x, df["ml_24h_recall_pct"], color=CHARCOAL, ls="--", marker="s", ms=5, lw=1.6, label="ML 24h Fault Recall (%)")
    if "xid_onset_node_capture_pct" in df.columns and df["xid_onset_node_capture_pct"].notna().any():
        ax2.plot(x, df["xid_onset_node_capture_pct"], color=GRAY, ls=":", marker="^", ms=5, lw=1.6, label="XID Onset Same-Node Capture (%)")
    ax2.set_ylabel("ML Failure Capture Rate (%)", color=CHARCOAL, fontsize=10.5)
    ax2.set_ylim(0, 108)
    ax2.tick_params(axis="y", colors=CHARCOAL)

    # Left axis: BLOX 63-day Rollback / Lost in GPU-seconds (HERO blue line)
    y_loss = _metric_series_gpu_s(df, metric=metric)
    ax1.plot(x, y_loss, color=BLUE, lw=2.8, marker="o", ms=7.5, zorder=5, label=f"BLOX 63d {m_label} (Lower is Better)")
    for xi, yi in zip(x, y_loss):
        ax1.annotate(f"{yi/1e6:.2f}M" if yi >= 1e6 else f"{yi/1e3:.0f}k", (xi, yi),
                     textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, color=BLUE, fontweight="bold")

    # Mark optimal p* selected by Non-Inferiority test
    opt_p = meta.get("optimal_p_star", 100.0)
    match_idx = np.where(np.isclose(df["top_pct"].to_numpy(), opt_p))[0]
    if len(match_idx):
        oi = int(match_idx[0])
        ax1.axvline(oi, color=BLUE, ls="-.", lw=1.4, alpha=0.65)
        ax1.scatter([oi], [y_loss[oi]], color=BLUE, s=140, zorder=6, edgecolor="white", linewidth=1.8)
        ax1.text(oi + 0.12, max(y_loss) * 0.94, f"Selected p* = {opt_p:g}%\n(Non-Inferiority <= +{meta['margin_pct']:g}%)", color=BLUE, fontsize=9, fontweight="bold")

    ax1.set_xticks(x, labels, fontsize=9)
    ax1.set_xlabel("Active Risk Top-p% Cutoff (# of GPUs out of 1,992)", fontsize=10.5)
    ax1.set_ylabel(f"63-Day Steady-State {m_label}", color=BLUE, fontsize=10.5, fontweight="bold")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax1.tick_params(axis="y", colors=BLUE)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.set_title(f"Top-p% Risk Cutoff Elbow Curve: ML Capture vs. BLOX {m_label}", fontsize=12, fontweight="bold", pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_noninferiority_forest(h_df: pd.DataFrame, meta: dict[str, Any], out_path: Path, metric: str = "rollback") -> None:
    df = h_df.sort_values("top_pct").reset_index(drop=True)
    y = np.arange(len(df))
    opt_p = meta["optimal_p_star"]
    margin_s = meta["margin_h"]  # in GPU-s when daily series is GPU-s
    m_label = "Rollback" if metric == "rollback" else "Total Lost"

    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    x_right = max(float(df["diff_vs_full_ci95_hi"].max()), margin_s)
    x_left = min(float(df["diff_vs_full_ci95_lo"].min()), -margin_s)
    span = max(x_right - x_left, 1000.0)
    ax.axvspan(x_left - 0.12 * span, margin_s, color=BLUE_LIGHT, alpha=0.45,
               label=f"Non-Inferiority Zone (< +{meta['margin_pct']:g}%, +{_fmt_gpu_s(margin_s)} GPU-s)")
    ax.axvline(0.0, color=CHARCOAL, lw=1.2, ls="-", label="Exact Parity with Full 100%")
    ax.axvline(margin_s, color=RED_MUTED, lw=1.5, ls="--", label=f"Margin +delta (+{_fmt_gpu_s(margin_s)} GPU-s)")

    for i, r in df.iterrows():
        is_opt = math.isclose(r["top_pct"], opt_p)
        col = BLUE if is_opt else (CHARCOAL if r["noninf_pass"] else GRAY)
        lw = 2.8 if is_opt else 1.8
        ax.plot([r["diff_vs_full_ci95_lo"], r["diff_vs_full_ci95_hi"]], [i, i], color=col, lw=lw)
        ax.scatter([r["diff_vs_full_h"]], [i], color=col, s=(95 if is_opt else 55), zorder=5)
        ax.scatter([r["noninf_upper95_h"]], [i], color=col, marker="|", s=110, zorder=5)
        tag = "PASS (p*)" if is_opt else ("PASS" if r["noninf_pass"] else "FAIL")
        ax.text(r["diff_vs_full_ci95_hi"] + 0.015 * span, i, f"{_fmt_gpu_s(r['diff_vs_full_h'], signed=True)} [{tag}]",
                va="center", fontsize=8.5, color=col, fontweight=("bold" if is_opt else "normal"))

    ax.set_yticks(y, [f"Top-{p:g}%" for p in df["top_pct"]], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(x_left - 0.08 * span, x_right + 0.30 * span)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    ax.set_xlabel(f"Paired 61-Day {m_label} Difference vs. Full 100%:  {m_label}(p%) - {m_label}(100%)  [GPU-s]", fontsize=10)
    ax.set_title("Paired 3-Day Block Bootstrap Non-Inferiority Test (95% CI & 1-Sided Upper Bound)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_interaction_heatmap(cutoff_df: pd.DataFrame, out_path: Path, metric: str = "rollback") -> None:
    """Plot 2D Interaction Heatmap in GPU-seconds: Top-p% x (lambda_pack and omega_node)."""
    pcts = [5.0, 10.0, 20.0, 100.0]
    main = cutoff_df[cutoff_df["run_id"].str.startswith("CS_MAIN_", na=False)]
    lp0 = cutoff_df[cutoff_df["run_id"].str.startswith("CS_IX_lp0_", na=False)]
    lp1e2 = cutoff_df[cutoff_df["run_id"].str.startswith("CS_IX_lp1e2_", na=False)]
    w0 = cutoff_df[cutoff_df["run_id"].str.startswith("CS_IX_w0_", na=False)]
    if main.empty or (lp0.empty and w0.empty):
        return
    m_label = "Rollback (GPU-s)" if metric == "rollback" else "Total Lost (GPU-s)"

    def _row_vals(sub: pd.DataFrame) -> list[float]:
        out = []
        for p in pcts:
            m = sub[np.isclose(sub["top_pct"], p)]
            out.append(float(_metric_series_gpu_s(m, metric=metric)[0]) if not m.empty else float("nan"))
        return out

    mat_lp = np.array([_row_vals(lp0), _row_vals(main), _row_vals(lp1e2)], dtype=float)
    lp_labels = ["lp = 0 (No Pack)", "lp = 1e-3 (Default)", "lp = 1e-2 (Strong)"]

    mat_w = np.array([_row_vals(w0), _row_vals(main)], dtype=float)
    w_labels = ["omega = 0.0 (GPU Only)", "omega = 0.5 (Node+GPU)"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    for ax, mat, ylabs, title in (
        (axes[0], mat_lp, lp_labels, "Interaction A: Top-p% x Packing Weight (lambda_pack)"),
        (axes[1], mat_w, w_labels, "Interaction B: Top-p% x Node Spillover (omega)"),
    ):
        im = ax.imshow(mat, cmap="Blues", aspect="auto")
        ax.set_xticks(np.arange(len(pcts)), [f"Top-{p:g}%" for p in pcts])
        ax.set_yticks(np.arange(len(ylabs)), ylabs)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        vmin, vmax = np.nanmin(mat), np.nanmax(mat)
        mid = 0.5 * (vmin + vmax) if np.isfinite(vmin) else 0.0
        for r in range(mat.shape[0]):
            best_c = int(np.nanargmin(mat[r])) if np.isfinite(mat[r]).any() else -1
            for c in range(mat.shape[1]):
                v = mat[r, c]
                if np.isfinite(v):
                    txt = f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k"
                    txt += " *" if c == best_c else ""
                    ax.text(c, r, txt, ha="center", va="center", fontsize=9.5,
                            fontweight=("bold" if c == best_c else "normal"),
                            color=("white" if v > mid else "#0f172a"))
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=m_label)
        cbar.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):,}")
        cbar.update_ticks()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# =====================================================================
# 4. Self-Check & Main Pipeline
# =====================================================================
def run_self_check() -> None:
    print("[Self-Check] Testing 3-step hypothesis test logic on synthetic 61-day paired data...", flush=True)
    rng = np.random.default_rng(42)
    n_days = 61
    # OFF loses ~26 GPU-h/day; Full loses ~14 GPU-h/day; Top-5% loses ~14.1 (non-inferior); Top-2.5% loses ~18 (fails NI)
    base_off = rng.uniform(18.0, 34.0, size=n_days)
    full_100 = base_off * 0.55 + rng.normal(0.0, 0.5, size=n_days)
    top_5 = full_100 + rng.normal(0.05, 0.25, size=n_days)
    top_2_5 = full_100 + rng.normal(4.0, 0.5, size=n_days)
    daily = {0.0: base_off, 2.5: top_2_5, 5.0: top_5, 100.0: full_100}

    h_df, meta = run_three_step_hypothesis_tests(daily, margin_pct=3.0, block_days=3, n_boot=2000, seed=42)
    row_25 = h_df[h_df["top_pct"] == 2.5].iloc[0]
    row_5 = h_df[h_df["top_pct"] == 5.0].iloc[0]
    assert bool(row_5["superiority_pass"]) is True, "Top-5% must beat OFF"
    assert bool(row_5["noninf_pass"]) is True, "Top-5% must pass Non-Inferiority (+3%)"
    assert bool(row_25["noninf_pass"]) is False, "Top-2.5% (+4h/day) must fail Non-Inferiority"
    assert meta["optimal_p_star"] == 5.0, f"Expected p*=5.0, got {meta['optimal_p_star']}"
    assert meta["friedman_p"] < 0.001, f"Expected Friedman p < 0.001, got {meta['friedman_p']}"
    print("  [PASS] Synthetic Superiority, Non-Inferiority (+3%), Friedman & p* selection verified!", flush=True)


def load_steady_daily_series(
    sim_dir: Path, run_id: str, metric: str = "rollback", warmup_days: int = 2,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Load steady-state daily loss in GPU-seconds (Junho unit standard)."""
    tl = pd.read_csv(sim_dir / "runs" / run_id / "daily_timeline.csv").sort_values("day_idx")
    ss = tl[tl["day_idx"] >= warmup_days]
    if metric == "rollback" and "rollback_gpu_s" in ss.columns:
        vals = ss["rollback_gpu_s"].to_numpy(dtype=np.float64)
        used = "rollback_gpu_s"
    elif "lost_gpu_s" in ss.columns:
        vals = ss["lost_gpu_s"].to_numpy(dtype=np.float64)
        used = "lost_gpu_s"
    else:
        vals = ss["lost_gpu_hours"].to_numpy(dtype=np.float64) * 3600.0
        used = "lost_gpu_s (from lost_gpu_hours)"
    return vals, ss["xid_events"].to_numpy(dtype=np.float64), used


def run_analysis(
    sim_dir: Path, risk_tape_override: Path | None, margin_pct: float, block_days: int, n_boot: int,
    metric: str = "rollback", step2_block_days: int | None = None, reuse_ml: bool = False,
) -> None:
    out_dir = sim_dir / "study_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_paths(risk_tape_override)
    m_title = "롤백 (GPU초)" if metric == "rollback" else "총 손실 (GPU초)"

    report_lines = [
        "# Task 1 & Task 2 Research Study Report (Junho Unit-Aligned: GPU초 · 초)",
        "",
        f"- **주 지표**: `{m_title}` (평균 체류시간: `초`) | **비열등성 마진 (delta)**: `+{margin_pct:g}%` vs Full 100% | **블록**: `{block_days}`일 | **부트스트랩**: `{n_boot:,}`회",
        "",
    ]

    # --- Part A: Task 2 Param Study Summary + Junho Paired Comparison ---
    p_csv = sim_dir / "summary_param_study.csv"
    if p_csv.exists():
        pdf = pd.read_csv(p_csv)
        rb_s = _metric_series_gpu_s(pdf, "rollback")
        tot_s = _metric_series_gpu_s(pdf, "total_lost")
        report_lines.extend([
            "## 1. Task 2: Single-Stage Linear OR vs. Junho-Style Comparator & 3-Param Sweep",
            "",
            "| Run ID | Policy | ω (Node) | β (Defer) | λ_pack | Preempt | 롤백 (GPU초) | 총 손실 (GPU초) | 피격 (≥8) | 보류 | 평균 체류 (초) |",
            "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for idx, r in enumerate(pdf.itertuples()):
            report_lines.append(
                f"| `{r.run_id}` | {r.policy_name} | {r.omega_node:.2f} | {r.beta_risk:.2f} | {r.lambda_pack:g} | "
                f"{r.preemption_mode} | **{_fmt_gpu_s(rb_s[idx])}** | {_fmt_gpu_s(tot_s[idx])} | "
                f"{int(r.active_xid_job_interruptions)} ({int(r.large_job_interruptions_ge8)}) | {int(r.soft_deferral_count)} | {r.mean_jct_s:,.3f} |"
            )
        report_lines.append("")
        for a_id, b_id, label in (
            ("PS_B000_NoDefer", "PS_B1_Junho_NonPreempt", "Single-Stage (beta=0) vs. Junho-Style (Non-Preempt)"),
            ("PS_S0_SingleStage_Default", "PS_B1_Junho_NonPreempt", "Single-Stage (Default) vs. Junho-Style (Non-Preempt)"),
            ("PS_S1_SingleStage_Preempt", "PS_B2_Junho_Preempt", "Single-Stage (Preempt) vs. Junho-Style (Preempt LAS)"),
        ):
            pa, pb = sim_dir / "runs" / a_id / "daily_timeline.csv", sim_dir / "runs" / b_id / "daily_timeline.csv"
            if pa.exists() and pb.exists():
                both_rb = metric == "rollback" and all("rollback_gpu_s" in pd.read_csv(p, nrows=0).columns for p in (pa, pb))
                pair_m = "rollback" if both_rb else "total_lost"
                la, _, used = load_steady_daily_series(sim_dir, a_id, metric=pair_m)
                lb, _, _ = load_steady_daily_series(sim_dir, b_id, metric=pair_m)
                res_ab = paired_block_bootstrap(to_block_sums(la - lb, block_days), n_boot=n_boot)
                report_lines.append(
                    f"- **{label}** (`{used}`): Δ = `{_fmt_gpu_s(res_ab['obs_diff_total'], signed=True)} GPU초` "
                    f"(3일 블록 95% CI: `[{_fmt_gpu_s(res_ab['ci95_lo'], signed=True)}, {_fmt_gpu_s(res_ab['ci95_hi'], signed=True)}]`)"
                )
        report_lines.append("")

    # --- Part B: Task 1 Top-p% Cutoff Sweep + ML Capture + 3-Step Hypothesis Tests ---
    c_csv = sim_dir / "summary_cutoff_study.csv"
    if c_csv.exists():
        cdf = pd.read_csv(c_csv)
        main_c = cdf[cdf["run_id"].str.startswith("CS_MAIN_", na=False)].sort_values("top_pct").copy()

        cached_ml_csv = out_dir / "ml_vs_sim_top_pct.csv"
        if reuse_ml and cached_ml_csv.exists():
            ml_cols = [c for c in ["top_pct", "k_gpus", "ml_24h_hits", "ml_24h_recall_pct", "ml_24h_lift", "xid_onset_gpu_hits", "xid_onset_gpu_capture_pct", "xid_onset_node_hits", "xid_onset_node_capture_pct", "total_xid_onsets"] if c in pd.read_csv(cached_ml_csv, nrows=0).columns]
            ml_df = pd.read_csv(cached_ml_csv, usecols=ml_cols).drop_duplicates("top_pct")
            merged = pd.merge(ml_df, main_c, on="top_pct", how="outer").sort_values("top_pct")
        elif paths["full_scores"] and paths["xid_onsets"] and paths["grid_meta"]:
            print(f"[Analyze] Computing ML Top-p% coverage from {paths['full_scores'].name}...", flush=True)
            pcts_all = tuple(sorted(set(CUTOFF_PCTS) | set(float(p) for p in main_c["top_pct"].tolist())))
            ml_df = compute_ml_top_pct_coverage(paths["full_scores"], paths["xid_onsets"], paths["grid_meta"], pcts=pcts_all)
            merged = pd.merge(ml_df, main_c, on="top_pct", how="outer").sort_values("top_pct")
        else:
            merged = main_c.copy()
            merged["k_gpus"] = merged["top_pct"].apply(lambda p: 0 if p <= 0 else int(math.ceil(p / 100.0 * NUM_GPUS_DEFAULT)))
        merged["rollback_gpu_s"] = _metric_series_gpu_s(merged, "rollback")
        merged["total_lost_gpu_s"] = _metric_series_gpu_s(merged, "total_lost")
        merged.to_csv(out_dir / "ml_vs_sim_top_pct.csv", index=False)

        daily_map: dict[float, np.ndarray] = {}
        xid_daily: np.ndarray | None = None
        used_col = ""
        all_have_rb = metric == "rollback" and all(
            "rollback_gpu_s" in pd.read_csv(sim_dir / "runs" / str(r.run_id) / "daily_timeline.csv", nrows=0).columns
            for r in main_c.itertuples()
        )
        eff_daily_metric = "rollback" if all_have_rb else "total_lost"
        for r in main_c.itertuples():
            dl, dx, used_col = load_steady_daily_series(sim_dir, str(r.run_id), metric=eff_daily_metric)
            daily_map[float(r.top_pct)] = dl
            if xid_daily is None:
                xid_daily = dx

        h_df, meta = run_three_step_hypothesis_tests(
            daily_map, xid_daily, margin_pct=margin_pct, block_days=block_days,
            step2_block_days=step2_block_days, n_boot=n_boot,
        )
        h_df.to_csv(out_dir / "hypothesis_tests.csv", index=False)

        plot_cutoff_elbow(merged, h_df, meta, out_dir / "fig_cutoff_elbow.png", metric=metric)
        plot_noninferiority_forest(h_df, meta, out_dir / "fig_noninferiority_forest.png", metric=metric)
        plot_interaction_heatmap(cdf, out_dir / "fig_param_cutoff_heatmap.png", metric=metric)

        report_lines.extend([
            "## 2. Task 1: Top-p% Cutoff — ML 포착률 vs. BLOX 운영 지표 (단위: GPU초 · 초)",
            "",
            "| Top-p% | GPUs | ML 24h Recall | ML Lift | XID 직전 (GPU / 노드) | 롤백 (GPU초) | 총 손실 (GPU초) | 피격 (≥8) | 평균 체류 (초) |",
            "| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |",
        ])
        for r in merged.itertuples():
            rec_s = f"{r.ml_24h_recall_pct:.2f}%" if hasattr(r, "ml_24h_recall_pct") and np.isfinite(r.ml_24h_recall_pct) else "-"
            lift_s = f"{r.ml_24h_lift:.2f}x" if hasattr(r, "ml_24h_lift") and np.isfinite(r.ml_24h_lift) else "-"
            xid_s = (f"{r.xid_onset_gpu_capture_pct:.1f}% / {r.xid_onset_node_capture_pct:.1f}%"
                     if hasattr(r, "xid_onset_gpu_capture_pct") and np.isfinite(r.xid_onset_gpu_capture_pct) else "-")
            report_lines.append(
                f"| **{r.top_pct:g}%** | {int(r.k_gpus)} | {rec_s} | {lift_s} | {xid_s} | "
                f"**{_fmt_gpu_s(r.rollback_gpu_s)}** | {_fmt_gpu_s(r.total_lost_gpu_s)} | "
                f"{int(r.active_xid_job_interruptions)} ({int(r.large_job_interruptions_ge8)}) | {r.mean_jct_s:,.3f} |"
            )

        report_lines.extend([
            "",
            f"## 3. 3단계 통계 가설검정 결과 (일별 시계열 기준: `{used_col}`, 단위: GPU초)",
            "",
            f"- **Step 3 Friedman 전체 검정** ({meta['n_blocks']}블록 × {len(daily_map)}구간): `χ² = {meta['friedman_stat']:.2f}`, `p = {meta['friedman_p']:.3e}`",
            f"- **최종 선정 최적 컷오프 (`p*`)**: **`Top-{meta['optimal_p_star']:g}%`** (최악 폭증일 제외 `p*`: **`Top-{meta['optimal_p_star_no_surge']:g}%`**)",
            "",
            "| Top-p% | Δ vs OFF (GPU초, 95% CI) | Wilcoxon p_adj | Step 1 (우월성) | Δ vs Full 100% (GPU초, 95% CI) | 단측 95% 상한 | Step 2 (비열등 ≤ +3%) | 폭증일 제외 |",
            "| ---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: |",
        ])
        for r in h_df.itertuples():
            report_lines.append(
                f"| **{r.top_pct:g}%** | {_fmt_gpu_s(r.diff_vs_off_h, signed=True)} `[{_fmt_gpu_s(r.diff_vs_off_ci95_lo, signed=True)}, {_fmt_gpu_s(r.diff_vs_off_ci95_hi, signed=True)}]` | "
                f"{r.wilcoxon_p_adj_holm:.4f} | {'PASS' if r.superiority_pass else 'FAIL'} | "
                f"{_fmt_gpu_s(r.diff_vs_full_h, signed=True)} ({r.diff_vs_full_pct:+.2f}%) `[{_fmt_gpu_s(r.diff_vs_full_ci95_lo, signed=True)}, {_fmt_gpu_s(r.diff_vs_full_ci95_hi, signed=True)}]` | "
                f"{_fmt_gpu_s(r.noninf_upper95_h, signed=True)} | **{'PASS' if r.noninf_pass else 'FAIL'}** | {'PASS' if r.nosurge_noninf_pass else 'FAIL'} |"
            )

    rep_path = out_dir / "CUTOFF_AND_PARAM_STUDY_REPORT.md"
    rep_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[Done] Report & plots written to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Task 1 (Top-p% Cutoff + Hypothesis Tests) & Task 2 (Single-Stage Params)")
    parser.add_argument("--self-check", action="store_true", help="Run synthetic unit tests on statistical procedures")
    parser.add_argument("--sim-dir", type=Path, default=PROJECT_ROOT / "outputs" / "simulator")
    parser.add_argument("--risk-tape", type=Path, default=None, help="Path to integrated_5step_full_scores_5m.parquet")
    parser.add_argument("--metric", choices=["rollback", "total_lost"], default="rollback", help="Primary metric in GPU-s (default: rollback, Junho standard)")
    parser.add_argument("--margin-pct", type=float, default=3.0, help="Non-inferiority margin in percent vs Full 100 percent (default 3.0)")
    parser.add_argument("--block-days", type=int, default=3, help="Consecutive days per block for Step 1 paired bootstrap (default 3)")
    parser.add_argument("--step2-block-days", type=int, default=None, help="Consecutive days per block for Step 2 vs Full 100 (set 1 for all 61 paired days)")
    parser.add_argument("--reuse-ml", action="store_true", help="Reuse existing ml_vs_sim_top_pct.csv ML columns for fast re-testing")
    parser.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
        return
    run_analysis(
        args.sim_dir, args.risk_tape, args.margin_pct, args.block_days, args.n_boot,
        metric=args.metric, step2_block_days=args.step2_block_days, reuse_ml=args.reuse_ml,
    )


if __name__ == "__main__":
    main()
