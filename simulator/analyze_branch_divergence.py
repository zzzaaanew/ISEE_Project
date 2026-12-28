"""Track A Analyzer: Fusion vs. Branch 1 (and Branch 2) Placement Divergence Case Study.

Consumes outputs from:
  python simulator/run_blox_simulator.py --mode branch_compare --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max

Produces (under outputs/simulator/branch_analysis/):
  - branch_summary_comparison.csv
  - paired_branch_tests.csv
  - placement_divergence_funnel.csv
  - case_study_divergent_hits.csv
  - BRANCH_DIVERGENCE_REPORT.md
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
PARENT_ROOT = PROJECT_ROOT.parent
STEP_NS = 300 * 1_000_000_000
GPUS_PER_NODE = 8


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


def paired_daily_bootstrap(diff: np.ndarray, n_boot: int = 10_000, seed: int = 20261226) -> dict[str, float]:
    """Paired 61-day bootstrap on sum(L_d(A) - L_d(B)) plus one-sided Wilcoxon p-value."""
    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    obs = float(d.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bt = d[idx].sum(axis=1)
    lo, hi = np.quantile(bt, [0.025, 0.975])
    nz = d[np.abs(d) > 1e-12]
    if len(nz) > 0:
        try:
            wp_less = float(stats.wilcoxon(nz, alternative="less", zero_method="wilcox").pvalue)
            wp_two = float(stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
        except ValueError:
            wp_less, wp_two = 1.0, 1.0
    else:
        wp_less, wp_two = 1.0, 1.0
    return {
        "obs_diff_gpu_s": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_boot_a_better": float((bt < 0.0).mean()),
        "wilcoxon_p_less": wp_less,
        "wilcoxon_p_two_sided": wp_two,
        "nonzero_days": int(len(nz)),
    }


def load_daily_rollback_s(sim_dir: Path, run_id: str, warmup_days: int = 2) -> np.ndarray:
    tl = pd.read_csv(sim_dir / "runs" / run_id / "daily_timeline.csv").sort_values("day_idx")
    ss = tl[tl["day_idx"] >= warmup_days]
    if "rollback_gpu_s" in ss.columns:
        return ss["rollback_gpu_s"].to_numpy(dtype=np.float64)
    if "lost_gpu_s" in ss.columns:
        return ss["lost_gpu_s"].to_numpy(dtype=np.float64)
    return ss["lost_gpu_hours"].to_numpy(dtype=np.float64) * 3600.0


def stream_ml_and_case_epochs(
    full_scores_path: Path, xid_path: Path, grid_meta_path: Path, target_epochs: set[int],
) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]], int, list[str]]:
    """One streaming pass: compute ML Top-5%/Top-50% coverage for b1/b2/fused AND cache scores at target_epochs."""
    meta = np.load(grid_meta_path, allow_pickle=True)
    gpu_ids = [str(g) for g in meta["gpu_ids"]]
    ng = len(gpu_ids)
    gpu_index = pd.Index(gpu_ids)

    pf = pq.ParquetFile(full_scores_path)
    cols = set(pf.schema_arrow.names)
    tc = next(c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in cols)
    gc = next(c for c in ["gpu_id", "gpu_uid"] if c in cols)
    score_cols = [c for c in ("b1_risk", "b2_risk", "fused_risk") if c in cols]
    has_tgt = "target_24h" in cols
    has_rk = "risk_rank" in cols

    ts_col = pq.read_table(full_scores_path, columns=[tc]).column(0).to_pandas()
    ts_all = pd.to_datetime(ts_col, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    t0_ns, t_end_ns = int(ts_all.min()), int(ts_all.max())
    num_epochs = int(round((t_end_ns - t0_ns) / float(STEP_NS))) + 1
    del ts_col, ts_all

    xid = pq.read_table(xid_path).to_pandas()
    xtc = next(c for c in ["onset_time", "xid_time_raw", "timestamp", "start_time"] if c in xid.columns)
    xgc = next(c for c in ["gpu_id", "gpu_uid"] if c in xid.columns)
    xid["onset_ns"] = pd.to_datetime(xid[xtc], utc=True).astype("datetime64[ns, UTC]").astype("int64")
    xid["gidx"] = gpu_index.get_indexer(xid[xgc].astype(str))
    xid = xid[(xid["gidx"] >= 0) & (xid["onset_ns"] > t0_ns) & (xid["onset_ns"] <= t_end_ns + STEP_NS)].copy()
    xid["ep"] = np.clip((xid["onset_ns"] - t0_ns - 1) // STEP_NS, 0, num_epochs - 1).astype(np.int32)
    xid["nidx"] = (xid["gidx"] // GPUS_PER_NODE).astype(np.int32)
    xid_by_ep: dict[int, list[tuple[int, int]]] = {}
    for ep_v, g_v, n_v in zip(xid["ep"].to_numpy(), xid["gidx"].to_numpy(), xid["nidx"].to_numpy()):
        xid_by_ep.setdefault(int(ep_v), []).append((int(g_v), int(n_v)))
    n_xid_total = len(xid)

    # Full dense matrices needed to rank each epoch accurately for b1_risk / b2_risk / fused_risk
    mats = {c: np.zeros((num_epochs, ng), dtype=np.float32) for c in score_cols}
    fused_rk_mat = np.full((num_epochs, ng), ng + 1, dtype=np.uint16) if has_rk else None
    tgt_mat = np.zeros((num_epochs, ng), dtype=np.uint8) if has_tgt else None

    read_cols = [tc, gc] + score_cols + (["risk_rank"] if has_rk else []) + (["target_24h"] if has_tgt else [])
    for batch in pf.iter_batches(batch_size=2_000_000, columns=read_cols):
        ts_b = pd.to_datetime(batch.column(tc).to_pandas(), utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
        ep_b = np.rint((ts_b - t0_ns) / float(STEP_NS)).astype(np.int32)
        g_b = gpu_index.get_indexer(batch.column(gc).to_pandas().astype(str))
        ok = (ep_b >= 0) & (ep_b < num_epochs) & (g_b >= 0)
        if not ok.any():
            continue
        ep_ok, g_ok = ep_b[ok], g_b[ok]
        for sc in score_cols:
            v_b = batch.column(sc).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)[ok]
            fin = np.isfinite(v_b)
            mats[sc][ep_ok[fin], g_ok[fin]] = v_b[fin]
        if fused_rk_mat is not None:
            fused_rk_mat[ep_ok, g_ok] = batch.column("risk_rank").to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)[ok]
        if tgt_mat is not None:
            tgt_mat[ep_ok, g_ok] = batch.column("target_24h").to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)[ok]

    k5 = int(math.ceil(0.05 * ng))
    k50 = int(math.ceil(0.50 * ng))
    total_pos = int(tgt_mat.sum()) if tgt_mat is not None else 0

    ml_rows: list[dict[str, Any]] = []
    epoch_cache: dict[int, dict[str, np.ndarray]] = {ep: {} for ep in target_epochs if 0 <= ep < num_epochs}

    for sc in score_cols:
        mat = mats[sc]
        if sc == "fused_risk" and fused_rk_mat is not None:
            rmat = fused_rk_mat
        else:
            rmat = np.empty((num_epochs, ng), dtype=np.uint16)
            for ep in range(num_epochs):
                ord_g = np.argsort(-mat[ep], kind="stable")
                rmat[ep, ord_g] = np.arange(1, ng + 1, dtype=np.uint16)

        for ep in list(epoch_cache.keys()):
            epoch_cache[ep][f"{sc}_val"] = mat[ep].copy()
            epoch_cache[ep][f"{sc}_rk"] = rmat[ep].copy()

        # Recall@5% and Recall@50% (active non-zero AND rank <= k)
        rec5 = rec50 = float("nan")
        if tgt_mat is not None and total_pos > 0:
            hits5 = int(((tgt_mat > 0) & (rmat <= k5) & (mat > 0.0)).sum())
            hits50 = int(((tgt_mat > 0) & (rmat <= k50) & (mat > 0.0)).sum())
            rec5 = 100.0 * hits5 / total_pos
            rec50 = 100.0 * hits50 / total_pos

        g_h5 = n_h5 = g_h50 = n_h50 = 0
        for e_int, ev_list in xid_by_ep.items():
            row_v = mat[e_int]
            row_r = rmat[e_int]
            act5 = (row_r <= k5) & (row_v > 0.0)
            act50 = (row_r <= k50) & (row_v > 0.0)
            n_act5 = act5.reshape(ng // GPUS_PER_NODE, GPUS_PER_NODE).any(axis=1)
            n_act50 = act50.reshape(ng // GPUS_PER_NODE, GPUS_PER_NODE).any(axis=1)
            for g_v, n_v in ev_list:
                g_h5 += int(act5[g_v])
                n_h5 += int(n_act5[n_v])
                g_h50 += int(act50[g_v])
                n_h50 += int(n_act50[n_v])

        ml_rows.append({
            "score_col": sc,
            "ml_24h_recall_p5_pct": rec5,
            "ml_24h_lift_p5": (rec5 / 5.0) if np.isfinite(rec5) else float("nan"),
            "ml_24h_recall_p50_pct": rec50,
            "ml_24h_lift_p50": (rec50 / 50.0) if np.isfinite(rec50) else float("nan"),
            "xid_gpu_cap_p5_pct": 100.0 * g_h5 / max(n_xid_total, 1),
            "xid_node_cap_p5_pct": 100.0 * n_h5 / max(n_xid_total, 1),
            "xid_gpu_cap_p50_pct": 100.0 * g_h50 / max(n_xid_total, 1),
            "xid_node_cap_p50_pct": 100.0 * n_h50 / max(n_xid_total, 1),
            "total_xid_onsets": n_xid_total,
        })
        del rmat
    return pd.DataFrame(ml_rows), epoch_cache, t0_ns, gpu_ids


def build_divergence_funnel(b1_jobs: pd.DataFrame, fu_jobs: pd.DataFrame) -> pd.DataFrame:
    """Decompose all 137,295 steady-state jobs into placement agreement vs. operational loss difference."""
    m = pd.merge(
        b1_jobs[["job_id", "gpu_demand", "first_launch_nodes", "first_launch_gpus", "rollback_gpu_s", "total_lost_gpu_s"]],
        fu_jobs[["job_id", "first_launch_nodes", "first_launch_gpus", "rollback_gpu_s", "total_lost_gpu_s"]],
        on="job_id", suffixes=("_b1", "_fu"), how="inner",
    )
    m["diff_nodes"] = m["first_launch_nodes_b1"] != m["first_launch_nodes_fu"]
    m["diff_gpus"] = m["first_launch_gpus_b1"] != m["first_launch_gpus_fu"]
    m["b1_hit"] = m["rollback_gpu_s_b1"] > 0.0
    m["fu_hit"] = m["rollback_gpu_s_fu"] > 0.0

    rows = []
    for scope, sub in (
        ("All Jobs", m),
        ("Small (<8 GPU)", m[m["gpu_demand"] < 8]),
        ("Large Gang (>=8 GPU)", m[m["gpu_demand"] >= 8]),
    ):
        n_tot = len(sub)
        n_same = int((~sub["diff_nodes"]).sum())
        n_diff = int(sub["diff_nodes"].sum())
        dsub = sub[sub["diff_nodes"]]
        d_zero = dsub[(~dsub["b1_hit"]) & (~dsub["fu_hit"])]
        d_fu_won = dsub[dsub["b1_hit"] & (~dsub["fu_hit"])]
        d_b1_won = dsub[(~dsub["b1_hit"]) & dsub["fu_hit"]]
        d_both = dsub[dsub["b1_hit"] & dsub["fu_hit"]]
        s_hits = sub[(~sub["diff_nodes"]) & (sub["b1_hit"] | sub["fu_hit"])]
        rows.append({
            "scope": scope,
            "total_jobs": n_tot,
            "same_nodes_jobs": n_same,
            "same_nodes_pct": 100.0 * n_same / max(n_tot, 1),
            "diff_nodes_jobs": n_diff,
            "diff_nodes_pct": 100.0 * n_diff / max(n_tot, 1),
            "diff_zero_loss_jobs": len(d_zero),
            "diff_zero_loss_pct_of_diff": 100.0 * len(d_zero) / max(n_diff, 1),
            "diff_nonzero_jobs": len(d_fu_won) + len(d_b1_won) + len(d_both),
            "fusion_won_jobs": len(d_fu_won),
            "fusion_won_saved_rb_gpu_s": float(d_fu_won["rollback_gpu_s_b1"].sum()),
            "b1_won_jobs": len(d_b1_won),
            "b1_won_saved_rb_gpu_s": float(d_b1_won["rollback_gpu_s_fu"].sum()),
            "both_hit_diff_jobs": len(d_both),
            "both_hit_net_saved_rb_gpu_s": float((d_both["rollback_gpu_s_b1"] - d_both["rollback_gpu_s_fu"]).sum()),
            "same_nodes_hit_jobs": len(s_hits),
            "same_nodes_net_saved_rb_gpu_s": float((s_hits["rollback_gpu_s_b1"] - s_hits["rollback_gpu_s_fu"]).sum()),
            "total_net_saved_rb_gpu_s": float((sub["rollback_gpu_s_b1"] - sub["rollback_gpu_s_fu"]).sum()),
        })
    return pd.DataFrame(rows)


def _node_stats_at_epoch(ep_data: dict[str, np.ndarray], sc: str, gpu_idx: int, node_idx: int, k_cut: int) -> dict[str, Any]:
    vals = ep_data[f"{sc}_val"]
    rks = ep_data[f"{sc}_rk"]
    base = node_idx * GPUS_PER_NODE
    n_vals = vals[base : base + GPUS_PER_NODE]
    n_rks = rks[base : base + GPUS_PER_NODE]
    active_vals = np.where(n_rks <= k_cut, n_vals, np.float32(0.0))
    return {
        "gpu_risk": float(vals[gpu_idx]),
        "gpu_rank": int(rks[gpu_idx]),
        "node_raw_max": float(n_vals.max()),
        "node_active_max": float(active_vals.max()),
        "node_min_rank": int(n_rks.min()),
        "node_in_top50": bool(active_vals.max() > 0.0),
    }


def _nodes_max_active(ep_data: dict[str, np.ndarray], sc: str, nodes_str: str, k_cut: int) -> float:
    if not nodes_str:
        return 0.0
    vals = ep_data[f"{sc}_val"]
    rks = ep_data[f"{sc}_rk"]
    mx = 0.0
    for tok in str(nodes_str).split(","):
        tok = tok.strip()
        if not tok:
            continue
        ni = int(tok)
        base = ni * GPUS_PER_NODE
        act = np.where(rks[base : base + GPUS_PER_NODE] <= k_cut, vals[base : base + GPUS_PER_NODE], np.float32(0.0))
        mx = max(mx, float(act.max()))
    return mx


def run_self_check() -> None:
    print("[Self-Check] Verifying branch divergence funnel & paired 61-day bootstrap...", flush=True)
    b1 = pd.DataFrame({
        "job_id": ["j1", "j2", "j3", "j4"],
        "gpu_demand": [8, 8, 1, 16],
        "first_launch_nodes": ["0", "1", "2", "3,4"],
        "first_launch_gpus": ["0,1", "8,9", "16", "24,32"],
        "rollback_gpu_s": [36000.0, 0.0, 0.0, 0.0],
        "total_lost_gpu_s": [40800.0, 0.0, 0.0, 0.0],
    })
    fu = pd.DataFrame({
        "job_id": ["j1", "j2", "j3", "j4"],
        "first_launch_nodes": ["5", "6", "2", "7,8"],
        "first_launch_gpus": ["40,41", "48,49", "16", "56,64"],
        "rollback_gpu_s": [0.0, 12000.0, 0.0, 0.0],
        "total_lost_gpu_s": [0.0, 16800.0, 0.0, 0.0],
    })
    f = build_divergence_funnel(b1, fu)
    all_r = f[f["scope"] == "All Jobs"].iloc[0]
    assert int(all_r["diff_nodes_jobs"]) == 3 and int(all_r["fusion_won_jobs"]) == 1 and int(all_r["b1_won_jobs"]) == 1
    assert abs(float(all_r["total_net_saved_rb_gpu_s"]) - 24000.0) < 1e-6
    bt = paired_daily_bootstrap(np.full(61, -1000.0), n_boot=1000, seed=42)
    assert bt["ci95_hi"] < 0.0 and bt["wilcoxon_p_less"] < 0.001
    print("  [PASS] Branch divergence funnel & paired bootstrap verified!", flush=True)


def run_analysis(sim_dir: Path, risk_tape_override: Path | None, n_boot: int = 10_000) -> None:
    out_dir = sim_dir / "branch_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_paths(risk_tape_override)

    bc_csv = sim_dir / "summary_branch_compare.csv"
    if not bc_csv.exists():
        raise FileNotFoundError(f"Missing {bc_csv}. Run: python simulator/run_blox_simulator.py --mode branch_compare --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max")
    bc_df = pd.read_csv(bc_csv)

    # Load job outcomes & hit events for Fusion Top-50% vs Branch 1 Top-50%
    b1_jobs = pd.read_parquet(sim_dir / "runs" / "BC_B1_p50" / "job_outcomes.parquet")
    fu_jobs = pd.read_parquet(sim_dir / "runs" / "BC_FUSION_p50" / "job_outcomes.parquet")
    b1_hits = pd.read_csv(sim_dir / "runs" / "BC_B1_p50" / "hit_events.csv") if (sim_dir / "runs" / "BC_B1_p50" / "hit_events.csv").exists() else pd.DataFrame()
    fu_hits = pd.read_csv(sim_dir / "runs" / "BC_FUSION_p50" / "hit_events.csv") if (sim_dir / "runs" / "BC_FUSION_p50" / "hit_events.csv").exists() else pd.DataFrame()

    # 1. Placement Divergence Funnel across all 137,295 steady-state jobs
    funnel_df = build_divergence_funnel(b1_jobs, fu_jobs)
    funnel_df.to_csv(out_dir / "placement_divergence_funnel.csv", index=False)

    # Identify all jobs where Fusion and Branch 1 had different rollback
    jm = pd.merge(
        b1_jobs[["job_id", "gpu_demand", "duration_s", "first_launch_epoch", "first_launch_nodes", "rollback_gpu_s", "total_lost_gpu_s"]],
        fu_jobs[["job_id", "first_launch_epoch", "first_launch_nodes", "rollback_gpu_s", "total_lost_gpu_s"]],
        on="job_id", suffixes=("_b1", "_fu"),
    )
    div_hit_jobs = jm[np.abs(jm["rollback_gpu_s_b1"] - jm["rollback_gpu_s_fu"]) > 1e-6].copy()

    # Collect all launch epochs we need risk scores for
    b1_hit_by_job = {str(jid): grp.iloc[0] for jid, grp in b1_hits.groupby("job_id")} if not b1_hits.empty else {}
    fu_hit_by_job = {str(jid): grp.iloc[0] for jid, grp in fu_hits.groupby("job_id")} if not fu_hits.empty else {}
    target_epochs: set[int] = set()
    for r in div_hit_jobs.itertuples():
        jid = str(r.job_id)
        if jid in b1_hit_by_job:
            target_epochs.add(int(b1_hit_by_job[jid]["launch_epoch"]))
        if jid in fu_hit_by_job:
            target_epochs.add(int(fu_hit_by_job[jid]["launch_epoch"]))
        if int(r.first_launch_epoch_b1) >= 0:
            target_epochs.add(int(r.first_launch_epoch_b1))
        if int(r.first_launch_epoch_fu) >= 0:
            target_epochs.add(int(r.first_launch_epoch_fu))

    # 2. Stream full parquet once for ML coverage + exact risk scores on divergent case epochs
    assert paths["full_scores"] and paths["xid_onsets"] and paths["grid_meta"], "Missing parquet/xid/grid_meta inputs."
    print(f"[BranchAnalyzer] Streaming {paths['full_scores'].name} (caching {len(target_epochs)} divergent launch epochs)...", flush=True)
    ml_df, ep_cache, t0_ns, gpu_ids = stream_ml_and_case_epochs(
        paths["full_scores"], paths["xid_onsets"], paths["grid_meta"], target_epochs,
    )
    k50 = int(math.ceil(0.50 * len(gpu_ids)))

    # Merge summary comparison table
    col_map = {"BC_B1_p50": "b1_risk", "BC_B2_p50": "b2_risk", "BC_FUSION_p50": "fused_risk",
               "BC_B1_p100": "b1_risk", "BC_FUSION_p100": "fused_risk"}
    bc_df["score_col"] = bc_df["run_id"].map(col_map)
    comp_df = pd.merge(bc_df, ml_df, on="score_col", how="left")
    comp_df["rollback_gpu_s"] = comp_df["checkpoint_rollback_gpu_hours"].astype(float) * 3600.0
    comp_df["total_lost_gpu_s"] = comp_df["job_failure_lost_gpu_hours"].astype(float) * 3600.0
    off_rb = float(comp_df.loc[comp_df["run_id"] == "BC_OFF", "rollback_gpu_s"].iloc[0])
    comp_df["rollback_reduction_pct_vs_off"] = 100.0 * (off_rb - comp_df["rollback_gpu_s"]) / max(off_rb, 1e-9)
    comp_df.to_csv(out_dir / "branch_summary_comparison.csv", index=False)

    # 3. Paired 61-day bootstrap on pure rollback_gpu_s
    pair_rows = []
    for a_id, b_id, label in (
        ("BC_FUSION_p50", "BC_OFF", "Fusion Top-50% vs. Risk OFF"),
        ("BC_B1_p50", "BC_OFF", "Branch 1 Top-50% vs. Risk OFF"),
        ("BC_B2_p50", "BC_OFF", "Branch 2 Top-50% vs. Risk OFF"),
        ("BC_FUSION_p50", "BC_B1_p50", "Fusion Top-50% vs. Branch 1 Top-50%"),
        ("BC_FUSION_p50", "BC_B2_p50", "Fusion Top-50% vs. Branch 2 Top-50%"),
        ("BC_FUSION_p100", "BC_B1_p100", "Fusion Top-100% vs. Branch 1 Top-100%"),
    ):
        pa = sim_dir / "runs" / a_id / "daily_timeline.csv"
        pb = sim_dir / "runs" / b_id / "daily_timeline.csv"
        if pa.exists() and pb.exists():
            da = load_daily_rollback_s(sim_dir, a_id)
            db = load_daily_rollback_s(sim_dir, b_id)
            res = paired_daily_bootstrap(da - db, n_boot=n_boot)
            pair_rows.append({"comparison": label, "run_a": a_id, "run_b": b_id, **res})
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "paired_branch_tests.csv", index=False)

    # 4. Enrich every divergent hit case with exact launch-epoch b1/b2/fused scores & ranks
    case_rows = []
    for r in div_hit_jobs.itertuples():
        jid = str(r.job_id)
        b1_rb, fu_rb = float(r.rollback_gpu_s_b1), float(r.rollback_gpu_s_fu)
        if b1_rb > 0 and fu_rb == 0:
            winner = "Fusion_Won"
            ev = b1_hit_by_job.get(jid)
            winner_nodes = str(r.first_launch_nodes_fu)
            win_sc = "fused_risk"
        elif fu_rb > 0 and b1_rb == 0:
            winner = "Branch1_Won"
            ev = fu_hit_by_job.get(jid)
            winner_nodes = str(r.first_launch_nodes_b1)
            win_sc = "b1_risk"
        else:
            winner = "Both_Hit"
            ev = b1_hit_by_job.get(jid) if b1_rb >= fu_rb else fu_hit_by_job.get(jid)
            winner_nodes = str(r.first_launch_nodes_fu if fu_rb <= b1_rb else r.first_launch_nodes_b1)
            win_sc = "fused_risk" if fu_rb <= b1_rb else "b1_risk"
        if ev is None:
            continue
        lep = int(ev["launch_epoch"])
        vg = int(ev["victim_gpu"])
        vn = int(ev["victim_node"])
        onset_s = float(ev["onset_s"])
        lead_min = (onset_s - lep * 300.0) / 60.0
        l_ts = pd.to_datetime(t0_ns + lep * STEP_NS, unit="ns", utc=True).strftime("%Y-%m-%d %H:%M")
        h_ts = pd.to_datetime(t0_ns + int(round(onset_s * 1e9)), unit="ns", utc=True).strftime("%Y-%m-%d %H:%M")

        epd = ep_cache.get(lep, {})
        b1s = _node_stats_at_epoch(epd, "b1_risk", vg, vn, k50) if "b1_risk_val" in epd else {}
        b2s = _node_stats_at_epoch(epd, "b2_risk", vg, vn, k50) if "b2_risk_val" in epd else {}
        fus = _node_stats_at_epoch(epd, "fused_risk", vg, vn, k50) if "fused_risk_val" in epd else {}
        alt_risk = _nodes_max_active(epd, win_sc, winner_nodes, k50) if f"{win_sc}_val" in epd else float("nan")

        if winner == "Fusion_Won":
            if (not b1s.get("node_in_top50", False)) and fus.get("node_in_top50", False):
                mech = "Boundary_Cross_B2_Promoted_Node_Into_Top50" if b2s.get("node_in_top50", False) else "Boundary_Cross_Fusion_Into_Top50"
            elif b1s.get("node_in_top50", False) and fus.get("node_in_top50", False):
                mech = "Both_Top50_Fusion_Higher_Priority_Avoidance"
            else:
                mech = "Upstream_Cluster_State_Divergence"
        elif winner == "Branch1_Won":
            if b1s.get("node_in_top50", False) and (not fus.get("node_in_top50", False)):
                mech = "Boundary_Cross_B1_In_Top50_Fusion_Masked"
            else:
                mech = "Upstream_Cluster_State_Divergence"
        else:
            mech = "Both_Hit_Different_Victim"

        case_rows.append({
            "winner": winner,
            "mechanism": mech,
            "job_id": jid,
            "gpu_demand": int(r.gpu_demand),
            "duration_min": round(float(r.duration_s) / 60.0, 1),
            "launch_time_utc": l_ts,
            "hit_time_utc": h_ts,
            "lead_time_min": round(lead_min, 1),
            "xid_code": int(ev["xid_code"]),
            "victim_gpu_id": gpu_ids[vg] if 0 <= vg < len(gpu_ids) else str(vg),
            "victim_node": vn,
            "b1_nodes": str(r.first_launch_nodes_b1),
            "fu_nodes": str(r.first_launch_nodes_fu),
            "same_launch_epoch": bool(int(r.first_launch_epoch_b1) == int(r.first_launch_epoch_fu)),
            "b1_node_min_rank": b1s.get("node_min_rank", -1),
            "b1_node_active_max": round(b1s.get("node_active_max", 0.0), 5),
            "b1_in_top50": b1s.get("node_in_top50", False),
            "b2_node_min_rank": b2s.get("node_min_rank", -1),
            "b2_node_active_max": round(b2s.get("node_active_max", 0.0), 5),
            "b2_in_top50": b2s.get("node_in_top50", False),
            "fu_node_min_rank": fus.get("node_min_rank", -1),
            "fu_node_active_max": round(fus.get("node_active_max", 0.0), 5),
            "fu_in_top50": fus.get("node_in_top50", False),
            "winner_alt_nodes": winner_nodes,
            "winner_alt_active_max": round(alt_risk, 5),
            "b1_rollback_gpu_s": b1_rb,
            "fu_rollback_gpu_s": fu_rb,
            "net_saved_by_fusion_gpu_s": b1_rb - fu_rb,
        })

    case_df = pd.DataFrame(case_rows)
    if not case_df.empty:
        case_df = case_df.sort_values("net_saved_by_fusion_gpu_s", key=lambda s: s.abs(), ascending=False)
    case_df.to_csv(out_dir / "case_study_divergent_hits.csv", index=False)

    # 5. Write Markdown summary report
    lines = [
        "# Track A: Fusion vs. Branch 1 (and Branch 2) 동일 스케줄러 비교 및 배치 분기 사례 분석",
        "",
        "- **공통 대표 설정 (승인 완료)**: Single-Stage 비선점 · `Top-50% (996대)` · `ω=0.5 (max-agg)` · `λ_pack=0.001` · `β=0`",
        "- **단위 통일**: 준호 보고서 기준 (`롤백 GPU초`, `평균 체류 초`)",
        "",
        "## 1. 전체 성능 비교 (ML 포착률 vs. BLOX 운영 지표)",
        "",
        "| Run ID | 정책 | Top-p% | ML 24h Recall@50% | XID 노드 포착@50% | 순수 롤백 (GPU초) | OFF 대비 | 총 손실 (GPU초) | 피격 (≥8) | 평균 체류 (초) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in comp_df.itertuples():
        rec = f"{r.ml_24h_recall_p50_pct:.2f}%" if pd.notna(r.ml_24h_recall_p50_pct) else "—"
        ncap = f"{r.xid_node_cap_p50_pct:.1f}%" if pd.notna(r.xid_node_cap_p50_pct) else "—"
        lines.append(
            f"| `{r.run_id}` | {r.policy_name} | {r.top_pct:g}% | {rec} | {ncap} | "
            f"**{int(round(r.rollback_gpu_s)):,d}** | {-r.rollback_reduction_pct_vs_off:+.1f}% | "
            f"{int(round(r.total_lost_gpu_s)):,d} | {int(r.active_xid_job_interruptions)} ({int(r.large_job_interruptions_ge8)}) | {r.mean_jct_s:,.3f} |"
        )

    lines.extend([
        "",
        "## 2. 61일 쌍체 부트스트랩 검정 (순수 롤백 GPU초 기준, N=61일)",
        "",
        "| 비교 쌍 | Δ (A − B, GPU초) | 95% 신뢰구간 | P(A < B) | 61일 Wilcoxon p (단측 / 양측) |",
        "| :--- | ---: | :---: | ---: | :---: |",
    ])
    for r in pair_df.itertuples():
        lines.append(
            f"| {r.comparison} | **{int(round(r.obs_diff_gpu_s)):+,d}** | "
            f"`[{int(round(r.ci95_lo)):+,d}, {int(round(r.ci95_hi)):+,d}]` | "
            f"{100.0 * r.p_boot_a_better:.1f}% | {r.wilcoxon_p_less:.4f} / {r.wilcoxon_p_two_sided:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Fusion Top-50% vs. Branch 1 Top-50% 작업 단위 배치 분기 깔때기 (137,295개 전체)",
        "",
        "| 범위 | 전체 작업 | 동일 노드 배치 | 서로 다른 노드 배치 | 분기 후 손실차 0 | Fusion 회피 승 (절감 GPU초) | Branch 1 회피 승 (손실 GPU초) | 순 절감 (GPU초) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in funnel_df.itertuples():
        lines.append(
            f"| **{r.scope}** | {int(r.total_jobs):,} | {int(r.same_nodes_jobs):,} ({r.same_nodes_pct:.1f}%) | "
            f"{int(r.diff_nodes_jobs):,} ({r.diff_nodes_pct:.1f}%) | {int(r.diff_zero_loss_jobs):,} ({r.diff_zero_loss_pct_of_diff:.2f}%) | "
            f"{int(r.fusion_won_jobs)}건 ({int(round(r.fusion_won_saved_rb_gpu_s)):,d}) | "
            f"{int(r.b1_won_jobs)}건 ({int(round(r.b1_won_saved_rb_gpu_s)):,d}) | **{int(round(r.total_net_saved_rb_gpu_s)):+,d}** |"
        )

    if not case_df.empty:
        lines.extend([
            "",
            "## 4. 대표 배치 분기 사례 (Fusion vs. Branch 1 실제 롤백 차이가 발생한 작업)",
            "",
            "| 결과 | 메커니즘 | Job ID | GPU | XID | 발사→피격 (분) | 피해 노드 | B1 최소순위 (Top50) | B2 최소순위 (Top50) | Fusion 최소순위 (Top50) | 대안 노드 활성위험 | B1 롤백 | Fusion 롤백 | 순 절감 (GPU초) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |",
        ])
        for r in case_df.head(25).itertuples():
            lines.append(
                f"| **{r.winner}** | `{r.mechanism}` | `{r.job_id}` | {r.gpu_demand} | {r.xid_code} | {r.lead_time_min:.0f}m | "
                f"N{r.victim_node} | #{r.b1_node_min_rank} ({'Y' if r.b1_in_top50 else 'N'}) | "
                f"#{r.b2_node_min_rank} ({'Y' if r.b2_in_top50 else 'N'}) | "
                f"#{r.fu_node_min_rank} ({'Y' if r.fu_in_top50 else 'N'}) | {r.winner_alt_active_max:.4f} | "
                f"{int(round(r.b1_rollback_gpu_s)):,d} | {int(round(r.fu_rollback_gpu_s)):,d} | **{int(round(r.net_saved_by_fusion_gpu_s)):+,d}** |"
            )

    (out_dir / "BRANCH_DIVERGENCE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] Branch divergence report & CSVs written -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Fusion vs Branch 1/2 placement divergence case studies")
    parser.add_argument("--self-check", action="store_true", help="Run unit tests on funnel and bootstrap logic")
    parser.add_argument("--sim-dir", type=Path, default=PROJECT_ROOT / "outputs" / "simulator")
    parser.add_argument("--risk-tape", type=Path, default=None, help="Path to integrated_5step_full_scores_5m.parquet")
    parser.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    args = parser.parse_args()
    if args.self_check:
        run_self_check()
        return
    run_analysis(args.sim_dir, args.risk_tape, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
