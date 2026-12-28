"""Full-Scale Blox + RiskLab Counterfactual GPU Cluster Simulator (Single-File Edition).

End-to-end self-contained pipeline integrating:
  - Exogenous 4-Feed Data Layer (1,992 GPUs = 249 x 8-GPU nodes, 63-day OOF trace_seren.csv,
    immutable XID FaultTape, 5-min Top-100 `integrated_5step_risk_tape_5m.parquet`, 10m-buffer Temp)
  - Blox-Faithful Job Ordering (FIFO / LAS / Tiresias-2Q) + FastClusterState (100% Blox Parity)
  - Stage 2-A: 3-Zone Slack-Aware Budgeted Top-K Passive PM / Drain (0% starvation guarantee)
  - Stage 2-B: Two-Tier Top-100 + 8-GPU Node Spillover + Vulnerability-Weighted Placement + 2-Opt
  - Decomposed 7-Metric LossLedger, 6 Primary Policies + 2 Ablations + 3 XID Tracks + Break-Even Sweep
  - Automated IISE Report + 6 Publication Charts + Built-in 7-Invariant Self-Check

Usage:
    python simulator/run_blox_simulator.py --self-check
    python simulator/run_blox_simulator.py --audit
    python simulator/run_blox_simulator.py --mode smoke
    python simulator/run_blox_simulator.py --mode main
    python simulator/run_blox_simulator.py --mode all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# =====================================================================
# 1. Constants, Domain Models & Reproducibility Helpers
# =====================================================================
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
PARENT_ROOT = PROJECT_ROOT.parent

STEP_SECONDS = 300
STEP_NS = STEP_SECONDS * 1_000_000_000
GPUS_PER_NODE = 8

HARD_XID_CODES: frozenset[int] = frozenset({31, 48, 63, 64, 74, 79, 92, 94, 95})
SOFT_XID_CODES: frozenset[int] = frozenset({43})

POLICY_ORDER = [
    "Reactive-FIFO", "Tiresias-Default", "Temp Top-K",
    "Risk-Placement Only", "ML Risk PM Only", "Joint Policy",
    "Joint (Non-Clairvoyant)",
]
POLICY_COLORS = {
    "Reactive-FIFO": "#64748b", "Tiresias-Default": "#334155",
    "Temp Top-K": "#f59e0b", "Risk-Placement Only": "#0ea5e9",
    "ML Risk PM Only": "#8b5cf6", "Joint Policy": "#10b981",
    "Joint (Non-Clairvoyant)": "#059669",
}


class GPUState(IntEnum):
    AVAILABLE = 0
    RUNNING = 1
    DRAINING = 2     # Running a job, cordoned against new placements
    MAINTENANCE = 3  # Idle & cordoned/inspected (Zone 1 PM budget <= K)
    FAILED_HARD = 4  # Exogenous hard XID downtime
    SOFT_RESET = 5   # Exogenous soft XID 43 context reset (60s)


class JobState(IntEnum):
    FUTURE = 0
    QUEUED = 1
    RUNNING = 2
    RECOVERING = 3
    COMPLETED = 4


@dataclass
class Job:
    job_id: str
    submit_time_s: float
    duration_s: float
    gpu_demand: int
    node_demand: int = 1
    job_type: str = "Other"
    priority: int = 999
    checkpoint_interval_s: float = 1800.0
    in_warmup: bool = False

    state: JobState = JobState.FUTURE
    remaining_s: float = 0.0
    progress_s: float = 0.0
    last_checkpoint_progress_s: float = 0.0
    attained_service_s: float = 0.0
    assigned_gpus: tuple[int, ...] = ()
    recovery_until_s: float = 0.0
    first_start_s: float = -1.0
    completion_s: float = -1.0
    first_launch_epoch: int = -1
    last_launch_epoch: int = -1
    first_launch_gpus: tuple[int, ...] = ()

    restart_count: int = 0
    migration_count: int = 0
    preemption_count: int = 0
    failure_lost_gpu_s: float = 0.0
    checkpoint_rollback_gpu_s: float = 0.0
    restart_overhead_gpu_s: float = 0.0
    migration_overhead_gpu_s: float = 0.0
    preemption_overhead_gpu_s: float = 0.0

    def __post_init__(self) -> None:
        if self.remaining_s <= 0.0:
            self.remaining_s = float(self.duration_s)


@dataclass(frozen=True)
class FaultEvent:
    episode_id: int
    cluster_id: int
    onset_s: float
    epoch_bin: int
    gpu_idx: int
    node_idx: int
    xid_code: int
    is_hard_xid: bool
    is_xid43: bool


@dataclass(frozen=True)
class RiskSnapshot:
    epoch_bin: int
    top_gpu_idx: np.ndarray
    top_eff_risk: np.ndarray
    top_fused_risk: np.ndarray
    top_b1_risk: np.ndarray | None
    top_b2_risk: np.ndarray | None
    top_rank: np.ndarray


@dataclass(frozen=True)
class SimConfig:
    run_id: str
    policy_name: str
    scheduler: str = "tiresias2q"          # fifo | tiresias2q | las
    preemption_mode: str = "none"          # none | blox_las | guarded
    tiresias_quantum_s: float = 3600.0
    preempt_margin_s: float = 300.0
    preempt_tail_protect_s: float = 180.0
    preempt_overhead_s: float = 60.0

    risk_source: str = "ml"                # none | ml | temp | oracle
    optimization_stage: str = "two_stage_legacy"  # two_stage_legacy | single_stage
    placement_mode: str = "consolidated"   # consolidated | risk_weighted
    vulnerability_mode: str = "clairvoyant"  # clairvoyant | non_clairvoyant
    use_2opt_refine: bool = True
    dual_branch_synergy_eta: float = 0.25
    gamma_hot: float = 0.35
    gamma_node: float = 0.25
    node_risk_max_weight: float = 0.50

    # Single-Stage Linear OR Parameters (Task 1 & Task 2)
    top_pct: float = 100.0                 # 0..100 (% of 1,992 GPUs kept non-zero; 0=OFF)
    omega_node: float = 0.50               # convex weight on 8-GPU node spillover risk
    node_agg: str = "mean"                 # mean | max
    beta_risk: float = 0.50                # expected fault-loss scale (controls Soft Deferral vs wait)
    lambda_pack: float = 1e-3              # linear node-fragmentation penalty
    allow_deferral: bool = True            # Single-Stage y_j in {0,1} Soft Deferral
    junho_lexicographic: bool = False      # Junho E59/Joint comparator (u_j+660s, no node/pack/defer)
    wait_tier_boost: float = 1.2           # Tiresias Q1 priority weight in w_wait
    solver_mode: str = "legacy_2opt"       # legacy_2opt | greedy | sa | tabu | milp

    pm_enabled: bool = False
    pm_budget_k: int = 50
    pm_budget_mode: str = "slack_aware"    # slack_aware | strict_k
    pm_hysteresis_mult: float = 1.5
    pm_min_duration_s: float = 1800.0
    pm_cooldown_s: float = 1800.0
    drain_mode: str = "graceful"           # graceful | active_migrate
    migration_overhead_s: float = 120.0
    migration_benefit_ratio: float = 1.0

    faults_enabled: bool = True
    xid_severity_mode: str = "uniform_hardware"  # uniform_hardware | differentiated_43_31
    rho_43: float = 1.0
    hard_xid_repair_s: float = 3600.0
    soft_xid_reset_s: float = 60.0
    other_xid_as_hard: bool = True
    node_correlated_fault: bool = False

    checkpoint_interval_s: float = 1800.0
    restart_delay_s: float = 600.0
    decision_interval_s: int = STEP_SECONDS
    warmup_hours: float = 48.0
    load_scale: float = 1.0
    max_hours: float | None = None

    seed: int = 20261119
    record_surge_frames: bool = False
    surge_epoch_windows: tuple[tuple[int, int], ...] = ()
    extra_tags: dict[str, Any] = field(default_factory=dict)


def deterministic_unit_float(seed: int, key: str) -> float:
    digest = hashlib.blake2b(f"{seed}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def file_sha256_fast(path: Path | None, sample_bytes: int = 4 * 1024 * 1024) -> str:
    if path is None or not path.exists():
        return "missing"
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:".encode("utf-8"))
    with path.open("rb") as f:
        h.update(f.read(sample_bytes))
        if st.st_size > sample_bytes:
            f.seek(max(0, st.st_size - sample_bytes))
            h.update(f.read(sample_bytes))
    return h.hexdigest()[:16]


def save_run_manifest(
    out_path: Path, config: SimConfig, input_files: dict[str, Path | None], summary: dict[str, Any]
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(config),
        "input_fingerprints": {
            k: {"path": str(p) if p else None, "sha256_head_tail": file_sha256_fast(p)}
            for k, p in input_files.items()
        },
        "summary": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


# =====================================================================
# 2. Path Auto-Detection & Phase 0 Input Audit (--audit)
# =====================================================================
def _find_existing(candidates: list[Path]) -> Path | None:
    for c in candidates:
        if c.exists():
            return c.resolve()
    return None


def resolve_default_paths(risk_tape_override: Path | None = None, prefer_full_scores: bool = False) -> dict[str, Path | None]:
    full_cands = [
        PARENT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
        PROJECT_ROOT / "outputs" / "unified_adst" / "integrated_5step_full_scores_5m.parquet",
    ]
    top100_cands = [
        PARENT_ROOT / "outputs" / "unified_adst" / "integrated_5step_risk_tape_5m.parquet",
        PROJECT_ROOT / "outputs" / "unified_adst" / "integrated_5step_risk_tape_5m.parquet",
        PROJECT_ROOT / "outputs" / "unified_adst" / "unified_adst_risk_tape.parquet",
    ]
    tape_cands = (full_cands + top100_cands) if prefer_full_scores else (top100_cands + full_cands)
    return {
        "risk_tape": risk_tape_override or _find_existing(tape_cands),
        "full_scores": _find_existing(full_cands),
        "xid_onsets": _find_existing([
            PROJECT_ROOT / "data" / "xid_onsets_metadata.parquet",
            PARENT_ROOT / "data" / "xid_onsets_metadata.parquet",
            PROJECT_ROOT / "DATA" / "xid_onsets_metadata.parquet",
            PARENT_ROOT / "DATA" / "xid_onsets_metadata.parquet",
        ]),
        "trace_seren": _find_existing([
            PROJECT_ROOT / "trace_seren.csv",
            PROJECT_ROOT / "data" / "trace_seren.csv",
            PARENT_ROOT / "data" / "trace_seren.csv",
            PARENT_ROOT / "DATA" / "trace_seren.csv",
        ]),
        "grid_meta": _find_existing([
            PROJECT_ROOT / "outputs" / "branch1" / "cache" / "grid_meta.npz",
            PARENT_ROOT / "outputs" / "branch1" / "cache" / "grid_meta.npz",
        ]),
        "temp_npy": _find_existing([
            PROJECT_ROOT / "outputs" / "branch1" / "cache" / "telemetry_temp_5m.npy",
            PARENT_ROOT / "outputs" / "branch1" / "cache" / "telemetry_temp_5m.npy",
        ]),
        "temp_parquet": _find_existing([
            PROJECT_ROOT / "data" / "telemetry_5m_temp.parquet",
            PARENT_ROOT / "data" / "telemetry_5m_temp.parquet",
        ]),
    }


def run_phase0_audit(risk_tape_override: Path | None, out_dir: Path) -> dict[str, Any]:
    """Inspect real Risk/Fault/Job/Temp files before simulation and write phase0_audit.json."""
    paths = resolve_default_paths(risk_tape_override)
    report: dict[str, Any] = {"paths": {k: str(v) if v else None for k, v in paths.items()}}

    t_start = t_end = None
    if paths["risk_tape"] and paths["risk_tape"].exists():
        df = pq.read_table(paths["risk_tape"]).to_pandas()
        t_col = next((c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in df.columns), None)
        g_col = next((c for c in ["gpu_id", "gpu_uid", "resource_id"] if c in df.columns), None)
        s_col = next((c for c in ["fused_risk", "risk_score", "probability", "score", "final_risk"] if c in df.columns), None)
        r_info: dict[str, Any] = {
            "status": "OK", "rows": len(df), "columns": list(df.columns),
            "detected": {"time": t_col, "gpu": g_col, "score": s_col,
                         "has_b1": any(c in df.columns for c in ["b1_risk", "b1_prob", "p_b1"]),
                         "has_b2": any(c in df.columns for c in ["b2_risk", "b2_prob", "p_b2"])},
        }
        if t_col:
            ts = pd.to_datetime(df[t_col], utc=True).astype("datetime64[ns, UTC]")
            uniq_ns = np.sort(ts.astype("int64").unique())
            diffs_s = np.diff(uniq_ns) / 1e9 if len(uniq_ns) > 1 else np.array([])
            t_start = pd.to_datetime(int(uniq_ns[0]), unit="ns", utc=True)
            t_end = pd.to_datetime(int(uniq_ns[-1]), unit="ns", utc=True)
            pe = df.groupby(ts).size()
            r_info.update({
                "t_start": t_start.isoformat(), "t_end": t_end.isoformat(),
                "duration_days": float((uniq_ns[-1] - uniq_ns[0]) / (86_400 * 1e9)),
                "unique_epochs": len(uniq_ns),
                "median_step_s": float(np.median(diffs_s)) if len(diffs_s) else 0.0,
                "rows_per_epoch_min": int(pe.min()), "rows_per_epoch_max": int(pe.max()),
            })
        if g_col and t_col:
            r_info["unique_gpus"] = int(df[g_col].nunique())
            r_info["duplicates"] = int(df.duplicated([t_col, g_col]).sum())
        report["risk_tape"] = r_info
    else:
        report["risk_tape"] = {"status": "MISSING"}

    gpu_cap = 1992
    valid_gpus: set[str] | None = None
    if paths["grid_meta"] and paths["grid_meta"].exists():
        meta = np.load(paths["grid_meta"], allow_pickle=True)
        gids = [str(g) for g in meta["gpu_ids"]]
        gpu_cap = len(gids)
        valid_gpus = set(gids)
        report["grid_meta"] = {"status": "OK", "num_gpus": gpu_cap, "num_nodes": gpu_cap // 8}
    else:
        report["grid_meta"] = {"status": "MISSING (will fallback to telemetry parquet)"}

    if paths["xid_onsets"] and paths["xid_onsets"].exists():
        xdf = pq.read_table(paths["xid_onsets"]).to_pandas()
        tc = next((c for c in ["onset_time", "xid_time_raw", "timestamp", "start_time"] if c in xdf.columns), None)
        gc = next((c for c in ["gpu_id", "gpu_uid"] if c in xdf.columns), None)
        cc = next((c for c in ["xid_code", "xid", "code"] if c in xdf.columns), None)
        if tc and gc and cc:
            xdf[tc] = pd.to_datetime(xdf[tc], utc=True)
            sub = xdf[xdf[tc].between(t_start, t_end)].copy() if (t_start and t_end) else xdf.copy()
            if valid_gpus is not None:
                sub = sub[sub[gc].astype(str).isin(valid_gpus)].copy()
            report["fault_tape"] = {
                "status": "OK", "window_rows": len(sub), "unique_gpus": int(sub[gc].nunique()),
                "xid_codes": {str(k): int(v) for k, v in sub[cc].value_counts().items()},
            }
    if paths["trace_seren"] and paths["trace_seren"].exists():
        jdf = pd.read_csv(paths["trace_seren"], usecols=["job_id", "submit_time", "duration", "gpu_num", "node_num", "state"])
        jdf["submit_time"] = pd.to_datetime(jdf["submit_time"], errors="coerce", utc=True)
        in_w = jdf["submit_time"].between(t_start, t_end) if (t_start and t_end) else jdf["submit_time"].notna()
        elig = jdf[in_w & jdf["gpu_num"].gt(0) & jdf["state"].eq("COMPLETED") & jdf["duration"].gt(0)
                   & jdf["gpu_num"].le(gpu_cap) & jdf["gpu_num"].le(jdf["node_num"] * 8)].copy()
        elig["day"] = elig["submit_time"].dt.floor("D")
        elig["gsec"] = elig["duration"].astype(float) * elig["gpu_num"].astype(float)
        dload = elig.groupby("day")["gsec"].sum() / (gpu_cap * 86_400.0)
        mean_l = float(dload.mean()) if len(dload) else 0.0
        report["job_tape"] = {
            "status": "OK", "eligible_completed_jobs": len(elig),
            "daily_offered_load_mean": mean_l,
            "daily_offered_load_p95": float(dload.quantile(0.95)) if len(dload) else 0.0,
            "load_flag": "LOW (<10%)" if mean_l < 0.10 else ("HIGH (>150%)" if mean_l > 1.50 else "NORMAL"),
        }

    try:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "ls-tree", "-r", "--name-only", "Blox"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        bfiles = [l for l in proc.stdout.splitlines() if "blox" in l.lower() or "risklab" in l.lower()]
        report["blox_branch"] = {"available": proc.returncode == 0, "blox_files": len(bfiles)}
    except Exception:
        report["blox_branch"] = {"available": False}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase0_audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str), flush=True)
    return report


# =====================================================================
# 3. Exogenous 4-Feed Data Layer (Strict Causality & Immutable Faults)
# =====================================================================
@dataclass(frozen=True)
class TopologyFeed:
    gpu_ids: tuple[str, ...]
    gpu_to_idx: dict[str, int]
    num_gpus: int
    num_nodes: int
    gpus_per_node: int
    grid_bin_start_ns: np.ndarray | None

    @classmethod
    def from_grid_meta(
        cls, grid_meta_path: Path | None, fallback_gpu_ids: list[str] | None = None
    ) -> "TopologyFeed":
        bin_ns = None
        if grid_meta_path and grid_meta_path.exists():
            meta = np.load(grid_meta_path, allow_pickle=True)
            raw_ids = [str(g) for g in meta["gpu_ids"]]
            bin_ns = np.asarray(meta["bin_start_ns"], dtype=np.int64)
            bin_ns.flags.writeable = False
        elif fallback_gpu_ids:
            raw_ids = sorted({str(g) for g in fallback_gpu_ids})
        else:
            raise FileNotFoundError("grid_meta.npz missing and no fallback GPU IDs provided.")

        num_gpus = len(raw_ids)
        if num_gpus == 0 or num_gpus % GPUS_PER_NODE != 0:
            raise ValueError(f"GPU count ({num_gpus}) must be a multiple of {GPUS_PER_NODE}.")
        num_nodes = num_gpus // GPUS_PER_NODE
        if all("-" in g for g in raw_ids):
            nodes = [g.rsplit("-", 1)[0] for g in raw_ids]
            for n in range(num_nodes):
                if len(set(nodes[n * GPUS_PER_NODE : (n + 1) * GPUS_PER_NODE])) != 1:
                    raise ValueError(f"GPUs not contiguously grouped by node at node {n}")
        gids = tuple(raw_ids)
        return cls(gids, {g: i for i, g in enumerate(gids)}, num_gpus, num_nodes, GPUS_PER_NODE, bin_ns)

    @classmethod
    def synthetic(cls, num_nodes: int = 16, gpus_per_node: int = GPUS_PER_NODE) -> "TopologyFeed":
        ids = tuple(f"node{n:03d}-{s}" for n in range(num_nodes) for s in range(gpus_per_node))
        return cls(ids, {g: i for i, g in enumerate(ids)}, num_nodes * gpus_per_node, num_nodes, gpus_per_node, None)


class JobTapeFeed:
    def __init__(self, jobs_df: pd.DataFrame, t0_ns: int, duration_s: float) -> None:
        self._df = jobs_df.reset_index(drop=True)
        self.t0_ns = int(t0_ns)
        self.duration_s = float(duration_s)

    @classmethod
    def from_trace_csv(cls, trace_path: Path, t0_ns: int, t_end_ns: int, gpu_capacity: int) -> "JobTapeFeed":
        cols = ["job_id", "submit_time", "duration", "gpu_num", "node_num", "type", "state"]
        df = pd.read_csv(trace_path, usecols=cols)
        df["submit_time"] = pd.to_datetime(df["submit_time"], errors="coerce", utc=True).astype("datetime64[ns, UTC]")
        t0, t_end = pd.to_datetime(t0_ns, unit="ns", utc=True), pd.to_datetime(t_end_ns, unit="ns", utc=True)
        mask = (
            df["submit_time"].notna() & (df["submit_time"] >= t0) & (df["submit_time"] <= t_end)
            & df["state"].eq("COMPLETED") & df["gpu_num"].gt(0) & df["duration"].gt(0)
            & df["gpu_num"].le(gpu_capacity) & df["gpu_num"].le(df["node_num"] * GPUS_PER_NODE)
        )
        sub = df.loc[mask].copy()
        sub["submit_time_s"] = (sub["submit_time"].astype("int64") - t0_ns) / 1e9
        sub["duration_s"] = sub["duration"].astype(np.float64)
        sub["gpu_demand"] = sub["gpu_num"].astype(np.int32)
        sub["node_demand"] = sub["node_num"].astype(np.int32)
        sub["job_type"] = sub["type"].fillna("Other").astype(str)
        sub["job_id"] = sub["job_id"].astype(str)
        sub = sub.sort_values(["submit_time_s", "job_id"]).reset_index(drop=True)
        return cls(sub[["job_id", "submit_time_s", "duration_s", "gpu_demand", "node_demand", "job_type"]],
                   t0_ns, (t_end_ns - t0_ns) / 1e9)

    @property
    def num_base_jobs(self) -> int:
        return len(self._df)

    def make_jobs(
        self, checkpoint_interval_s: float = 1800.0, warmup_s: float = 48 * 3600.0,
        load_scale: float = 1.0, seed: int = 20261119, max_s: float | None = None,
    ) -> list[Job]:
        df = self._df if max_s is None else self._df[self._df["submit_time_s"] <= max_s]
        recs = [
            (str(r.job_id), float(r.submit_time_s), float(r.duration_s), int(r.gpu_demand), int(r.node_demand), str(r.job_type))
            for r in df.itertuples(index=False)
        ]
        if load_scale > 1.0 and recs:
            rng = np.random.default_rng(seed)
            extra_total = int(round(len(recs) * (load_scale - 1.0)))
            n_base, horizon = len(recs), (max_s if max_s is not None else self.duration_s)
            extras, copy_idx = [], 1
            for _ in range(extra_total // n_base):
                jit = rng.uniform(-300.0, 300.0, size=n_base)
                for i, rec in enumerate(recs):
                    extras.append((f"{rec[0]}_c{copy_idx}", float(np.clip(rec[1] + jit[i], 0.0, horizon)), *rec[2:]))
                copy_idx += 1
            rem = extra_total % n_base
            if rem > 0:
                chosen = rng.choice(n_base, size=rem, replace=False)
                jit = rng.uniform(-300.0, 300.0, size=rem)
                for k_i, b_i in enumerate(chosen):
                    rec = recs[int(b_i)]
                    extras.append((f"{rec[0]}_c{copy_idx}", float(np.clip(rec[1] + jit[k_i], 0.0, horizon)), *rec[2:]))
            recs.extend(extras)
            recs.sort(key=lambda x: (x[1], x[0]))
        return [
            Job(jid, sub_s, dur_s, g_dem, n_dem, jtype, checkpoint_interval_s=checkpoint_interval_s, in_warmup=(sub_s < warmup_s))
            for (jid, sub_s, dur_s, g_dem, n_dem, jtype) in recs
        ]


class FaultTapeFeed:
    """Immutable exogenous XID stream (Passive Avoidance: arrays locked writeable=False)."""

    def __init__(self, events: tuple[FaultEvent, ...], t0_ns: int, num_epochs: int) -> None:
        sorted_ev = tuple(sorted(events, key=lambda e: (e.epoch_bin, e.onset_s, e.episode_id)))
        self.events = sorted_ev
        self.t0_ns = int(t0_ns)
        self.num_epochs = int(num_epochs)
        n = len(sorted_ev)
        self._onset = np.fromiter((e.onset_s for e in sorted_ev), dtype=np.float64, count=n)
        self._gpu = np.fromiter((e.gpu_idx for e in sorted_ev), dtype=np.int32, count=n)
        self._code = np.fromiter((e.xid_code for e in sorted_ev), dtype=np.int32, count=n)
        self._cluster = np.fromiter((e.cluster_id for e in sorted_ev), dtype=np.int32, count=n)
        ep_arr = np.fromiter((e.epoch_bin for e in sorted_ev), dtype=np.int32, count=n)
        counts = np.bincount(np.clip(ep_arr, 0, num_epochs), minlength=num_epochs + 1)
        offsets = np.zeros(num_epochs + 2, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        self._offsets = offsets
        for arr in (self._onset, self._gpu, self._code, self._cluster, self._offsets):
            arr.flags.writeable = False
        self._digest = self.compute_digest()

    @classmethod
    def from_xid_parquet(
        cls, xid_path: Path, topology: TopologyFeed, t0_ns: int, t_end_ns: int, num_epochs: int,
        other_xid_as_hard: bool = True,
    ) -> "FaultTapeFeed":
        df = pq.read_table(xid_path).to_pandas()
        tc = next((c for c in ["onset_time", "xid_time_raw", "timestamp", "start_time"] if c in df.columns), None)
        gc = next((c for c in ["gpu_id", "gpu_uid"] if c in df.columns), None)
        cc = next((c for c in ["xid_code", "xid", "code"] if c in df.columns), None)
        if not (tc and gc and cc):
            raise ValueError(f"Unrecognized XID schema in {xid_path}: {list(df.columns)}")
        df["onset_ns"] = pd.to_datetime(df[tc], utc=True).astype("datetime64[ns, UTC]").astype("int64")
        df["gpu_idx"] = df[gc].astype(str).map(topology.gpu_to_idx)
        df = df[df["gpu_idx"].notna() & (df["onset_ns"] > t0_ns) & (df["onset_ns"] <= t_end_ns)].copy()
        df["gpu_idx"] = df["gpu_idx"].astype(np.int32)
        df["node_idx"] = df["gpu_idx"] // topology.gpus_per_node
        df["xid_code"] = pd.to_numeric(df[cc], errors="coerce").fillna(-1).astype(np.int32)
        df["onset_s"] = (df["onset_ns"] - t0_ns) / 1e9
        df = df.sort_values(["node_idx", "onset_s", "gpu_idx"]).reset_index(drop=True)
        if len(df):
            same_node = df["node_idx"].eq(df["node_idx"].shift(1))
            dt_s = df["onset_s"].diff().fillna(9999.0)
            df["cluster_id"] = (~(same_node & (dt_s <= 60.0))).cumsum().astype(np.int32)
        else:
            df["cluster_id"] = np.zeros(0, dtype=np.int32)
        df = df.sort_values(["onset_s", "node_idx", "gpu_idx", "xid_code"]).reset_index(drop=True)

        evs = []
        for ep_id, r in enumerate(df.itertuples(index=False)):
            onset_s = float(r.onset_s)
            eb = max(1, min(num_epochs, int(np.ceil(onset_s / STEP_SECONDS))))
            code = int(r.xid_code)
            is_43 = code in SOFT_XID_CODES
            is_hard = (code in HARD_XID_CODES) or (other_xid_as_hard and not is_43)
            evs.append(FaultEvent(ep_id, int(r.cluster_id), onset_s, eb, int(r.gpu_idx), int(r.node_idx), code, is_hard, is_43))
        return cls(tuple(evs), t0_ns, num_epochs)

    def events_in_epoch(self, epoch_bin: int) -> tuple[FaultEvent, ...]:
        if epoch_bin < 0 or epoch_bin > self.num_epochs:
            return ()
        return self.events[int(self._offsets[epoch_bin]) : int(self._offsets[epoch_bin + 1])]

    def compute_digest(self) -> str:
        h = hashlib.sha256()
        for arr in (self._onset, self._gpu, self._code, self._cluster):
            h.update(arr.tobytes())
        return h.hexdigest()

    @property
    def expected_digest(self) -> str:
        return self._digest

    def top_surge_windows(
        self, n_windows: int = 4, window_epochs: int = 72, min_gap_epochs: int = 144, min_epoch: int = 0
    ) -> list[tuple[int, int, int]]:
        if not self.events or self.num_epochs <= window_epochs:
            return [(0, max(1, min(window_epochs, self.num_epochs)), len(self.events))]
        per_ep = np.diff(self._offsets[: self.num_epochs + 1]).astype(np.int32)
        csum = np.r_[0, np.cumsum(per_ep)]
        wcnt = csum[window_epochs:] - csum[:-window_epochs]
        chosen: list[tuple[int, int, int]] = []
        for s_raw in np.argsort(-wcnt, kind="stable"):
            s = int(s_raw)
            if s < min_epoch or int(wcnt[s]) <= 0:
                continue
            if all(abs(s - ps) >= min_gap_epochs for ps, _, _ in chosen):
                chosen.append((s, min(self.num_epochs, s + window_epochs), int(wcnt[s])))
                if len(chosen) >= n_windows:
                    break
        chosen.sort(key=lambda x: x[0])
        return chosen


class CSRRiskFeed:
    """O(1) CSR-indexed Top-K RiskFeed (shared by ML, Temp, Oracle, and Null feeds)."""

    _E_I32 = np.zeros(0, dtype=np.int32)
    _E_F32 = np.zeros(0, dtype=np.float32)
    _E_U16 = np.zeros(0, dtype=np.uint16)

    def __init__(
        self, num_epochs: int, name: str, offsets: np.ndarray, gpu_idx: np.ndarray,
        eff_risk: np.ndarray, fused_risk: np.ndarray, rank: np.ndarray,
        b1_risk: np.ndarray | None = None, b2_risk: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.num_epochs = int(num_epochs)
        self.name = name
        self._offsets, self._gpu_idx = offsets, gpu_idx
        self._eff_risk, self._fused_risk, self._rank = eff_risk, fused_risk, rank
        self._b1_risk, self._b2_risk = b1_risk, b2_risk
        self.metadata = metadata or {}

    @classmethod
    def empty(cls, num_epochs: int, name: str = "none") -> "CSRRiskFeed":
        return cls(num_epochs, name, np.zeros(num_epochs + 1, dtype=np.int32),
                   cls._E_I32, cls._E_F32, cls._E_F32, cls._E_U16)

    def snapshot(self, epoch_bin: int) -> RiskSnapshot:
        if epoch_bin < 0 or epoch_bin >= self.num_epochs:
            return RiskSnapshot(epoch_bin, self._E_I32, self._E_F32, self._E_F32, None, None, self._E_U16)
        s, e = int(self._offsets[epoch_bin]), int(self._offsets[epoch_bin + 1])
        return RiskSnapshot(
            epoch_bin, self._gpu_idx[s:e], self._eff_risk[s:e], self._fused_risk[s:e],
            self._b1_risk[s:e] if self._b1_risk is not None else None,
            self._b2_risk[s:e] if self._b2_risk is not None else None,
            self._rank[s:e],
        )

    def with_synergy_eta(self, eta: float) -> "CSRRiskFeed":
        if self._b1_risk is None or self._b2_risk is None or eta == 0.0:
            eff = self._fused_risk.copy()
        else:
            eff = self._fused_risk.copy()
            for ep in range(self.num_epochs):
                s, e = int(self._offsets[ep]), int(self._offsets[ep + 1])
                if e <= s:
                    continue
                b2_sl = self._b2_risk[s:e]
                q75 = float(np.quantile(b2_sl, 0.75))
                eff[s:e] = np.clip(self._fused_risk[s:e] + (b2_sl > q75).astype(np.float32) * self._b1_risk[s:e] * np.float32(eta), 0.0, 1.0)
        return CSRRiskFeed(self.num_epochs, self.name, self._offsets, self._gpu_idx, eff, self._fused_risk,
                           self._rank, self._b1_risk, self._b2_risk, {**self.metadata, "synergy_eta": eta})


def load_ml_risk_feed(parquet_path: Path, topology: TopologyFeed, synergy_eta: float = 0.25) -> tuple[CSRRiskFeed, int, int, int]:
    df = pq.read_table(parquet_path).to_pandas()
    tc = next((c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in df.columns), None)
    gc = next((c for c in ["gpu_id", "gpu_uid", "resource_id"] if c in df.columns), None)
    sc = next((c for c in ["fused_risk", "risk_score", "probability", "score", "final_risk", "pred_risk"] if c in df.columns), None)
    b1c = next((c for c in ["b1_risk", "b1_prob", "p_b1", "branch1_risk"] if c in df.columns), None)
    b2c = next((c for c in ["b2_risk", "b2_prob", "p_b2", "branch2_risk"] if c in df.columns), None)
    rkc = next((c for c in ["risk_rank", "rank"] if c in df.columns), None)
    if not (tc and gc and sc):
        raise ValueError(f"Risk tape {parquet_path} missing required columns. Found: {list(df.columns)}")

    ts_ns = pd.to_datetime(df[tc], utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    gidx = df[gc].astype(str).map(topology.gpu_to_idx)
    valid = gidx.notna().to_numpy()
    if not valid.all():
        df, ts_ns, gidx = df.loc[valid].reset_index(drop=True), ts_ns[valid], gidx.loc[valid]
    gidx_arr = gidx.astype(np.int32).to_numpy()
    fused = pd.to_numeric(df[sc], errors="coerce").to_numpy(dtype=np.float32)
    if not np.isfinite(fused).all():
        raise ValueError(f"Non-finite risk scores in {parquet_path}")
    b1 = pd.to_numeric(df[b1c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if b1c else None
    b2 = pd.to_numeric(df[b2c], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32) if b2c else None
    rk = pd.to_numeric(df[rkc], errors="coerce").to_numpy(dtype=np.uint16) if rkc else None

    t0_ns, t_end_ns = int(ts_ns.min()), int(ts_ns.max())
    ep_bins = np.rint((ts_ns - t0_ns) / float(STEP_NS)).astype(np.int32)
    num_epochs = int(ep_bins.max()) + 1
    order = np.lexsort((gidx_arr, rk, ep_bins)) if rk is not None else np.lexsort((gidx_arr, -fused, ep_bins))
    ep_bins, gidx_arr, fused = ep_bins[order], gidx_arr[order], fused[order]
    b1 = b1[order] if b1 is not None else None
    b2 = b2[order] if b2 is not None else None
    rk = rk[order] if rk is not None else None

    offsets = np.zeros(num_epochs + 1, dtype=np.int32)
    np.cumsum(np.bincount(ep_bins, minlength=num_epochs), out=offsets[1:])
    if rk is None:
        rk = np.empty(len(gidx_arr), dtype=np.uint16)
        for ep in range(num_epochs):
            s, e = int(offsets[ep]), int(offsets[ep + 1])
            rk[s:e] = np.arange(1, e - s + 1, dtype=np.uint16)
    if len(ep_bins) > 1:
        flat_keys = ep_bins.astype(np.int64) * int(topology.num_gpus) + gidx_arr.astype(np.int64)
        if len(np.unique(flat_keys)) != len(flat_keys):
            raise ValueError(f"Duplicate (decision_time, gpu_id) pairs in {parquet_path}")

    feed = CSRRiskFeed(num_epochs, "ml", offsets, gidx_arr, fused, fused, rk, b1, b2, {"source_path": str(parquet_path)})
    return feed.with_synergy_eta(synergy_eta), t0_ns, t_end_ns, num_epochs


class DenseRiskFeed:
    """Memory-compact (T, G) dense risk feed with O(1) zero-copy Top-p% slicing."""

    _E_I32 = np.zeros(0, dtype=np.int32)
    _E_F32 = np.zeros(0, dtype=np.float32)
    _E_U16 = np.zeros(0, dtype=np.uint16)

    def __init__(
        self, fused_mat: np.ndarray, rank_mat: np.ndarray, name: str = "ml_dense",
        top_pct: float = 100.0, metadata: dict[str, Any] | None = None,
    ) -> None:
        self.fused_mat = fused_mat
        self.rank_mat = rank_mat
        self.num_epochs, self.num_gpus = int(fused_mat.shape[0]), int(fused_mat.shape[1])
        self.name = name
        self.top_pct = float(top_pct)
        self.k_cut = 0 if self.top_pct <= 0.0 else min(self.num_gpus, int(math.ceil(self.top_pct / 100.0 * self.num_gpus)))
        self.metadata = metadata or {}

    def with_top_pct(self, top_pct: float) -> "DenseRiskFeed":
        return DenseRiskFeed(self.fused_mat, self.rank_mat, name=f"{self.name}_p{top_pct:g}", top_pct=top_pct, metadata=self.metadata)

    def dense_epoch(self, epoch_bin: int) -> np.ndarray:
        if epoch_bin < 0 or epoch_bin >= self.num_epochs or self.k_cut <= 0:
            return np.zeros(self.num_gpus, dtype=np.float32)
        if self.k_cut >= self.num_gpus:
            return self.fused_mat[epoch_bin]
        return np.where(self.rank_mat[epoch_bin] <= self.k_cut, self.fused_mat[epoch_bin], np.float32(0.0))

    def snapshot(self, epoch_bin: int) -> RiskSnapshot:
        """Return sparse RiskSnapshot for Top-K (capped at min(k_cut, 100) for ledger/PM compatibility)."""
        if epoch_bin < 0 or epoch_bin >= self.num_epochs or self.k_cut <= 0:
            return RiskSnapshot(epoch_bin, self._E_I32, self._E_F32, self._E_F32, None, None, self._E_U16)
        k_snap = min(self.k_cut, 100)
        rk = self.rank_mat[epoch_bin]
        g_idx = np.flatnonzero(rk <= k_snap).astype(np.int32)
        if not len(g_idx):
            return RiskSnapshot(epoch_bin, self._E_I32, self._E_F32, self._E_F32, None, None, self._E_U16)
        ord_i = np.argsort(rk[g_idx], kind="stable")
        g_idx = g_idx[ord_i]
        vals = self.fused_mat[epoch_bin, g_idx]
        return RiskSnapshot(epoch_bin, g_idx, vals, vals, None, None, rk[g_idx])


def load_dense_ml_risk_feed(parquet_path: Path, topology: TopologyFeed) -> tuple[DenseRiskFeed, int, int, int]:
    """Stream-load a full (1,992-GPU x 5m) or partial parquet into compact (T, G) float32/uint16 matrices."""
    pf = pq.ParquetFile(parquet_path)
    cols = set(pf.schema_arrow.names)
    tc = next((c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in cols), None)
    gc = next((c for c in ["gpu_id", "gpu_uid", "resource_id"] if c in cols), None)
    sc = next((c for c in ["fused_risk", "risk_score", "probability", "score", "final_risk", "pred_risk"] if c in cols), None)
    rkc = next((c for c in ["risk_rank", "rank"] if c in cols), None)
    if not (tc and gc and sc):
        raise ValueError(f"Risk tape {parquet_path} missing required columns. Found: {sorted(cols)}")

    ts_col = pq.read_table(parquet_path, columns=[tc]).column(0).to_pandas()
    ts_all = pd.to_datetime(ts_col, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    t0_ns, t_end_ns = int(ts_all.min()), int(ts_all.max())
    num_epochs = int(round((t_end_ns - t0_ns) / float(STEP_NS))) + 1
    del ts_col, ts_all

    ng = topology.num_gpus
    fused_mat = np.zeros((num_epochs, ng), dtype=np.float32)
    rank_mat = np.full((num_epochs, ng), ng + 1, dtype=np.uint16)
    gpu_index = pd.Index(topology.gpu_ids)
    read_cols = [tc, gc, sc] + ([rkc] if rkc else [])

    for batch in pf.iter_batches(batch_size=2_000_000, columns=read_cols):
        ts_b = pd.to_datetime(batch.column(tc).to_pandas(), utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
        ep_b = np.rint((ts_b - t0_ns) / float(STEP_NS)).astype(np.int32)
        g_b = gpu_index.get_indexer(batch.column(gc).to_pandas().astype(str))
        v_b = batch.column(sc).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        ok = (ep_b >= 0) & (ep_b < num_epochs) & (g_b >= 0) & np.isfinite(v_b)
        if not ok.any():
            continue
        ep_ok, g_ok = ep_b[ok], g_b[ok]
        fused_mat[ep_ok, g_ok] = v_b[ok]
        if rkc is not None:
            r_b = batch.column(rkc).to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
            rank_mat[ep_ok, g_ok] = r_b[ok]

    if rkc is None:
        for ep in range(num_epochs):
            ord_g = np.argsort(-fused_mat[ep], kind="stable")
            rank_mat[ep, ord_g] = np.arange(1, ng + 1, dtype=np.uint16)

    feed = DenseRiskFeed(fused_mat, rank_mat, name="ml_dense", top_pct=100.0, metadata={"source_path": str(parquet_path)})
    return feed, t0_ns, t_end_ns, num_epochs


def load_multi_branch_dense_feeds(
    parquet_path: Path, topology: TopologyFeed, score_cols: tuple[str, ...] = ("fused_risk", "b1_risk", "b2_risk"),
) -> tuple[dict[str, DenseRiskFeed], int, int, int]:
    """Stream full-1,992 parquet once into DenseRiskFeed per branch score column (for Fusion vs Branch 1/2 study)."""
    pf = pq.ParquetFile(parquet_path)
    cols = set(pf.schema_arrow.names)
    tc = next((c for c in ["decision_time", "timestamp", "Time_5m", "time"] if c in cols), None)
    gc = next((c for c in ["gpu_id", "gpu_uid", "resource_id"] if c in cols), None)
    rkc = next((c for c in ["risk_rank", "rank"] if c in cols), None)
    avail_sc = [c for c in score_cols if c in cols]
    if not (tc and gc and avail_sc):
        raise ValueError(f"Parquet {parquet_path} missing required columns. Found: {sorted(cols)}")

    ts_col = pq.read_table(parquet_path, columns=[tc]).column(0).to_pandas()
    ts_all = pd.to_datetime(ts_col, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    t0_ns, t_end_ns = int(ts_all.min()), int(ts_all.max())
    num_epochs = int(round((t_end_ns - t0_ns) / float(STEP_NS))) + 1
    del ts_col, ts_all

    ng = topology.num_gpus
    mats = {c: np.zeros((num_epochs, ng), dtype=np.float32) for c in avail_sc}
    fused_rank = np.full((num_epochs, ng), ng + 1, dtype=np.uint16) if (rkc and "fused_risk" in avail_sc) else None
    gpu_index = pd.Index(topology.gpu_ids)
    read_cols = [tc, gc] + avail_sc + ([rkc] if fused_rank is not None else [])

    for batch in pf.iter_batches(batch_size=2_000_000, columns=read_cols):
        ts_b = pd.to_datetime(batch.column(tc).to_pandas(), utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
        ep_b = np.rint((ts_b - t0_ns) / float(STEP_NS)).astype(np.int32)
        g_b = gpu_index.get_indexer(batch.column(gc).to_pandas().astype(str))
        ok_base = (ep_b >= 0) & (ep_b < num_epochs) & (g_b >= 0)
        if not ok_base.any():
            continue
        for sc in avail_sc:
            v_b = batch.column(sc).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            ok = ok_base & np.isfinite(v_b)
            if ok.any():
                mats[sc][ep_b[ok], g_b[ok]] = v_b[ok]
        if fused_rank is not None:
            r_b = batch.column(rkc).to_numpy(zero_copy_only=False).astype(np.uint16, copy=False)
            fused_rank[ep_b[ok_base], g_b[ok_base]] = r_b[ok_base]

    feeds: dict[str, DenseRiskFeed] = {}
    for sc in avail_sc:
        if sc == "fused_risk" and fused_rank is not None:
            rmat = fused_rank
        else:
            rmat = np.empty((num_epochs, ng), dtype=np.uint16)
            m = mats[sc]
            for ep in range(num_epochs):
                ord_g = np.argsort(-m[ep], kind="stable")
                rmat[ep, ord_g] = np.arange(1, ng + 1, dtype=np.uint16)
        feeds[sc] = DenseRiskFeed(mats[sc], rmat, name=sc, top_pct=100.0, metadata={"source_path": str(parquet_path), "score_col": sc})
    return feeds, t0_ns, t_end_ns, num_epochs


def build_temp_risk_feed(
    temp_npy: Path | None, temp_pq: Path | None, topology: TopologyFeed,
    t0_ns: int, num_epochs: int, top_k: int = 100, leakage_buffer_bins: int = 3,
) -> CSRRiskFeed:
    temp_mat, grid_ns = None, topology.grid_bin_start_ns
    if temp_npy and temp_npy.exists() and grid_ns is not None:
        temp_mat = np.load(temp_npy, mmap_mode="r")
    elif temp_pq and temp_pq.exists():
        pf = pq.ParquetFile(temp_pq)
        t_min_ns = t0_ns - (leakage_buffer_bins + 2) * STEP_NS
        t_max_ns = t0_ns + num_epochs * STEP_NS
        n_loc = num_epochs + leakage_buffer_bins + 4
        mat = np.full((n_loc, topology.num_gpus), np.nan, dtype=np.float32)
        for batch in pf.iter_batches(batch_size=4_000_000, columns=["Time_5m", "gpu_id", "temp_mean"]):
            times = pd.to_datetime(batch.column("Time_5m").to_pandas(), utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
            keep = (times >= t_min_ns) & (times <= t_max_ns)
            if not keep.any():
                continue
            bins = ((times[keep] - t_min_ns) // STEP_NS).astype(np.int32)
            gidx = batch.column("gpu_id").to_pandas().iloc[keep].map(topology.gpu_to_idx).to_numpy()
            vals = batch.column("temp_mean").to_numpy().astype(np.float32)[keep]
            ok = (bins >= 0) & (bins < n_loc) & np.isfinite(gidx)
            mat[bins[ok], gidx[ok].astype(np.int32)] = vals[ok]
        temp_mat, grid_ns = mat, t_min_ns + np.arange(n_loc, dtype=np.int64) * STEP_NS
    if temp_mat is None or grid_ns is None:
        raise FileNotFoundError("Temp baseline requires telemetry_temp_5m.npy+grid_meta.npz or telemetry_5m_temp.parquet.")

    sim_ns = t0_ns + np.arange(num_epochs, dtype=np.int64) * STEP_NS
    grid_pos = np.searchsorted(grid_ns, sim_ns) - leakage_buffer_bins
    k = min(top_k, topology.num_gpus)
    offsets = np.zeros(num_epochs + 1, dtype=np.int32)
    g_l, s_l, r_l, cur = [], [], [], 0
    for ep in range(num_epochs):
        gb = int(grid_pos[ep])
        if gb < 0 or gb >= temp_mat.shape[0]:
            offsets[ep + 1] = cur
            continue
        row = np.asarray(temp_mat[gb], dtype=np.float32)
        fin = np.isfinite(row)
        nv = int(fin.sum())
        if nv == 0:
            offsets[ep + 1] = cur
            continue
        safe = np.where(fin, row, -1e9)
        take = min(k, nv)
        part = np.argpartition(-safe, take - 1)[:take]
        top_g = part[np.lexsort((part, -safe[part]))].astype(np.int32)
        g_l.append(top_g)
        s_l.append(np.clip(safe[top_g] / 100.0, 0.0, 1.0).astype(np.float32))
        r_l.append(np.arange(1, take + 1, dtype=np.uint16))
        cur += take
        offsets[ep + 1] = cur
    ga = np.concatenate(g_l) if g_l else CSRRiskFeed._E_I32
    sa = np.concatenate(s_l) if s_l else CSRRiskFeed._E_F32
    ra = np.concatenate(r_l) if r_l else CSRRiskFeed._E_U16
    return CSRRiskFeed(num_epochs, "temp", offsets, ga, sa, sa, ra, metadata={"leakage_buffer_bins": leakage_buffer_bins})


def build_oracle_risk_feed(
    fault_feed: FaultTapeFeed, num_epochs: int, horizon_s: float = 24 * 3600.0, top_k: int = 100,
    xid_severity_mode: str = "uniform_hardware", rho_43: float = 1.0, seed: int = 20261119,
) -> CSRRiskFeed:
    active = []
    for ev in fault_feed.events:
        if xid_severity_mode == "differentiated_43_31" and ev.is_xid43:
            if rho_43 <= 0.0 or (rho_43 < 1.0 and deterministic_unit_float(seed, f"xid43_cluster_{ev.cluster_id}") >= rho_43):
                continue
        active.append(ev)
    n_ev = len(active)
    ev_t = np.fromiter((e.onset_s for e in active), dtype=np.float64, count=n_ev)
    ev_g = np.fromiter((e.gpu_idx for e in active), dtype=np.int32, count=n_ev)

    offsets = np.zeros(num_epochs + 1, dtype=np.int32)
    g_l, s_l, r_l, left, right, cur = [], [], [], 0, 0, 0
    for ep in range(num_epochs):
        t_now, t_lim = ep * float(STEP_SECONDS), ep * float(STEP_SECONDS) + horizon_s
        while left < n_ev and ev_t[left] <= t_now:
            left += 1
        while right < n_ev and ev_t[right] <= t_lim:
            right += 1
        if right > left:
            earliest: dict[int, float] = {}
            for i in range(left, right):
                g = int(ev_g[i])
                if g not in earliest:
                    earliest[g] = float(ev_t[i] - t_now)
            ordered = sorted(earliest.items(), key=lambda kv: (kv[1], kv[0]))[:top_k]
            take = len(ordered)
            g_l.append(np.fromiter((kv[0] for kv in ordered), dtype=np.int32, count=take))
            s_l.append(np.fromiter((1.0 / (1.0 + kv[1] / 3600.0) for kv in ordered), dtype=np.float32, count=take))
            r_l.append(np.arange(1, take + 1, dtype=np.uint16))
            cur += take
        offsets[ep + 1] = cur
    ga = np.concatenate(g_l) if g_l else CSRRiskFeed._E_I32
    sa = np.concatenate(s_l) if s_l else CSRRiskFeed._E_F32
    ra = np.concatenate(r_l) if r_l else CSRRiskFeed._E_U16
    return CSRRiskFeed(num_epochs, "oracle", offsets, ga, sa, sa, ra)


@dataclass
class SimulatorDataBundle:
    topology: TopologyFeed
    job_feed: JobTapeFeed
    fault_feed: FaultTapeFeed
    ml_risk_feed: CSRRiskFeed | DenseRiskFeed
    temp_risk_feed: CSRRiskFeed | None
    t0_ns: int
    t_end_ns: int
    num_epochs: int
    input_paths: dict[str, Path | None]
    dense_risk_feed: DenseRiskFeed | None = None

    @classmethod
    def load_from_disk(
        cls, risk_tape_path: Path | None = None, synergy_eta: float = 0.25,
        load_temp: bool = True, prefer_full_scores: bool = False,
    ) -> "SimulatorDataBundle":
        paths = resolve_default_paths(risk_tape_path, prefer_full_scores=prefer_full_scores)
        for req in ("risk_tape", "xid_onsets", "trace_seren"):
            if paths[req] is None:
                raise FileNotFoundError(f"Required input '{req}' not found.")
        fallback_ids = None
        if paths["grid_meta"] is None or not paths["grid_meta"].exists():
            cand = paths["temp_parquet"] or (paths["xid_onsets"].parent / "telemetry_5m_util.parquet")
            if cand and cand.exists():
                fallback_ids = sorted(pq.read_table(cand, columns=["gpu_id"]).to_pandas()["gpu_id"].astype(str).unique().tolist())
        topo = TopologyFeed.from_grid_meta(paths["grid_meta"], fallback_gpu_ids=fallback_ids)
        n_rows = pq.ParquetFile(paths["risk_tape"]).metadata.num_rows
        if prefer_full_scores or n_rows > 5_000_000:
            dense_feed, t0_ns, t_end_ns, num_epochs = load_dense_ml_risk_feed(paths["risk_tape"], topo)
            ml_feed: CSRRiskFeed | DenseRiskFeed = dense_feed
        else:
            ml_feed, t0_ns, t_end_ns, num_epochs = load_ml_risk_feed(paths["risk_tape"], topo, synergy_eta=synergy_eta)
            dense_feed = None
        fault_feed = FaultTapeFeed.from_xid_parquet(paths["xid_onsets"], topo, t0_ns, t_end_ns, num_epochs)
        job_feed = JobTapeFeed.from_trace_csv(paths["trace_seren"], t0_ns, t_end_ns, topo.num_gpus)
        temp_feed = None
        if load_temp:
            try:
                temp_feed = build_temp_risk_feed(paths["temp_npy"], paths["temp_parquet"], topo, t0_ns, num_epochs)
            except FileNotFoundError:
                temp_feed = None
        return cls(topo, job_feed, fault_feed, ml_feed, temp_feed, t0_ns, t_end_ns, num_epochs, paths, dense_feed)


# =====================================================================
# 4. Blox Scheduling Bridge & FastClusterState (100% Blox Parity)
# =====================================================================
class FastClusterState:
    def __init__(self, num_gpus: int, gpus_per_node: int = GPUS_PER_NODE) -> None:
        if num_gpus % gpus_per_node != 0:
            raise ValueError(f"num_gpus ({num_gpus}) not divisible by {gpus_per_node}")
        self.num_gpus, self.gpus_per_node = int(num_gpus), int(gpus_per_node)
        self.num_nodes = self.num_gpus // self.gpus_per_node
        self.gpu_state = np.full(self.num_gpus, int(GPUState.AVAILABLE), dtype=np.int8)
        self.gpu_job_id: list[str | None] = [None] * self.num_gpus
        self.gpu_unavail_until = np.zeros(self.num_gpus, dtype=np.float64)
        self.gpu_pm_cooldown_until = np.zeros(self.num_gpus, dtype=np.float64)
        self.node_free_count = np.full(self.num_nodes, self.gpus_per_node, dtype=np.int8)
        self.total_free_gpus = self.num_gpus

    def set_gpu_state(self, gpu_idx: int, new_state: GPUState, job_id: str | None = None, unavail_until: float = 0.0) -> None:
        old_a = self.gpu_state[gpu_idx] == int(GPUState.AVAILABLE)
        new_a = new_state == GPUState.AVAILABLE
        if old_a and not new_a:
            self.node_free_count[gpu_idx // self.gpus_per_node] -= 1
            self.total_free_gpus -= 1
        elif not old_a and new_a:
            self.node_free_count[gpu_idx // self.gpus_per_node] += 1
            self.total_free_gpus += 1
        self.gpu_state[gpu_idx] = int(new_state)
        self.gpu_job_id[gpu_idx] = job_id
        self.gpu_unavail_until[gpu_idx] = unavail_until

    def assign_job(self, job: Job, gpus: tuple[int, ...]) -> None:
        for g in gpus:
            if self.gpu_state[g] != int(GPUState.AVAILABLE):
                raise RuntimeError(f"GPU {g} is not AVAILABLE (state={self.gpu_state[g]})")
            self.set_gpu_state(g, GPUState.RUNNING, job_id=job.job_id)
        job.assigned_gpus, job.state = gpus, JobState.RUNNING

    def release_job(self, job: Job, now_s: float, pm_min_duration_s: float = 1800.0, skip_gpus: set[int] | None = None) -> list[int]:
        entered_pm: list[int] = []
        for g in job.assigned_gpus:
            if skip_gpus and g in skip_gpus:
                continue
            cur = self.gpu_state[g]
            if cur == int(GPUState.DRAINING):
                self.set_gpu_state(g, GPUState.MAINTENANCE, job_id=None, unavail_until=now_s + pm_min_duration_s)
                entered_pm.append(g)
            elif cur == int(GPUState.RUNNING):
                self.set_gpu_state(g, GPUState.AVAILABLE, job_id=None, unavail_until=0.0)
        job.assigned_gpus = ()
        return entered_pm

    def free_gpus_on_node(self, node_idx: int) -> list[int]:
        base, avail = node_idx * self.gpus_per_node, int(GPUState.AVAILABLE)
        return [g for g in range(base, base + self.gpus_per_node) if self.gpu_state[g] == avail]

    def to_blox_dataframe(self) -> pd.DataFrame:
        in_use = self.gpu_state != int(GPUState.AVAILABLE)
        jids = [
            None if int(self.gpu_state[g]) == int(GPUState.AVAILABLE)
            else (self.gpu_job_id[g] if int(self.gpu_state[g]) == int(GPUState.RUNNING) else -(10_000 + int(self.gpu_state[g])))
            for g in range(self.num_gpus)
        ]
        return pd.DataFrame({
            "GPU_ID": np.arange(self.num_gpus, dtype=np.int32),
            "Node_ID": np.arange(self.num_gpus, dtype=np.int32) // self.gpus_per_node,
            "IN_USE": in_use, "JOB_IDS": jids,
        })


def blox_job_order(jobs: Iterable[Job], scheduler: str = "tiresias2q", tiresias_quantum_s: float = 3600.0) -> list[Job]:
    jlist = list(jobs)
    sc = scheduler.lower()
    if sc == "fifo":
        jlist.sort(key=lambda j: (j.priority, j.submit_time_s, j.job_id))
    elif sc == "las":
        jlist.sort(key=lambda j: (j.priority, j.attained_service_s, j.submit_time_s, j.job_id))
    elif sc in ("tiresias", "tiresias2q"):
        jlist.sort(key=lambda j: (j.priority, 0 if j.attained_service_s < tiresias_quantum_s else 1,
                                  j.attained_service_s, j.submit_time_s, j.job_id))
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler}")
    return jlist


def select_preemption_victims(
    candidate: Job, running_jobs: list[Job], free_gpus: int, preemption_mode: str,
    margin_s: float = 300.0, tail_protect_s: float = 180.0,
) -> list[Job]:
    if preemption_mode == "none" or candidate.gpu_demand <= free_gpus:
        return []
    need = candidate.gpu_demand - free_gpus
    elig = [
        rj for rj in running_jobs if rj.job_id != candidate.job_id and (
            (preemption_mode == "blox_las" and rj.attained_service_s > candidate.attained_service_s)
            or (preemption_mode == "guarded" and rj.attained_service_s > candidate.attained_service_s + margin_s
                and rj.remaining_s > tail_protect_s)
        )
    ]
    if sum(j.gpu_demand for j in elig) < need:
        return []
    elig.sort(key=lambda j: (-j.attained_service_s, abs(j.gpu_demand - need), j.job_id))
    victims, reclaimed = [], 0
    for vj in elig:
        victims.append(vj)
        reclaimed += vj.gpu_demand
        if reclaimed >= need:
            return victims
    return []


def blox_reference_consolidated_place(cluster_df: pd.DataFrame, ordered_jobs: list[Job]) -> dict[str, tuple[int, ...]]:
    """Reference pandas Blox Consolidated placement for automated parity tests."""
    df, launches = cluster_df.copy(), {}
    for job in ordered_jobs:
        dem = job.gpu_demand
        free_df = df[~df["IN_USE"]]
        if len(free_df) < dem:
            continue
        nc = free_df.groupby("Node_ID")["GPU_ID"].count()
        singles = nc[nc >= dem]
        chosen: list[int] = []
        if len(singles) > 0:
            bn = min(singles.index.tolist(), key=lambda nid: (int(singles.loc[nid]), int(nid)))
            chosen = [int(g) for g in free_df.loc[free_df["Node_ID"] == bn, "GPU_ID"].sort_values().tolist()[:dem]]
        else:
            rem, used = dem, set()
            ordered_n = sorted(nc.index.tolist(), key=lambda nid: (-int(nc.loc[nid]), int(nid)))
            for nid in ordered_n:
                if rem <= 0:
                    break
                rs = [n for n in ordered_n if n not in used and int(nc.loc[n]) >= rem]
                if rs:
                    bn = min(rs, key=lambda n: (int(nc.loc[n]), int(n)))
                    chosen.extend(int(g) for g in free_df.loc[free_df["Node_ID"] == bn, "GPU_ID"].sort_values().tolist()[:rem])
                    used.add(bn)
                    rem = 0
                    break
                if nid in used:
                    continue
                nf = free_df.loc[free_df["Node_ID"] == nid, "GPU_ID"].sort_values().tolist()
                take = min(rem, len(nf))
                chosen.extend(int(g) for g in nf[:take])
                used.add(nid)
                rem -= take
        if len(chosen) == dem:
            df.loc[df["GPU_ID"].isin(chosen), "IN_USE"] = True
            df.loc[df["GPU_ID"].isin(chosen), "JOB_IDS"] = job.job_id
            launches[job.job_id] = tuple(chosen)
    return launches


# =====================================================================
# 5. Stage 2-A: 3-Zone Slack-Aware Top-K Passive PM / Drain Controller
# =====================================================================
def apply_maintenance_policy(
    now_s: float, cluster: FastClusterState, risk_snapshot: RiskSnapshot,
    queued_jobs: list[Job], running_by_id: dict[str, Job], config: SimConfig,
) -> tuple[int, list[Job], float]:
    """Return `(effective_k, migrated_jobs, migration_overhead_gpu_s)`."""
    if not config.pm_enabled or config.pm_budget_k <= 0:
        return 0, [], 0.0

    k_budget = int(config.pm_budget_k)
    hyst_exit = max(k_budget + 1, int(round(k_budget * config.pm_hysteresis_mult)))
    top_g, top_r, top_s = risk_snapshot.top_gpu_idx, risk_snapshot.top_rank, risk_snapshot.top_eff_risk
    rank_map = {int(top_g[i]): int(top_r[i]) for i in range(len(top_g))}
    risk_map = {int(top_g[i]): float(top_s[i]) for i in range(len(top_g))}

    cur_pm = [int(g) for g in np.flatnonzero(cluster.gpu_state == int(GPUState.MAINTENANCE))]
    cur_dr = [int(g) for g in np.flatnonzero(cluster.gpu_state == int(GPUState.DRAINING))]
    q_dem = sum(j.gpu_demand for j in queued_jobs)
    k_eff = min(k_budget, max(0, cluster.total_free_gpus + len(cur_pm) - q_dem)) if config.pm_budget_mode == "slack_aware" else k_budget

    still_pm: list[int] = []
    for g in cur_pm:
        if rank_map.get(g, 9999) > hyst_exit and now_s >= cluster.gpu_unavail_until[g]:
            cluster.gpu_pm_cooldown_until[g] = now_s + config.pm_cooldown_s
            cluster.set_gpu_state(g, GPUState.AVAILABLE)
        else:
            still_pm.append(g)

    still_dr: list[int] = []
    for g in cur_dr:
        if rank_map.get(g, 9999) > hyst_exit:
            cluster.set_gpu_state(g, GPUState.RUNNING, job_id=cluster.gpu_job_id[g])
        else:
            still_dr.append(g)

    if len(still_pm) > k_eff:
        still_pm.sort(key=lambda g: (-rank_map.get(g, 9999), g))
        for g in still_pm[: len(still_pm) - k_eff]:
            cluster.gpu_pm_cooldown_until[g] = now_s + config.pm_cooldown_s
            cluster.set_gpu_state(g, GPUState.AVAILABLE)
        still_pm = still_pm[len(still_pm) - k_eff :]

    active_cordon = len(still_pm) + len(still_dr)
    migrated, mig_cost_sum, migrated_ids = [], 0.0, set()

    for idx in range(len(top_g)):
        if active_cordon >= k_eff or int(top_r[idx]) > k_eff:
            break
        g = int(top_g[idx])
        st = int(cluster.gpu_state[g])
        if st in (int(GPUState.MAINTENANCE), int(GPUState.DRAINING), int(GPUState.FAILED_HARD), int(GPUState.SOFT_RESET)):
            continue
        if now_s < cluster.gpu_pm_cooldown_until[g]:
            continue

        if st == int(GPUState.AVAILABLE):
            cluster.set_gpu_state(g, GPUState.MAINTENANCE, unavail_until=now_s + config.pm_min_duration_s)
            active_cordon += 1
        elif st == int(GPUState.RUNNING):
            jid = cluster.gpu_job_id[g]
            job = running_by_id.get(jid) if jid is not None else None
            if config.drain_mode == "active_migrate" and job is not None and job.job_id not in migrated_ids:
                max_r = max(risk_map.get(ag, 0.0) for ag in job.assigned_gpus)
                unckpt = max(0.0, job.progress_s - job.last_checkpoint_progress_s)
                pot_loss = job.gpu_demand * (min(job.checkpoint_interval_s, unckpt + config.decision_interval_s) + config.restart_delay_s)
                exp_ben = max_r * min(1.0, job.remaining_s / 86_400.0) * pot_loss
                mig_cost = job.gpu_demand * config.migration_overhead_s
                if exp_ben > config.migration_benefit_ratio * mig_cost:
                    already_dr = sum(1 for ag in job.assigned_gpus if ag != g and cluster.gpu_state[ag] == int(GPUState.DRAINING))
                    job.last_checkpoint_progress_s = job.progress_s
                    job.migration_count += 1
                    job.migration_overhead_gpu_s += mig_cost
                    mig_cost_sum += mig_cost
                    cluster.set_gpu_state(g, GPUState.DRAINING, job_id=job.job_id)
                    entered = cluster.release_job(job, now_s=now_s, pm_min_duration_s=config.pm_min_duration_s)
                    active_cordon += max(0, len(entered) - already_dr)
                    job.state, job.recovery_until_s = JobState.RECOVERING, now_s + config.migration_overhead_s
                    running_by_id.pop(job.job_id, None)
                    migrated.append(job)
                    migrated_ids.add(job.job_id)
                    continue
            cluster.set_gpu_state(g, GPUState.DRAINING, job_id=jid)
            active_cordon += 1

    return k_eff, migrated, mig_cost_sum


# =====================================================================
# 6. Stage 2-B: Risk-Aware Placement (Two-Tier Top-100 + Node + 2-Opt)
# =====================================================================
def compute_job_vulnerability(job: Job, config: SimConfig) -> float:
    g, dh = float(job.gpu_demand), float(config.decision_interval_s)
    unckpt = max(0.0, job.progress_s - job.last_checkpoint_progress_s)
    ckpt_exp = config.restart_delay_s + min(job.checkpoint_interval_s, unckpt + dh)
    if config.vulnerability_mode == "non_clairvoyant":
        return float((g ** 1.25) * ckpt_exp * (1.0 + math.log1p(job.attained_service_s / max(dh, 1.0) + g)))
    return float((g ** 1.25) * ckpt_exp * (1.0 + min(job.remaining_s, 4.0 * dh) / max(dh, 1.0)))


class RiskFieldBuffers:
    """Vectorized GPU & Node risk buffers supporting both Legacy 2-Stage and Single-Stage Linear OR."""

    def __init__(self, num_gpus: int, gpus_per_node: int = GPUS_PER_NODE) -> None:
        self.num_gpus, self.gpus_per_node = num_gpus, gpus_per_node
        self.num_nodes = num_gpus // gpus_per_node
        self.gpu_eff_risk = np.zeros(num_gpus, dtype=np.float32)
        self.gpu_fused_risk = np.zeros(num_gpus, dtype=np.float32)
        self.gpu_rank = np.zeros(num_gpus, dtype=np.uint16)
        self.node_risk = np.zeros(self.num_nodes, dtype=np.float32)
        self.combined_gpu_risk = np.zeros(num_gpus, dtype=np.float32)
        self._prev_g = np.zeros(0, dtype=np.int32)
        self._prev_n = np.zeros(0, dtype=np.int32)

    def update(self, snapshot: RiskSnapshot, node_max_weight: float = 0.50) -> None:
        if len(self._prev_g):
            self.gpu_eff_risk[self._prev_g] = 0.0
            self.gpu_fused_risk[self._prev_g] = 0.0
            self.gpu_rank[self._prev_g] = 0
            self.node_risk[self._prev_n] = 0.0
        top_g = snapshot.top_gpu_idx
        if len(top_g) == 0:
            self._prev_g, self._prev_n = top_g, np.zeros(0, dtype=np.int32)
            return
        self.gpu_eff_risk[top_g] = snapshot.top_eff_risk
        self.gpu_fused_risk[top_g] = snapshot.top_fused_risk
        self.gpu_rank[top_g] = snapshot.top_rank
        touched = np.unique(top_g // self.gpus_per_node)
        mat = self.gpu_eff_risk.reshape(self.num_nodes, self.gpus_per_node)
        self.node_risk[touched] = mat[touched].mean(axis=1) + np.float32(node_max_weight) * mat[touched].max(axis=1)
        self._prev_g, self._prev_n = top_g, touched

    def update_single_stage(self, eff_dense: np.ndarray, omega_node: float = 0.50, node_agg: str = "mean") -> None:
        """Vectorized O(G) update for Single-Stage linear cost r_tilde = (1-omega)*r + omega*R_node."""
        self.gpu_eff_risk[:] = eff_dense
        self.gpu_fused_risk[:] = eff_dense
        mat = self.gpu_eff_risk.reshape(self.num_nodes, self.gpus_per_node)
        if node_agg == "max":
            self.node_risk[:] = mat.max(axis=1)
        else:
            self.node_risk[:] = mat.mean(axis=1)
        w = np.float32(omega_node)
        if w <= 0.0:
            self.combined_gpu_risk[:] = self.gpu_eff_risk
        elif w >= 1.0:
            self.combined_gpu_risk[:] = np.repeat(self.node_risk, self.gpus_per_node)
        else:
            self.combined_gpu_risk[:] = (np.float32(1.0) - w) * self.gpu_eff_risk + w * np.repeat(self.node_risk, self.gpus_per_node)
        self._prev_g = np.zeros(0, dtype=np.int32)
        self._prev_n = np.zeros(0, dtype=np.int32)


def place_consolidated_batch(cluster: FastClusterState, ordered_jobs: Sequence[Job]) -> list[tuple[Job, tuple[int, ...]]]:
    launches: list[tuple[Job, tuple[int, ...]]] = []
    nfc = cluster.node_free_count
    for job in ordered_jobs:
        dem = job.gpu_demand
        if cluster.total_free_gpus < dem:
            continue
        gpus: tuple[int, ...] | None = None
        if dem <= cluster.gpus_per_node:
            cands = np.flatnonzero(nfc >= dem)
            if len(cands):
                bn = min((int(n) for n in cands), key=lambda n: (int(nfc[n]), n))
                gpus = tuple(cluster.free_gpus_on_node(bn)[:dem])
        if gpus is None:
            ordered_n = sorted((int(n) for n in np.flatnonzero(nfc > 0)), key=lambda n: (-int(nfc[n]), n))
            rem, used, chosen = dem, set(), []
            for nid in ordered_n:
                if rem <= 0:
                    break
                rs = [n for n in ordered_n if n not in used and int(nfc[n]) >= rem]
                if rs:
                    bn = min(rs, key=lambda n: (int(nfc[n]), n))
                    chosen.extend(cluster.free_gpus_on_node(bn)[:rem])
                    rem = 0
                    break
                if nid in used:
                    continue
                nf = cluster.free_gpus_on_node(nid)
                take = min(rem, len(nf))
                chosen.extend(nf[:take])
                used.add(nid)
                rem -= take
            gpus = tuple(chosen) if len(chosen) == dem else None
        if gpus is not None:
            cluster.assign_job(job, gpus)
            launches.append((job, gpus))
    return launches


def _best_k_on_node(cluster: FastClusterState, ni: int, k: int, eff: np.ndarray) -> tuple[list[int], float, float]:
    fl = cluster.free_gpus_on_node(ni)
    if k < len(fl):
        fl.sort(key=lambda g: (float(eff[g]), g))
    picked = fl[:k]
    r_sum = sum(float(eff[g]) for g in picked)
    r_max = max((float(eff[g]) for g in picked), default=0.0)
    return picked, r_sum, r_max


def _gpus_risk_cost(gpus: Sequence[int], rb: RiskFieldBuffers, g_hot: float, g_node: float) -> float:
    eff, nr, gpn = rb.gpu_eff_risk, rb.node_risk, rb.gpus_per_node
    r_sum, r_max, seen, n_sum = 0.0, 0.0, set(), 0.0
    for g in gpus:
        rv = float(eff[g])
        r_sum += rv
        if rv > r_max:
            r_max = rv
        ni = g // gpn
        if ni not in seen:
            seen.add(ni)
            n_sum += float(nr[ni])
    return r_sum + g_hot * r_max + g_node * n_sum


def _choose_risk_weighted_gpus(cluster: FastClusterState, dem: int, rb: RiskFieldBuffers, cfg: SimConfig) -> tuple[int, ...] | None:
    if cluster.total_free_gpus < dem:
        return None
    nfc, eff, nr = cluster.node_free_count, rb.gpu_eff_risk, rb.node_risk
    gh, gn = cfg.gamma_hot, cfg.gamma_node

    if dem <= cluster.gpus_per_node:
        cands = np.flatnonzero(nfc >= dem)
        if len(cands):
            best_k, best_g = None, None
            for n in cands:
                ni = int(n)
                if nr[ni] == 0.0:
                    key = (0.0, int(nfc[ni]) - dem, ni)
                    if best_k is None or key < best_k:
                        best_k, best_g = key, cluster.free_gpus_on_node(ni)[:dem]
                else:
                    pk, rs, rm = _best_k_on_node(cluster, ni, dem, eff)
                    key = (rs + gh * rm + gn * float(nr[ni]), int(nfc[ni]) - dem, ni)
                    if best_k is None or key < best_k:
                        best_k, best_g = key, pk
            if best_g is not None:
                return tuple(best_g)

    nonempty = np.flatnonzero(nfc > 0)
    if not len(nonempty):
        return None
    n_cost: dict[int, float] = {}
    for n in nonempty:
        ni = int(n)
        if nr[ni] == 0.0:
            n_cost[ni] = 0.0
        else:
            _, rs, rm = _best_k_on_node(cluster, ni, int(nfc[ni]), eff)
            n_cost[ni] = rs + gh * rm + gn * float(nr[ni])

    ordered_n = sorted((int(n) for n in nonempty), key=lambda ni: (-int(nfc[ni]), n_cost[ni], ni))
    rem, used, chosen = dem, set(), []
    for ni in ordered_n:
        if rem <= 0:
            break
        if rem <= cluster.gpus_per_node:
            rs_nodes = [n for n in ordered_n if n not in used and int(nfc[n]) >= rem]
            if rs_nodes:
                bk, bg = None, None
                for c in rs_nodes:
                    if nr[c] == 0.0:
                        kt = (0.0, int(nfc[c]) - rem, c)
                        if bk is None or kt < bk:
                            bk, bg = kt, cluster.free_gpus_on_node(c)[:rem]
                    else:
                        pk, rs, rm = _best_k_on_node(cluster, c, rem, eff)
                        kt = (rs + gh * rm + gn * float(nr[c]), int(nfc[c]) - rem, c)
                        if bk is None or kt < bk:
                            bk, bg = kt, pk
                if bg is not None:
                    chosen.extend(bg)
                    rem = 0
                    break
        if ni in used:
            continue
        take = min(rem, int(nfc[ni]))
        pk = cluster.free_gpus_on_node(ni)[:take] if nr[ni] == 0.0 else _best_k_on_node(cluster, ni, take, eff)[0]
        chosen.extend(pk)
        used.add(ni)
        rem -= take
    return tuple(chosen) if len(chosen) == dem else None


def place_risk_weighted_batch(
    cluster: FastClusterState, ordered_jobs: Sequence[Job], rb: RiskFieldBuffers, cfg: SimConfig
) -> list[tuple[Job, tuple[int, ...]]]:
    if not ordered_jobs or cluster.total_free_gpus <= 0:
        return []
    admitted, rem_free = [], cluster.total_free_gpus
    for j in ordered_jobs:
        if j.gpu_demand <= rem_free:
            admitted.append(j)
            rem_free -= j.gpu_demand
            if rem_free == 0:
                break
    if not admitted:
        return []

    scored = sorted(((compute_job_vulnerability(j, cfg), i, j) for i, j in enumerate(admitted)),
                    key=lambda t: (-t[0], -t[2].gpu_demand, t[1]))
    launches, vulns = [], []
    for vj, _, job in scored:
        gpus = _choose_risk_weighted_gpus(cluster, job.gpu_demand, rb, cfg)
        if gpus is not None:
            cluster.assign_job(job, gpus)
            launches.append((job, gpus))
            vulns.append(vj)

    # Deterministic 2-Opt Rearrangement Swap (only triggers if any job touched Top-100 / hot node)
    if cfg.use_2opt_refine and len(launches) >= 2:
        costs = [_gpus_risk_cost(g, rb, cfg.gamma_hot, cfg.gamma_node) for _, g in launches]
        if max(costs) > 0.0:
            by_dem: dict[int, list[int]] = {}
            for idx, (job, _) in enumerate(launches):
                by_dem.setdefault(job.gpu_demand, []).append(idx)
            mut = [[j, g] for j, g in launches]
            for idxs in by_dem.values():
                if len(idxs) < 2 or (max(costs[i] for i in idxs) - min(costs[i] for i in idxs) <= 1e-12):
                    continue
                sv = sorted(idxs, key=lambda i: (-vulns[i], i))
                sc = sorted(idxs, key=lambda i: (costs[i], i))
                if [costs[i] for i in sv] != [costs[i] for i in sc]:
                    gmap = {sv[k]: mut[sc[k]][1] for k in range(len(idxs))}
                    for i in idxs:
                        job_i: Job = mut[i][0]
                        ng: tuple[int, ...] = gmap[i]
                        mut[i][1] = ng
                        job_i.assigned_gpus = ng
                        for g in ng:
                            cluster.gpu_job_id[g] = job_i.job_id
            launches = [(x[0], x[1]) for x in mut]
    return launches


# =====================================================================
# 6B. Single-Stage Joint Linear OR Solver (Task 1 & Task 2; Task 3 Plug-In)
# =====================================================================
def compute_single_stage_vuln_gpu_h(job: Job, cfg: SimConfig) -> float:
    """Non-Clairvoyant expected fault loss vulnerability V_j(t) in GPU-hours."""
    unckpt = max(0.0, job.progress_s - job.last_checkpoint_progress_s)
    if cfg.junho_lexicographic:
        return float(job.gpu_demand * (unckpt + 660.0) / 3600.0)
    dt = float(cfg.decision_interval_s)
    return float(job.gpu_demand * (cfg.restart_delay_s + min(job.checkpoint_interval_s, unckpt + dt)) / 3600.0)


def compute_single_stage_wait_cost_gpu_h(job: Job, now_s: float, cfg: SimConfig) -> float:
    """1-epoch deferral cost w_j^wait(t) in GPU-hours with anti-starvation aging."""
    wait_s = max(0.0, now_s - job.submit_time_s)
    tier = cfg.wait_tier_boost if job.attained_service_s < cfg.tiresias_quantum_s else 1.0
    phi = tier * (1.0 + wait_s / max(cfg.checkpoint_interval_s, 1.0))
    return float(job.gpu_demand * (cfg.decision_interval_s / 3600.0) * phi)


def _pick_single_stage_gpus(
    cluster: FastClusterState, dem: int, vj: float, rb: RiskFieldBuffers,
    risk_scale: float, lam_pack: float,
) -> tuple[int, ...] | None:
    if cluster.total_free_gpus < dem:
        return None
    nfc = cluster.node_free_count
    gpn = cluster.gpus_per_node
    r_tilde = rb.combined_gpu_risk
    r_2d = r_tilde.reshape(cluster.num_nodes, gpn)
    avail_2d = (cluster.gpu_state == int(GPUState.AVAILABLE)).reshape(cluster.num_nodes, gpn)

    # Exact O(N_nodes) vectorized single-node selection for dem <= gpn
    if dem <= gpn:
        cands = np.flatnonzero(nfc >= dem)
        if len(cands):
            r_sub = np.where(avail_2d[cands], r_2d[cands], np.float32(1e9))
            r_sorted = np.sort(r_sub, axis=1)
            r_sums = r_sorted[:, :dem].sum(axis=1, dtype=np.float64)
            free_after = (nfc[cands] - dem).astype(np.float64)
            costs = risk_scale * vj * r_sums + lam_pack * (free_after / float(gpn))
            bn = int(cands[int(np.lexsort((cands, free_after, costs))[0])])
            fl = cluster.free_gpus_on_node(bn)
            if dem < len(fl):
                fl.sort(key=lambda g: (float(r_tilde[g]), g))
            return tuple(fl[:dem])

    # Multi-node Gang-Job selection minimizing linear risk + excess fragmentation
    nonempty = np.flatnonzero(nfc > 0)
    if not len(nonempty):
        return None
    r_sub = np.where(avail_2d[nonempty], r_2d[nonempty], np.float32(1e9))
    r_sorted = np.sort(r_sub, axis=1)
    cnt = nfc[nonempty].astype(np.int32)
    csum = np.cumsum(r_sorted, axis=1, dtype=np.float64)
    sum_all = csum[np.arange(len(nonempty)), cnt - 1]
    per_gpu_score = risk_scale * vj * (sum_all / cnt) + (lam_pack / cnt)
    ord_idx = np.lexsort((nonempty, -cnt, per_gpu_score))
    ordered_n = nonempty[ord_idx]

    rem, used, chosen = dem, set(), []
    for n_raw in ordered_n:
        if rem <= 0:
            break
        if rem <= gpn:
            rs_nodes = np.array([int(n) for n in ordered_n if int(n) not in used and int(nfc[int(n)]) >= rem], dtype=np.int32)
            if len(rs_nodes):
                rs_sub = np.where(avail_2d[rs_nodes], r_2d[rs_nodes], np.float32(1e9))
                rs_sums = np.sort(rs_sub, axis=1)[:, :rem].sum(axis=1, dtype=np.float64)
                fa = (nfc[rs_nodes] - rem).astype(np.float64)
                c_rem = risk_scale * vj * rs_sums + lam_pack * (fa / float(gpn))
                bn = int(rs_nodes[int(np.lexsort((rs_nodes, fa, c_rem))[0])])
                fl = cluster.free_gpus_on_node(bn)
                if rem < len(fl):
                    fl.sort(key=lambda g: (float(r_tilde[g]), g))
                chosen.extend(fl[:rem])
                rem = 0
                break
        ni = int(n_raw)
        if ni in used:
            continue
        take = min(rem, int(nfc[ni]))
        fl = cluster.free_gpus_on_node(ni)
        if take < len(fl):
            fl.sort(key=lambda g: (float(r_tilde[g]), g))
        chosen.extend(fl[:take])
        used.add(ni)
        rem -= take
    return tuple(chosen) if len(chosen) == dem else None


def solve_single_stage_epoch(
    now_s: float, cluster: FastClusterState, ordered_jobs: Sequence[Job],
    rb: RiskFieldBuffers, cfg: SimConfig, epoch_idx: int = 0, telemetry: Any = None,
) -> tuple[list[tuple[Job, tuple[int, ...]]], int]:
    """Single-Stage linear OR solver: decides admission y_j, GPU assignment x_{j,i}, node packing z_{j,s}.

    Returns `(launches, deferral_count)`. Pluggable entry point for Track B (greedy / sa / tabu / milp).
    """
    if not ordered_jobs or cluster.total_free_gpus <= 0:
        return [], 0

    risk_scale = cfg.beta_risk if cfg.beta_risk > 0.0 else 1.0
    lam_pack = 0.0 if cfg.junho_lexicographic else cfg.lambda_pack
    gpn = cluster.gpus_per_node
    r_tilde = rb.combined_gpu_risk

    # Select candidate batch up to available capacity (preserving Blox Tiresias order), then place highest-V_j first
    cand_batch, rem_free = [], cluster.total_free_gpus
    for idx, j in enumerate(ordered_jobs):
        if j.gpu_demand <= rem_free:
            cand_batch.append((compute_single_stage_vuln_gpu_h(j, cfg), idx, j))
            rem_free -= j.gpu_demand
            if rem_free == 0:
                break
    if not cand_batch:
        return [], 0

    cand_batch.sort(key=lambda t: (-t[0], -t[2].gpu_demand, t[1]))

    # Track B pluggable solver dispatch (exact shared linear objective, NO 2-Opt)
    if cfg.solver_mode != "legacy_2opt":
        if str(THIS_DIR) not in sys.path:
            sys.path.insert(0, str(THIS_DIR))
        from single_stage_solvers import dispatch_single_stage_solver
        demands = [j.gpu_demand for _, _, j in cand_batch]
        vulns_s = [float(v) * risk_scale for v, _, _ in cand_batch]
        init_avail = (cluster.gpu_state == int(GPUState.AVAILABLE))
        init_nf = cluster.node_free_count.copy()
        assigned = dispatch_single_stage_solver(
            cfg.solver_mode, demands, vulns_s, r_tilde, init_avail, init_nf,
            gpn, lam_pack, seed=cfg.seed + epoch_idx, telemetry=telemetry,
        )
        launches_s: list[tuple[Job, tuple[int, ...]]] = []
        for (_, _, job), gpus in zip(cand_batch, assigned):
            cluster.assign_job(job, gpus)
            launches_s.append((job, gpus))
        return launches_s, 0
    launches: list[tuple[Job, tuple[int, ...]]] = []
    vulns: list[float] = []
    r_sums: list[float] = []
    defer_count = 0

    for vj, _, job in cand_batch:
        gpus = _pick_single_stage_gpus(cluster, job.gpu_demand, vj, rb, risk_scale, lam_pack)
        if gpus is None:
            continue
        r_sum = float(sum(float(r_tilde[g]) for g in gpus))
        if cfg.allow_deferral and (not cfg.junho_lexicographic) and cfg.beta_risk > 0.0 and r_sum > 0.0:
            min_nodes = (job.gpu_demand + gpn - 1) // gpn
            used_nodes = len({g // gpn for g in gpus})
            excess_nodes = max(0, used_nodes - min_nodes)
            launch_cost = cfg.beta_risk * vj * r_sum + lam_pack * excess_nodes
            w_wait = compute_single_stage_wait_cost_gpu_h(job, now_s, cfg)
            if launch_cost > w_wait:
                defer_count += 1
                continue
        cluster.assign_job(job, gpus)
        launches.append((job, gpus))
        vulns.append(vj)
        r_sums.append(r_sum)

    # Deterministic 2-Opt swap across admitted same-demand jobs on the exact linear objective sum(V_j * sum r_tilde)
    if cfg.use_2opt_refine and len(launches) >= 2 and max(r_sums) > 0.0:
        by_dem: dict[int, list[int]] = {}
        for idx, (job, _) in enumerate(launches):
            by_dem.setdefault(job.gpu_demand, []).append(idx)
        mut = [[j, g] for j, g in launches]
        for idxs in by_dem.values():
            if len(idxs) < 2 or (max(r_sums[i] for i in idxs) - min(r_sums[i] for i in idxs) <= 1e-12):
                continue
            sv = sorted(idxs, key=lambda i: (-vulns[i], i))
            sc = sorted(idxs, key=lambda i: (r_sums[i], i))
            if [r_sums[i] for i in sv] != [r_sums[i] for i in sc]:
                gmap = {sv[k]: mut[sc[k]][1] for k in range(len(idxs))}
                for i in idxs:
                    job_i: Job = mut[i][0]
                    ng: tuple[int, ...] = gmap[i]
                    mut[i][1] = ng
                    job_i.assigned_gpus = ng
                    for g in ng:
                        cluster.gpu_job_id[g] = job_i.job_id
        launches = [(x[0], x[1]) for x in mut]
    return launches, defer_count


# =====================================================================
# 7. Decomposed 7-Metric Loss Ledger & Surge Frame Recorder
# =====================================================================
@dataclass
class SimulationResult:
    config: SimConfig
    summary: dict[str, Any]
    daily_timeline: list[dict[str, Any]]
    surge_frames: list[dict[str, Any]]
    job_jcts_all: np.ndarray
    job_jcts_ge8: np.ndarray
    hit_events: list[dict[str, Any]] = field(default_factory=list)


class LossLedger:
    def __init__(self, config: SimConfig, num_gpus: int) -> None:
        self.config = config
        self.num_gpus = int(num_gpus)
        self.warmup_s = float(config.warmup_hours * 3600.0)

        self.ss_fail_lost_s = self.ss_ckpt_s = self.ss_restart_s = 0.0
        self.ss_hits = self.ss_hits_ge8 = self.ss_aff_gpus = 0
        self.ss_xid_ep = self.ss_xid_hard = self.ss_xid_43 = 0
        self.ss_av_pm = self.ss_av_idle = self.ss_sib = self.ss_down = self.ss_no_int43 = 0
        self.full_fail_lost_s = 0.0
        self.full_hits = 0

        self.ss_raw_risk_s = self.ss_vuln_risk = 0.0
        self.ss_pm_s = self.ss_drain_s = self.ss_hard_s = self.ss_soft_s = 0.0
        self.ss_mig_s = self.ss_prm_s = 0.0
        self.ss_mig_n = self.ss_prm_n = self.ss_deferrals = 0
        self.ss_run_s = self.ss_tot_s = self.ss_keff_sum = 0.0
        self.ss_epochs = 0
        self.ss_keff_min = config.pm_budget_k if config.pm_enabled else 0

        self._daily: dict[int, dict[str, float]] = {}
        self.surge_frames: list[dict[str, Any]] = []
        self._evs: list[list[Any]] = []

    def _day(self, now_s: float) -> dict[str, float]:
        d = int(max(0.0, now_s) // 86_400.0)
        b = self._daily.get(d)
        if b is None:
            b = {"day_idx": float(d), "xid_events": 0.0, "job_interruptions": 0.0, "avoided_by_pm": 0.0,
                 "avoided_by_idle": 0.0, "rollback_gpu_s": 0.0, "lost_gpu_s": 0.0, "pm_gpu_s": 0.0,
                 "running_gpu_s": 0.0, "total_gpu_s": 0.0}
            self._daily[d] = b
        return b

    def _in_surge(self, ep: int) -> bool:
        return self.config.record_surge_frames and any(s <= ep <= e for s, e in self.config.surge_epoch_windows)

    def log_surge_event(self, ep: int, t_s: float, etype: str, detail: str) -> None:
        if self._in_surge(ep) and len(self._evs) < 40:
            self._evs.append([round(t_s, 1), etype, detail])

    def record_fault(self, now_s: float, is_hard: bool, is_43: bool, outcome: str,
                     rb_s: float = 0.0, rs_s: float = 0.0, gpus: int = 0) -> None:
        day = self._day(now_s)
        day["xid_events"] += 1.0
        lost = rb_s + rs_s
        if outcome == "interrupted_job":
            self.full_fail_lost_s += lost
            self.full_hits += 1
            day["job_interruptions"] += 1.0
            day["rollback_gpu_s"] += rb_s
            day["lost_gpu_s"] += lost
        elif outcome == "avoided_pm":
            day["avoided_by_pm"] += 1.0
        elif outcome == "avoided_idle":
            day["avoided_by_idle"] += 1.0
        if now_s < self.warmup_s:
            return
        self.ss_xid_ep += 1
        self.ss_xid_hard += int(is_hard)
        self.ss_xid_43 += int(is_43)
        if outcome == "interrupted_job":
            self.ss_fail_lost_s += lost
            self.ss_ckpt_s += rb_s
            self.ss_restart_s += rs_s
            self.ss_hits += 1
            self.ss_aff_gpus += gpus
            self.ss_hits_ge8 += int(gpus >= 8)
        elif outcome == "avoided_pm":
            self.ss_av_pm += 1
        elif outcome == "avoided_idle":
            self.ss_av_idle += 1
        elif outcome == "sibling_already_interrupted":
            self.ss_sib += 1
        elif outcome == "already_down":
            self.ss_down += 1
        elif outcome == "soft43_no_interrupt":
            self.ss_no_int43 += 1

    def record_tick(
        self, ep: int, now_s: float, dt_s: float, cluster: FastClusterState,
        running_jobs: list[Job], q_cnt: int, comp_cnt: int, rb: RiskFieldBuffers,
        snap: RiskSnapshot, k_eff: int,
    ) -> None:
        st = cluster.gpu_state
        n_run = int((st == int(GPUState.RUNNING)).sum())
        n_dr = int((st == int(GPUState.DRAINING)).sum())
        n_pm = int((st == int(GPUState.MAINTENANCE)).sum())
        n_hd = int((st == int(GPUState.FAILED_HARD)).sum())
        n_sf = int((st == int(GPUState.SOFT_RESET)).sum())
        act_s, pm_s, tot_s = (n_run + n_dr) * dt_s, n_pm * dt_s, self.num_gpus * dt_s
        day = self._day(now_s)
        day["running_gpu_s"] += act_s
        day["pm_gpu_s"] += pm_s
        day["total_gpu_s"] += tot_s

        if now_s >= self.warmup_s:
            self.ss_epochs += 1
            self.ss_run_s += act_s
            self.ss_tot_s += tot_s
            self.ss_pm_s += pm_s
            self.ss_drain_s += n_dr * dt_s
            self.ss_hard_s += n_hd * dt_s
            self.ss_soft_s += n_sf * dt_s
            if self.config.pm_enabled:
                self.ss_keff_sum += float(k_eff)
                self.ss_keff_min = min(self.ss_keff_min, k_eff)
            if self.config.optimization_stage == "single_stage":
                busy_all = (st == int(GPUState.RUNNING)) | (st == int(GPUState.DRAINING))
                if busy_all.any():
                    self.ss_raw_risk_s += float(rb.gpu_eff_risk[busy_all].sum()) * dt_s
            elif len(snap.top_gpu_idx):
                tg = snap.top_gpu_idx
                busy = (st[tg] == int(GPUState.RUNNING)) | (st[tg] == int(GPUState.DRAINING))
                if busy.any():
                    eff = rb.gpu_eff_risk
                    self.ss_raw_risk_s += float(eff[tg[busy]].sum()) * dt_s
                    jacc: dict[str, float] = {}
                    for gv in tg[busy]:
                        jid = cluster.gpu_job_id[int(gv)]
                        if jid is not None:
                            jacc[jid] = jacc.get(jid, 0.0) + float(eff[int(gv)])
                    if jacc:
                        rmap = {j.job_id: j for j in running_jobs}
                        for jid, rsum in jacc.items():
                            if jid in rmap:
                                self.ss_vuln_risk += compute_job_vulnerability(rmap[jid], self.config) * rsum * dt_s

        if self._in_surge(ep):
            gpn = cluster.gpus_per_node
            s2 = st.reshape(cluster.num_nodes, gpn)
            nodes = [
                [int((s2[n] == int(GPUState.RUNNING)).sum()), int((s2[n] == int(GPUState.DRAINING)).sum()),
                 int((s2[n] == int(GPUState.MAINTENANCE)).sum()), int((s2[n] == int(GPUState.FAILED_HARD)).sum()),
                 int((s2[n] == int(GPUState.SOFT_RESET)).sum()), int(round(float(rb.node_risk[n]) * 1000.0))]
                for n in range(cluster.num_nodes)
            ]
            hot = sorted(range(cluster.num_nodes),
                         key=lambda n: (-(nodes[n][3] + nodes[n][4]), -nodes[n][5], -(nodes[n][2] + nodes[n][1]), n))[:16]
            b1m = {int(snap.top_gpu_idx[i]): float(snap.top_b1_risk[i]) for i in range(len(snap.top_gpu_idx))} if snap.top_b1_risk is not None else {}
            b2m = {int(snap.top_gpu_idx[i]): float(snap.top_b2_risk[i]) for i in range(len(snap.top_gpu_idx))} if snap.top_b2_risk is not None else {}
            hotspots = []
            for n in hot:
                slots = []
                for sl in range(gpn):
                    gi = n * gpn + sl
                    rk = int(rb.gpu_rank[gi])
                    zone = 3 if rk == 0 else (1 if (self.config.pm_enabled and rk <= k_eff) else 2)
                    jid = cluster.gpu_job_id[gi]
                    slots.append([gi, int(st[gi]), jid[-4:] if jid else "", round(float(rb.gpu_fused_risk[gi]), 4),
                                  round(b1m.get(gi, 0.0), 4), round(b2m.get(gi, 0.0), 4), rk, zone])
                hotspots.append({"node": n, "slots": slots})
            self.surge_frames.append({
                "ep": ep, "t_s": round(now_s, 1), "q": q_cnt, "comp": comp_cnt, "k_eff": k_eff,
                "hits": self.ss_hits, "lost_h": round(self.ss_fail_lost_s / 3600.0, 3),
                "nodes": nodes, "hotspots": hotspots, "evs": list(self._evs),
            })
        self._evs = []

    def finalize(self, all_jobs: list[Job], sim_end_s: float) -> SimulationResult:
        ss = [j for j in all_jobs if not j.in_warmup]
        comp = [j for j in ss if j.state == JobState.COMPLETED]
        jcts = np.array([j.completion_s - j.submit_time_s for j in comp], dtype=np.float64)
        waits = np.array([max(0.0, j.first_start_s - j.submit_time_s) for j in comp if j.first_start_s >= 0.0], dtype=np.float64)
        ge8 = np.array([j.completion_s - j.submit_time_s for j in comp if j.gpu_demand >= 8], dtype=np.float64)
        tot_av = self.ss_av_pm + self.ss_av_idle
        c = self.config
        summary = {
            "run_id": c.run_id, "policy_name": c.policy_name, "scheduler": c.scheduler,
            "optimization_stage": c.optimization_stage, "top_pct": c.top_pct,
            "omega_node": c.omega_node, "node_agg": c.node_agg, "beta_risk": c.beta_risk,
            "lambda_pack": c.lambda_pack, "allow_deferral": c.allow_deferral,
            "junho_lexicographic": c.junho_lexicographic, "soft_deferral_count": self.ss_deferrals,
            "preemption_mode": c.preemption_mode, "risk_source": c.risk_source,
            "placement_mode": c.placement_mode, "vulnerability_mode": c.vulnerability_mode,
            "pm_enabled": c.pm_enabled, "pm_budget_k": c.pm_budget_k, "pm_budget_mode": c.pm_budget_mode,
            "drain_mode": c.drain_mode, "xid_severity_mode": c.xid_severity_mode, "rho_43": c.rho_43,
            "node_correlated_fault": c.node_correlated_fault, "checkpoint_interval_s": c.checkpoint_interval_s,
            "restart_delay_s": c.restart_delay_s, "load_scale": c.load_scale, "faults_enabled": c.faults_enabled,
            "checkpoint_rollback_gpu_s": self.ss_ckpt_s,
            "restart_overhead_gpu_s": self.ss_restart_s,
            "job_failure_lost_gpu_s": self.ss_fail_lost_s,
            "job_failure_lost_gpu_hours": self.ss_fail_lost_s / 3600.0,
            "checkpoint_rollback_gpu_hours": self.ss_ckpt_s / 3600.0,
            "restart_overhead_gpu_hours": self.ss_restart_s / 3600.0,
            "active_xid_job_interruptions": self.ss_hits,
            "large_job_interruptions_ge8": self.ss_hits_ge8,
            "affected_job_gpus_total": self.ss_aff_gpus,
            "xid_gpu_episodes_total": self.ss_xid_ep, "xid_hard_episodes": self.ss_xid_hard, "xid_soft43_episodes": self.ss_xid_43,
            "avoided_xid_on_idle_total": tot_av, "avoided_xid_by_pm": self.ss_av_pm, "avoided_xid_by_placement_idle": self.ss_av_idle,
            "xid_same_job_sibling": self.ss_sib, "xid_already_down": self.ss_down, "xid_soft43_no_interrupt": self.ss_no_int43,
            "idle_avoidance_rate": tot_av / max(self.ss_hits + tot_av, 1),
            "raw_risk_exposure_gpu_hours": self.ss_raw_risk_s / 3600.0,
            "vuln_weighted_risk_exposure": self.ss_vuln_risk,
            "full_job_failure_lost_gpu_hours": self.full_fail_lost_s / 3600.0,
            "full_active_xid_interruptions": self.full_hits,
            "pm_capacity_downtime_gpu_hours": self.ss_pm_s / 3600.0,
            "drain_blocked_gpu_hours": self.ss_drain_s / 3600.0,
            "hard_fault_downtime_gpu_hours": self.ss_hard_s / 3600.0,
            "soft_reset_downtime_gpu_hours": self.ss_soft_s / 3600.0,
            "migration_overhead_gpu_hours": self.ss_mig_s / 3600.0, "migration_count": self.ss_mig_n,
            "scheduler_preemption_overhead_gpu_hours": self.ss_prm_s / 3600.0, "scheduler_preemption_count": self.ss_prm_n,
            "total_submitted_jobs": len(ss), "completed_jobs": len(comp), "incomplete_jobs": len(ss) - len(comp),
            "completion_rate": len(comp) / max(len(ss), 1),
            "mean_jct_s": float(jcts.mean()) if len(jcts) else 0.0,
            "median_jct_s": float(np.median(jcts)) if len(jcts) else 0.0,
            "p95_jct_s": float(np.quantile(jcts, 0.95)) if len(jcts) else 0.0,
            "ge8_mean_jct_s": float(ge8.mean()) if len(ge8) else 0.0,
            "ge8_p95_jct_s": float(np.quantile(ge8, 0.95)) if len(ge8) else 0.0,
            "mean_queue_wait_s": float(waits.mean()) if len(waits) else 0.0,
            "p95_queue_wait_s": float(np.quantile(waits, 0.95)) if len(waits) else 0.0,
            "gpu_utilization": self.ss_run_s / max(self.ss_tot_s, 1.0),
            "makespan_s": max((j.completion_s for j in comp), default=sim_end_s),
            "effective_k_mean": (self.ss_keff_sum / max(self.ss_epochs, 1)) if c.pm_enabled else 0.0,
            "effective_k_min": self.ss_keff_min if c.pm_enabled else 0,
        }
        daily_rows, cum_l, cum_rb = [], 0.0, 0.0
        for d_idx in sorted(self._daily):
            d = self._daily[d_idx]
            lh = d["lost_gpu_s"] / 3600.0
            rb_d = d["rollback_gpu_s"]
            cum_l += lh
            cum_rb += rb_d
            daily_rows.append({
                "day_idx": int(d["day_idx"]), "xid_events": int(d["xid_events"]),
                "job_interruptions": int(d["job_interruptions"]), "avoided_by_pm": int(d["avoided_by_pm"]),
                "avoided_by_idle": int(d["avoided_by_idle"]),
                "rollback_gpu_s": rb_d, "cum_rollback_gpu_s": cum_rb, "lost_gpu_s": d["lost_gpu_s"],
                "lost_gpu_hours": lh, "cum_lost_gpu_hours": cum_l,
                "pm_gpu_hours": d["pm_gpu_s"] / 3600.0, "utilization": d["running_gpu_s"] / max(d["total_gpu_s"], 1.0),
            })
        return SimulationResult(c, summary, daily_rows, self.surge_frames, jcts, ge8)


# =====================================================================
# 8. Core 5-Minute Decision Epoch Replay Engine
# =====================================================================
def _advance_job(job: Job, elapsed_s: float) -> None:
    if elapsed_s <= 0.0:
        return
    job.progress_s += elapsed_s
    job.remaining_s = max(0.0, job.remaining_s - elapsed_s)
    job.attained_service_s += elapsed_s * job.gpu_demand
    if job.checkpoint_interval_s > 0.0:
        ckpt_pos = int(job.progress_s // job.checkpoint_interval_s) * job.checkpoint_interval_s
        if ckpt_pos > job.last_checkpoint_progress_s:
            job.last_checkpoint_progress_s = ckpt_pos


class RiskLabBloxEngine:
    def __init__(
        self, topology: TopologyFeed, jobs: Sequence[Job], fault_feed: FaultTapeFeed,
        risk_feed: CSRRiskFeed | DenseRiskFeed | None, config: SimConfig, num_epochs: int,
    ) -> None:
        self.topology = topology
        self.all_jobs = sorted(jobs, key=lambda j: (j.submit_time_s, j.job_id))
        self.fault_feed = fault_feed
        self.risk_feed = risk_feed if risk_feed is not None else CSRRiskFeed.empty(num_epochs)
        self.config = config
        self.num_epochs = (
            min(int(num_epochs), max(1, int(round(config.max_hours * 3600.0 / config.decision_interval_s))))
            if config.max_hours is not None else int(num_epochs)
        )
        self.cluster = FastClusterState(topology.num_gpus, topology.gpus_per_node)
        self.risk_buf = RiskFieldBuffers(topology.num_gpus, topology.gpus_per_node)
        self.ledger = LossLedger(config, topology.num_gpus)
        self.solver_telemetry: Any = None
        if config.solver_mode != "legacy_2opt":
            if str(THIS_DIR) not in sys.path:
                sys.path.insert(0, str(THIS_DIR))
            from single_stage_solvers import SolverTelemetry
            self.solver_telemetry = SolverTelemetry()

    def _expand_targets(self, ev: FaultEvent) -> list[int]:
        if not self.config.node_correlated_fault:
            return [ev.gpu_idx]
        base = ev.node_idx * self.topology.gpus_per_node
        return [ev.gpu_idx] + [g for g in range(base, base + self.topology.gpus_per_node) if g != ev.gpu_idx]

    def _fault_semantics(self, ev: FaultEvent) -> tuple[bool, bool]:
        if self.config.xid_severity_mode == "uniform_hardware":
            return True, True
        if self.config.xid_severity_mode == "differentiated_43_31":
            if ev.is_xid43:
                if self.config.rho_43 <= 0.0:
                    return False, False
                if self.config.rho_43 >= 1.0:
                    return True, False
                return (deterministic_unit_float(self.config.seed, f"xid43_cluster_{ev.cluster_id}") < self.config.rho_43), False
            return True, ev.is_hard_xid
        raise ValueError(f"Unsupported xid_severity_mode: {self.config.xid_severity_mode}")

    def run(self) -> SimulationResult:
        dt, cfg, cl, led = float(self.config.decision_interval_s), self.config, self.cluster, self.ledger
        running_by_id: dict[str, Job] = {}
        queued: list[Job] = []
        recovering: list[Job] = []
        job_clock: dict[str, float] = {}
        hit_events: list[dict[str, Any]] = []
        completed_cnt = job_cur = 0
        n_jobs = len(self.all_jobs)

        for ep in range(self.num_epochs):
            t_now, t_prev = ep * dt, max(0.0, (ep - 1) * dt)

            # 1 & 2. Sub-epoch chronological faults + running job progress
            if ep > 0:
                sib_gpus: set[int] = set()
                if cfg.faults_enabled:
                    for ev in self.fault_feed.events_in_epoch(ep):
                        t_f = max(t_prev, min(t_now, ev.onset_s))
                        int_job, hard_dn = self._fault_semantics(ev)
                        down_s = cfg.hard_xid_repair_s if hard_dn else cfg.soft_xid_reset_s
                        f_state = GPUState.FAILED_HARD if hard_dn else GPUState.SOFT_RESET

                        for tg in self._expand_targets(ev):
                            is_pri = (tg == ev.gpu_idx)
                            cur_st, jid = int(cl.gpu_state[tg]), cl.gpu_job_id[tg]

                            # Complete job first if it already finished before t_f
                            if cur_st in (int(GPUState.RUNNING), int(GPUState.DRAINING)) and jid in running_by_id:
                                jo = running_by_id[jid]
                                tl = job_clock.get(jid, t_prev)
                                if jo.remaining_s <= max(0.0, t_f - tl) + 1e-9:
                                    t_done = tl + jo.remaining_s
                                    _advance_job(jo, jo.remaining_s)
                                    jo.state, jo.completion_s = JobState.COMPLETED, t_done
                                    cl.release_job(jo, now_s=t_done, pm_min_duration_s=cfg.pm_min_duration_s)
                                    running_by_id.pop(jid, None)
                                    job_clock.pop(jid, None)
                                    completed_cnt += 1
                                    cur_st, jid = int(cl.gpu_state[tg]), None

                            if cur_st in (int(GPUState.RUNNING), int(GPUState.DRAINING)) and jid in running_by_id:
                                jo = running_by_id[jid]
                                if int_job:
                                    _advance_job(jo, max(0.0, t_f - job_clock.get(jid, t_prev)))
                                    rb_s = max(0.0, jo.progress_s - jo.last_checkpoint_progress_s)
                                    jo.progress_s = jo.last_checkpoint_progress_s
                                    jo.remaining_s = min(jo.duration_s, jo.remaining_s + rb_s)
                                    rb_gs, rs_gs = jo.gpu_demand * rb_s, jo.gpu_demand * cfg.restart_delay_s
                                    jo.restart_count += 1
                                    jo.checkpoint_rollback_gpu_s += rb_gs
                                    jo.restart_overhead_gpu_s += rs_gs
                                    jo.failure_lost_gpu_s += rb_gs + rs_gs
                                    if t_f >= led.warmup_s:
                                        hit_events.append({
                                            "job_id": jo.job_id,
                                            "gpu_demand": int(jo.gpu_demand),
                                            "duration_s": float(jo.duration_s),
                                            "launch_epoch": int(jo.last_launch_epoch),
                                            "first_launch_epoch": int(jo.first_launch_epoch),
                                            "hit_epoch": int(ep),
                                            "onset_s": float(t_f),
                                            "victim_gpu": int(tg),
                                            "victim_node": int(tg // cl.gpus_per_node),
                                            "xid_code": int(ev.xid_code),
                                            "rollback_gpu_s": float(rb_gs),
                                            "restart_gpu_s": float(rs_gs),
                                            "launch_nodes": ",".join(str(n) for n in sorted({g // cl.gpus_per_node for g in jo.assigned_gpus})),
                                            "launch_gpus": ",".join(str(g) for g in jo.assigned_gpus),
                                        })
                                    for ag in jo.assigned_gpus:
                                        if ag != tg:
                                            sib_gpus.add(ag)
                                    cl.release_job(jo, now_s=t_f, pm_min_duration_s=cfg.pm_min_duration_s, skip_gpus={tg})
                                    cl.set_gpu_state(tg, f_state, unavail_until=t_f + down_s)
                                    jo.state, jo.recovery_until_s = JobState.RECOVERING, t_f + cfg.restart_delay_s
                                    running_by_id.pop(jid, None)
                                    job_clock.pop(jid, None)
                                    recovering.append(jo)
                                    led.record_fault(t_f, ev.is_hard_xid, ev.is_xid43, "interrupted_job", rb_gs, rs_gs, jo.gpu_demand)
                                    led.log_surge_event(ep, t_f, "xid_hit_job", f"XID{ev.xid_code}@gpu{tg} killed #{jo.job_id[-4:]}({jo.gpu_demand}g)")
                                elif is_pri:
                                    led.record_fault(t_f, ev.is_hard_xid, ev.is_xid43, "soft43_no_interrupt")
                            else:
                                if is_pri:
                                    if tg in sib_gpus:
                                        out = "sibling_already_interrupted"
                                    elif cur_st == int(GPUState.MAINTENANCE):
                                        out = "avoided_pm"
                                        led.log_surge_event(ep, t_f, "xid_avoided_pm", f"XID{ev.xid_code}@gpu{tg} avoided(PM)")
                                    elif cur_st == int(GPUState.AVAILABLE):
                                        out = "avoided_idle"
                                        led.log_surge_event(ep, t_f, "xid_avoided_idle", f"XID{ev.xid_code}@gpu{tg} avoided(Idle)")
                                    else:
                                        out = "already_down"
                                    led.record_fault(t_f, ev.is_hard_xid, ev.is_xid43, out)
                                if cur_st in (int(GPUState.AVAILABLE), int(GPUState.MAINTENANCE), int(GPUState.FAILED_HARD), int(GPUState.SOFT_RESET)):
                                    new_u = max(cl.gpu_unavail_until[tg], t_f + down_s)
                                    if cur_st == int(GPUState.FAILED_HARD) or hard_dn:
                                        tst = GPUState.FAILED_HARD
                                    elif cur_st == int(GPUState.MAINTENANCE):
                                        tst = GPUState.MAINTENANCE
                                    else:
                                        tst = f_state
                                    cl.set_gpu_state(tg, tst, unavail_until=new_u)

                done_ids = []
                for jid, jo in running_by_id.items():
                    tl = job_clock.get(jid, t_prev)
                    drem = max(0.0, t_now - tl)
                    if jo.remaining_s <= drem + 1e-9:
                        t_done = tl + jo.remaining_s
                        _advance_job(jo, jo.remaining_s)
                        jo.state, jo.completion_s = JobState.COMPLETED, t_done
                        cl.release_job(jo, now_s=t_done, pm_min_duration_s=cfg.pm_min_duration_s)
                        done_ids.append(jid)
                        completed_cnt += 1
                    else:
                        _advance_job(jo, drem)
                        job_clock[jid] = t_now
                for jid in done_ids:
                    running_by_id.pop(jid, None)
                    job_clock.pop(jid, None)

            # 3. Complete GPU & Job recoveries (vectorized GPU check)
            dmask = (cl.gpu_state == int(GPUState.FAILED_HARD)) | (cl.gpu_state == int(GPUState.SOFT_RESET))
            if dmask.any():
                for g in np.flatnonzero(dmask & (cl.gpu_unavail_until <= t_now + 1e-9)):
                    cl.set_gpu_state(int(g), GPUState.AVAILABLE)
            if recovering:
                still_r = []
                for rj in recovering:
                    if t_now >= rj.recovery_until_s - 1e-9:
                        rj.state = JobState.QUEUED
                        queued.append(rj)
                    else:
                        still_r.append(rj)
                recovering = still_r

            # 4. Admit newly arrived jobs
            while job_cur < n_jobs and self.all_jobs[job_cur].submit_time_s <= t_now + 1e-9:
                jn = self.all_jobs[job_cur]
                jn.state = JobState.QUEUED
                queued.append(jn)
                job_cur += 1

            # 5. Causal Risk Snapshot / Buffer Update
            if cfg.optimization_stage == "single_stage":
                if isinstance(self.risk_feed, DenseRiskFeed):
                    eff_dense = self.risk_feed.dense_epoch(ep)
                    snap = self.risk_feed.snapshot(ep) if cfg.record_surge_frames else RiskSnapshot(ep, CSRRiskFeed._E_I32, CSRRiskFeed._E_F32, CSRRiskFeed._E_F32, None, None, CSRRiskFeed._E_U16)
                else:
                    snap = self.risk_feed.snapshot(ep)
                    eff_dense = np.zeros(self.topology.num_gpus, dtype=np.float32)
                    if len(snap.top_gpu_idx) and cfg.top_pct > 0.0:
                        k_cut = min(self.topology.num_gpus, int(math.ceil(cfg.top_pct / 100.0 * self.topology.num_gpus)))
                        keep = snap.top_rank <= k_cut
                        if keep.any():
                            eff_dense[snap.top_gpu_idx[keep]] = snap.top_fused_risk[keep]
                self.risk_buf.update_single_stage(eff_dense, omega_node=(0.0 if cfg.junho_lexicographic else cfg.omega_node), node_agg=cfg.node_agg)
                k_eff = 0
            else:
                snap = self.risk_feed.snapshot(ep)
                self.risk_buf.update(snap, node_max_weight=cfg.node_risk_max_weight)
                # 6. Stage 2-A: Resource-Constrained Passive PM / Drain (Legacy 2-Stage only)
                k_eff, migrated, mig_s = apply_maintenance_policy(t_now, cl, snap, queued, running_by_id, cfg)
                if migrated:
                    for mj in migrated:
                        job_clock.pop(mj.job_id, None)
                        recovering.append(mj)
                    if t_now >= led.warmup_s:
                        led.ss_mig_n += len(migrated)
                        led.ss_mig_s += mig_s

            # 7 & 8. Job Ordering (+ Optional Preemption) & Single-Stage / Legacy Placement
            if queued:
                ordered_q = blox_job_order(queued, cfg.scheduler, cfg.tiresias_quantum_s)
                if cfg.preemption_mode != "none" and running_by_id:
                    for cand in ordered_q:
                        if cand.gpu_demand <= cl.total_free_gpus:
                            continue
                        victims = select_preemption_victims(
                            cand, list(running_by_id.values()), cl.total_free_gpus,
                            cfg.preemption_mode, cfg.preempt_margin_s, cfg.preempt_tail_protect_s,
                        )
                        if victims:
                            pov = 0.0
                            for vj in victims:
                                vj.last_checkpoint_progress_s = vj.progress_s
                                vj.preemption_count += 1
                                ov = vj.gpu_demand * cfg.preempt_overhead_s
                                vj.preemption_overhead_gpu_s += ov
                                pov += ov
                                cl.release_job(vj, now_s=t_now, pm_min_duration_s=cfg.pm_min_duration_s)
                                running_by_id.pop(vj.job_id, None)
                                job_clock.pop(vj.job_id, None)
                                vj.state = JobState.QUEUED
                                queued.append(vj)
                            if t_now >= led.warmup_s:
                                led.ss_prm_n += len(victims)
                                led.ss_prm_s += pov
                    ordered_q = blox_job_order(queued, cfg.scheduler, cfg.tiresias_quantum_s)

                if cl.total_free_gpus > 0:
                    if cfg.optimization_stage == "single_stage" and cfg.placement_mode == "risk_weighted":
                        launches, n_def = solve_single_stage_epoch(
                            t_now, cl, ordered_q, self.risk_buf, cfg,
                            epoch_idx=ep, telemetry=(self.solver_telemetry if t_now >= led.warmup_s else None),
                        )
                        if n_def and t_now >= led.warmup_s:
                            led.ss_deferrals += n_def
                    else:
                        launches = (
                            place_consolidated_batch(cl, ordered_q)
                            if cfg.placement_mode == "consolidated"
                            else place_risk_weighted_batch(cl, ordered_q, self.risk_buf, cfg)
                        )
                    if launches:
                        l_ids = set()
                        for jo, _ in launches:
                            jo.last_launch_epoch = ep
                            if jo.first_start_s < 0.0:
                                jo.first_start_s = t_now
                                jo.first_launch_epoch = ep
                                jo.first_launch_gpus = jo.assigned_gpus
                            running_by_id[jo.job_id] = jo
                            job_clock[jo.job_id] = t_now
                            l_ids.add(jo.job_id)
                        queued = [j for j in queued if j.job_id not in l_ids]

            # 9. Record Decomposed Ledger Tick
            led.record_tick(ep, t_now, dt, cl, list(running_by_id.values()), len(queued), completed_cnt, self.risk_buf, snap, k_eff)

        if self.fault_feed.compute_digest() != self.fault_feed.expected_digest:
            raise AssertionError("Passive Avoidance violation: FaultTape mutated during replay!")
        res = led.finalize(self.all_jobs, sim_end_s=self.num_epochs * dt)
        res.hit_events = hit_events
        if self.solver_telemetry is not None:
            res.summary["solver_mode"] = cfg.solver_mode
            res.summary.update(self.solver_telemetry.to_summary_dict())
        else:
            res.summary["solver_mode"] = cfg.solver_mode
        return res


# =====================================================================
# 9. Experiment Suite Builder & Runner (6 Policies + Tracks + Break-Even)
# =====================================================================
def build_policy_configs(
    *, prefix: str = "T1", budget_k: int = 50, xid_severity_mode: str = "uniform_hardware",
    rho_43: float = 1.0, node_correlated_fault: bool = False, checkpoint_interval_s: float = 1800.0,
    restart_delay_s: float = 600.0, load_scale: float = 1.0, warmup_hours: float = 48.0,
    max_hours: float | None = None, drain_mode: str = "graceful", preemption_mode: str = "none",
    include_ablations: bool = True, include_sanity: bool = False,
    surge_windows: tuple[tuple[int, int], ...] = (), seed: int = 20261119,
) -> list[SimConfig]:
    c = dict(xid_severity_mode=xid_severity_mode, rho_43=rho_43, node_correlated_fault=node_correlated_fault,
             checkpoint_interval_s=checkpoint_interval_s, restart_delay_s=restart_delay_s, load_scale=load_scale,
             warmup_hours=warmup_hours, max_hours=max_hours, drain_mode=drain_mode, preemption_mode=preemption_mode, seed=seed)
    cfgs = [
        SimConfig(f"{prefix}_P1_Reactive_FIFO", "Reactive-FIFO", scheduler="fifo", risk_source="none", placement_mode="consolidated", pm_enabled=False, pm_budget_k=0, record_surge_frames=bool(surge_windows), surge_epoch_windows=surge_windows, **c),
        SimConfig(f"{prefix}_P2_Tiresias_Default", "Tiresias-Default", scheduler="tiresias2q", risk_source="none", placement_mode="consolidated", pm_enabled=False, pm_budget_k=0, record_surge_frames=bool(surge_windows), surge_epoch_windows=surge_windows, **c),
        SimConfig(f"{prefix}_P3_Temp_TopK{budget_k}", "Temp Top-K", scheduler="tiresias2q", risk_source="temp", placement_mode="consolidated", pm_enabled=True, pm_budget_k=budget_k, record_surge_frames=bool(surge_windows), surge_epoch_windows=surge_windows, **c),
        SimConfig(f"{prefix}_P4_Risk_Placement_Only", "Risk-Placement Only", scheduler="tiresias2q", risk_source="ml", placement_mode="risk_weighted", pm_enabled=False, pm_budget_k=0, **c),
        SimConfig(f"{prefix}_P5_Joint_Policy_K{budget_k}", "Joint Policy", scheduler="tiresias2q", risk_source="ml", placement_mode="risk_weighted", pm_enabled=True, pm_budget_k=budget_k, record_surge_frames=bool(surge_windows), surge_epoch_windows=surge_windows, **c),
    ]
    if include_ablations:
        cfgs.extend([
            SimConfig(f"{prefix}_A1_ML_Risk_PM_Only_K{budget_k}", "ML Risk PM Only", scheduler="tiresias2q", risk_source="ml", placement_mode="consolidated", pm_enabled=True, pm_budget_k=budget_k, **c),
            SimConfig(f"{prefix}_A2_Joint_NonClairvoyant_K{budget_k}", "Joint (Non-Clairvoyant)", scheduler="tiresias2q", risk_source="ml", placement_mode="risk_weighted", vulnerability_mode="non_clairvoyant", pm_enabled=True, pm_budget_k=budget_k, **c),
        ])
    if include_sanity:
        cfgs.extend([
            SimConfig(f"{prefix}_S0_NoFault_Tiresias", "Sanity NoFault-Tiresias", scheduler="tiresias2q", risk_source="none", placement_mode="consolidated", pm_enabled=False, pm_budget_k=0, faults_enabled=False, **c),
            SimConfig(f"{prefix}_S1_NoFault_RiskPlacement", "Sanity NoFault-RiskPlace", scheduler="tiresias2q", risk_source="ml", placement_mode="risk_weighted", pm_enabled=False, pm_budget_k=0, faults_enabled=False, **c),
        ])
    return cfgs


def add_derived_baseline_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    base_gcols = ["xid_severity_mode", "rho_43", "node_correlated_fault", "checkpoint_interval_s",
                  "restart_delay_s", "load_scale", "faults_enabled"]
    for col in ("avoided_lost_gpu_hours_vs_tiresias", "lost_reduction_pct_vs_tiresias",
                "net_gpu_hours_saved_vs_tiresias", "pm_roi_vs_tiresias"):
        df[col] = np.nan
    for _, sgrp in df.groupby(base_gcols, dropna=False):
        fallback_base = sgrp[(sgrp["policy_name"] == "Tiresias-Default") & (sgrp["preemption_mode"] == "none")]
        for _, grp in sgrp.groupby("preemption_mode", dropna=False):
            base = grp[grp["policy_name"] == "Tiresias-Default"]
            if base.empty:
                base = fallback_base
            if base.empty:
                continue
            blost = float(base.iloc[0]["job_failure_lost_gpu_hours"])
            for idx, row in grp.iterrows():
                av = blost - float(row["job_failure_lost_gpu_hours"])
                mig = float(row["migration_overhead_gpu_hours"])
                opp = float(row["gpu_utilization"]) * float(row["pm_capacity_downtime_gpu_hours"])
                df.at[idx, "avoided_lost_gpu_hours_vs_tiresias"] = av
                df.at[idx, "lost_reduction_pct_vs_tiresias"] = (100.0 * av / blost) if blost > 0 else 0.0
                df.at[idx, "net_gpu_hours_saved_vs_tiresias"] = av - mig
                df.at[idx, "pm_roi_vs_tiresias"] = av / max(mig + opp, 1e-6) if (row["pm_enabled"] or mig > 0) else np.nan
    return df


def run_suite(
    mode: str, risk_tape: Path | None, out_dir: Path, budget_k: int, seed: int, skip_temp: bool,
    omega: float = 0.50, beta_risk: float = 0.50, lambda_pack: float = 1e-3, node_agg: str = "mean",
    only_pcts: tuple[float, ...] | None = None,
) -> None:
    is_single_study = mode in ("param_study", "cutoff_study", "branch_compare", "algo_compare")
    print(f"[Simulator] Loading 3-Tape bundle (prefer_full_scores={is_single_study})...", flush=True)
    t0 = time.perf_counter()
    bundle = SimulatorDataBundle.load_from_disk(
        risk_tape, load_temp=(not skip_temp) and (not is_single_study), prefer_full_scores=is_single_study,
    )
    branch_feeds: dict[str, DenseRiskFeed] = {}
    if mode == "branch_compare":
        fp = bundle.input_paths.get("full_scores") or bundle.input_paths.get("risk_tape")
        if fp is None or not fp.exists():
            raise FileNotFoundError("branch_compare requires integrated_5step_full_scores_5m.parquet.")
        print(f"[Simulator] Loading multi-branch scores (fused_risk, b1_risk, b2_risk) from {fp.name}...", flush=True)
        branch_feeds, _, _, _ = load_multi_branch_dense_feeds(fp, bundle.topology, ("fused_risk", "b1_risk", "b2_risk"))
        if bundle.dense_risk_feed is not None:
            branch_feeds["fused_risk"] = bundle.dense_risk_feed
    print(
        f"[Simulator] Ready in {time.perf_counter()-t0:.1f}s | {bundle.topology.num_gpus} GPUs "
        f"({bundle.topology.num_nodes} nodes) | {bundle.num_epochs:,} epochs | "
        f"{bundle.job_feed.num_base_jobs:,} COMPLETED jobs | {len(bundle.fault_feed.events):,} XIDs | "
        f"Dense={'OK' if bundle.dense_risk_feed else 'NO'} | Temp={'OK' if bundle.temp_risk_feed else 'SKIP'}",
        flush=True,
    )

    surge_info = bundle.fault_feed.top_surge_windows(n_windows=4, window_epochs=72, min_gap_epochs=144, min_epoch=int(48 * 3600 / 300))
    sw = tuple((s, e) for s, e, _ in surge_info)
    configs: list[SimConfig] = []

    if mode == "smoke":
        configs.extend(build_policy_configs(prefix="SMOKE", budget_k=budget_k, warmup_hours=0.0, max_hours=24.0, include_ablations=False, seed=seed))
    if mode in ("main", "all"):
        configs.extend(build_policy_configs(prefix="T1", budget_k=budget_k, include_ablations=True, include_sanity=True, surge_windows=sw, seed=seed))
    if mode in ("tracks", "all"):
        for rho in (0.0, 0.25, 0.5, 1.0):
            sub = build_policy_configs(prefix=f"T2_rho{int(rho*100):03d}", budget_k=budget_k, xid_severity_mode="differentiated_43_31", rho_43=rho, include_ablations=False, seed=seed)
            configs.extend([c for c in sub if c.policy_name != "Reactive-FIFO"])
        sub3 = build_policy_configs(prefix="T3_NodeCorr", budget_k=budget_k, node_correlated_fault=True, include_ablations=False, seed=seed)
        configs.extend([c for c in sub3 if c.policy_name != "Reactive-FIFO"])
    if mode in ("sensitivity", "all"):
        if mode == "sensitivity":
            configs.append(SimConfig("SENS_K000_Tiresias_Default", "Tiresias-Default", scheduler="tiresias2q", risk_source="none", placement_mode="consolidated", pm_enabled=False, pm_budget_k=0, seed=seed))
        for kv in (10, 20, 50, 100):
            if kv == budget_k and mode == "all":
                continue
            for pname, rsrc, pm in (("Temp Top-K", "temp", "consolidated"), ("Joint Policy", "ml", "risk_weighted")):
                configs.append(SimConfig(f"SENS_K{kv:03d}_{pname.replace(' ','_').replace('-','_')}", pname, scheduler="tiresias2q", risk_source=rsrc, placement_mode=pm, pm_enabled=True, pm_budget_k=kv, seed=seed))
        for cm in (5, 15, 30, 60):
            for rho in (0.0, 0.25, 0.5, 1.0):
                for pname, rsrc, pm, pmon, kv, tag in (("Tiresias-Default", "none", "consolidated", False, 0, "Base"), ("Joint Policy", "ml", "risk_weighted", True, budget_k, "Joint")):
                    configs.append(SimConfig(f"BE_ckpt{cm:02d}_rho{int(rho*100):03d}_{tag}", pname, scheduler="tiresias2q", risk_source=rsrc, placement_mode=pm, pm_enabled=pmon, pm_budget_k=kv, xid_severity_mode="differentiated_43_31", rho_43=rho, checkpoint_interval_s=cm * 60.0, seed=seed))
        for rm in (1, 5, 10, 30):
            for ls in (1.0, 1.5, 2.0):
                for pname, rsrc, pm, pmon, kv, tag in (("Tiresias-Default", "none", "consolidated", False, 0, "Base"), ("Joint Policy", "ml", "risk_weighted", True, budget_k, "Joint")):
                    configs.append(SimConfig(f"BE_rec{rm:02d}_load{int(ls*10):02d}_{tag}", pname, scheduler="tiresias2q", risk_source=rsrc, placement_mode=pm, pm_enabled=pmon, pm_budget_k=kv, restart_delay_s=rm * 60.0, load_scale=ls, seed=seed))
        configs.extend([
            SimConfig(f"ABL_Joint_ActiveMigrate_K{budget_k}", "Joint (Active Migrate)", scheduler="tiresias2q", risk_source="ml", placement_mode="risk_weighted", pm_enabled=True, pm_budget_k=budget_k, drain_mode="active_migrate", seed=seed),
            SimConfig("ABL_Tiresias_BloxLAS_Preempt", "Tiresias-Default", scheduler="las", preemption_mode="blox_las", risk_source="none", placement_mode="consolidated", pm_enabled=False, pm_budget_k=0, seed=seed),
            SimConfig(f"ABL_Joint_GuardedPreempt_K{budget_k}", "Joint Policy", scheduler="las", preemption_mode="guarded", risk_source="ml", placement_mode="risk_weighted", pm_enabled=True, pm_budget_k=budget_k, seed=seed),
        ])
    if mode == "param_study":
        ss_base = dict(
            optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted",
            pm_enabled=False, pm_budget_k=0, top_pct=100.0, node_agg=node_agg, seed=seed,
        )
        configs.extend([
            SimConfig("PS_B0_Tiresias_OFF", "Tiresias-Default", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="none", placement_mode="consolidated", top_pct=0.0, pm_enabled=False, pm_budget_k=0, seed=seed),
            SimConfig("PS_B1_Junho_NonPreempt", "Junho-Style (Non-Preempt)", scheduler="tiresias2q", omega_node=0.0, beta_risk=0.0, lambda_pack=0.0, allow_deferral=False, junho_lexicographic=True, **ss_base),
            SimConfig("PS_B2_Junho_Preempt", "Junho-Style (Preempt LAS)", scheduler="las", preemption_mode="guarded", preempt_overhead_s=300.0, omega_node=0.0, beta_risk=0.0, lambda_pack=0.0, allow_deferral=False, junho_lexicographic=True, **ss_base),
            SimConfig("PS_S0_SingleStage_Default", "Single-Stage (Default)", scheduler="tiresias2q", omega_node=omega, beta_risk=beta_risk, lambda_pack=lambda_pack, allow_deferral=True, **ss_base),
            SimConfig("PS_S1_SingleStage_Preempt", "Single-Stage (Preempt LAS)", scheduler="las", preemption_mode="guarded", preempt_overhead_s=300.0, omega_node=omega, beta_risk=beta_risk, lambda_pack=lambda_pack, allow_deferral=True, **ss_base),
        ])
        for wv in (0.0, 0.30, 0.80, 1.0):
            if abs(wv - omega) < 1e-9:
                continue
            configs.append(SimConfig(f"PS_W{int(round(wv*100)):03d}", f"Single-Stage (w={wv:g})", scheduler="tiresias2q", omega_node=wv, beta_risk=beta_risk, lambda_pack=lambda_pack, allow_deferral=True, **ss_base))
        configs.append(SimConfig("PS_W050_MaxAgg", "Single-Stage (max-agg)", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", pm_enabled=False, pm_budget_k=0, top_pct=100.0, omega_node=omega, beta_risk=beta_risk, lambda_pack=lambda_pack, node_agg="max", allow_deferral=True, seed=seed))
        for lp, tag in ((0.0, "0"), (1e-4, "1e4"), (1e-2, "1e2")):
            if abs(lp - lambda_pack) < 1e-12:
                continue
            configs.append(SimConfig(f"PS_LP_{tag}", f"Single-Stage (lp={lp:g})", scheduler="tiresias2q", omega_node=omega, beta_risk=beta_risk, lambda_pack=lp, allow_deferral=True, **ss_base))
        for bv, tag in ((0.0, "000_NoDefer"), (0.10, "010"), (2.0, "200")):
            if abs(bv - beta_risk) < 1e-9:
                continue
            configs.append(SimConfig(f"PS_B{tag}", f"Single-Stage (beta={bv:g})", scheduler="tiresias2q", omega_node=omega, beta_risk=bv, lambda_pack=lambda_pack, allow_deferral=(bv > 0.0), **ss_base))
    if mode == "cutoff_study":
        if bundle.dense_risk_feed is None:
            print("[Warn] Full 1,992-GPU parquet not detected; cutoff_study above 5% requires integrated_5step_full_scores_5m.parquet.", flush=True)
        main_pcts = only_pcts if only_pcts else (0.0, 2.5, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0)
        for pct in main_pcts:
            ptag = f"p{int(round(pct * 10)):04d}"
            if pct <= 0.0:
                configs.append(SimConfig(f"CS_MAIN_{ptag}", "Tiresias-Default", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="none", placement_mode="consolidated", top_pct=0.0, omega_node=omega, beta_risk=beta_risk, lambda_pack=lambda_pack, node_agg=node_agg, pm_enabled=False, pm_budget_k=0, seed=seed))
            else:
                configs.append(SimConfig(f"CS_MAIN_{ptag}", f"Single-Stage Top-{pct:g}%", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=pct, omega_node=omega, beta_risk=beta_risk, lambda_pack=lambda_pack, node_agg=node_agg, allow_deferral=(beta_risk > 0.0), pm_enabled=False, pm_budget_k=0, seed=seed))
        if not only_pcts:
            # Junho-style comparator at Top-5% & Full 100%
            for pct in (5.0, 100.0):
                ptag = f"p{int(round(pct * 10)):04d}"
                configs.append(SimConfig(f"CS_JUNHO_{ptag}", f"Junho-Style Top-{pct:g}%", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=pct, omega_node=0.0, beta_risk=0.0, lambda_pack=0.0, allow_deferral=False, junho_lexicographic=True, pm_enabled=False, pm_budget_k=0, seed=seed))
            # 2D Interaction Cross-Check Grid: p% x (lambda_pack, omega)
            for pct in (5.0, 10.0, 20.0, 100.0):
                ptag = f"p{int(round(pct * 10)):04d}"
                configs.extend([
                    SimConfig(f"CS_IX_lp0_{ptag}", f"IX lp=0 Top-{pct:g}%", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=pct, omega_node=omega, beta_risk=beta_risk, lambda_pack=0.0, node_agg=node_agg, allow_deferral=(beta_risk > 0.0), pm_enabled=False, pm_budget_k=0, seed=seed),
                    SimConfig(f"CS_IX_lp1e2_{ptag}", f"IX lp=1e-2 Top-{pct:g}%", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=pct, omega_node=omega, beta_risk=beta_risk, lambda_pack=1e-2, node_agg=node_agg, allow_deferral=(beta_risk > 0.0), pm_enabled=False, pm_budget_k=0, seed=seed),
                    SimConfig(f"CS_IX_w0_{ptag}", f"IX w=0 Top-{pct:g}%", scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=pct, omega_node=0.0, beta_risk=beta_risk, lambda_pack=lambda_pack, node_agg=node_agg, allow_deferral=(beta_risk > 0.0), pm_enabled=False, pm_budget_k=0, seed=seed),
                ])
    if mode == "branch_compare":
        # Locked representative config: Single-Stage, Top-50% (+ 100% control), omega=0.5 max-agg, beta=0, lp=0.001
        bc_kw = dict(
            scheduler="tiresias2q", optimization_stage="single_stage", placement_mode="risk_weighted",
            omega_node=omega, node_agg=node_agg, beta_risk=beta_risk, lambda_pack=lambda_pack,
            allow_deferral=(beta_risk > 0.0), pm_enabled=False, pm_budget_k=0, seed=seed,
        )
        configs.append(SimConfig(
            "BC_OFF", "Tiresias-Default", scheduler="tiresias2q", optimization_stage="single_stage",
            risk_source="none", placement_mode="consolidated", top_pct=0.0, omega_node=omega, node_agg=node_agg,
            beta_risk=beta_risk, lambda_pack=lambda_pack, allow_deferral=False, pm_enabled=False, pm_budget_k=0, seed=seed,
        ))
        for col, tag, label in (("b1_risk", "B1", "Branch 1"), ("b2_risk", "B2", "Branch 2"), ("fused_risk", "FUSION", "Fusion")):
            if col in branch_feeds:
                configs.append(SimConfig(f"BC_{tag}_p50", f"{label} Top-50%", risk_source=f"branch:{col}", top_pct=50.0, **bc_kw))
        for col, tag, label in (("b1_risk", "B1", "Branch 1"), ("fused_risk", "FUSION", "Fusion")):
            if col in branch_feeds:
                configs.append(SimConfig(f"BC_{tag}_p100", f"{label} Top-100%", risk_source=f"branch:{col}", top_pct=100.0, **bc_kw))
    if mode == "algo_compare":
        # Track B: 4 Algorithms (Greedy / SA / Tabu / MILP, NO 2-Opt) x 3 Scenarios (+ 2 OFF baselines)
        ac_base = dict(
            scheduler="tiresias2q", optimization_stage="single_stage", risk_source="ml",
            placement_mode="risk_weighted", use_2opt_refine=False, omega_node=omega, node_agg=node_agg,
            beta_risk=beta_risk, lambda_pack=lambda_pack, allow_deferral=False, pm_enabled=False, pm_budget_k=0, seed=seed,
        )
        for s_tag, l_scale in (("S1_1x", 1.0), ("S2_25x", 2.5)):
            configs.append(SimConfig(
                f"AC_{s_tag}_OFF", "Tiresias-Default", scheduler="tiresias2q", optimization_stage="single_stage",
                risk_source="none", placement_mode="consolidated", use_2opt_refine=False, top_pct=0.0,
                load_scale=l_scale, omega_node=omega, node_agg=node_agg, beta_risk=0.0, lambda_pack=lambda_pack,
                allow_deferral=False, pm_enabled=False, pm_budget_k=0, seed=seed,
            ))
        scenarios = (
            ("S1_p50_1x", 50.0, 1.0, "Top-50% 1.0x"),
            ("S2_p50_25x", 50.0, 2.5, "Top-50% 2.5x"),
            ("S3_p100_1x", 100.0, 1.0, "Top-100% 1.0x"),
        )
        algos = (
            ("greedy", "Greedy"),
            ("sa", "SA"),
            ("tabu", "Tabu"),
            ("milp", "MILP"),
        )
        for s_tag, pct, l_scale, s_lbl in scenarios:
            for sm, a_lbl in algos:
                configs.append(SimConfig(
                    f"AC_{s_tag}_{sm}", f"{a_lbl} ({s_lbl})",
                    top_pct=pct, load_scale=l_scale, solver_mode=sm, **ac_base,
                ))

    if bundle.temp_risk_feed is None:
        configs = [c for c in configs if c.risk_source != "temp"]
        if not is_single_study:
            print("[Warn] TempRiskFeed unavailable; skipping Temp Top-K.", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    oracle_cache: dict[tuple[str, float, int], CSRRiskFeed] = {}
    rows, replay_runs = [], {}

    print(f"\n[Simulator] Running {len(configs)} configs (mode={mode})...", flush=True)
    for cfg in configs:
        ts = time.perf_counter()
        jobs = bundle.job_feed.make_jobs(cfg.checkpoint_interval_s, cfg.warmup_hours * 3600.0, cfg.load_scale, cfg.seed,
                                         cfg.max_hours * 3600.0 if cfg.max_hours is not None else None)
        if cfg.risk_source == "none":
            rfeed: CSRRiskFeed | DenseRiskFeed = CSRRiskFeed.empty(bundle.num_epochs)
        elif cfg.risk_source == "ml":
            if cfg.optimization_stage == "single_stage" and bundle.dense_risk_feed is not None:
                rfeed = bundle.dense_risk_feed.with_top_pct(cfg.top_pct)
            else:
                rfeed = bundle.ml_risk_feed
        elif cfg.risk_source.startswith("branch:"):
            bcol = cfg.risk_source.split(":", 1)[1]
            rfeed = branch_feeds[bcol].with_top_pct(cfg.top_pct)
        elif cfg.risk_source == "temp":
            assert bundle.temp_risk_feed is not None
            rfeed = bundle.temp_risk_feed
        elif cfg.risk_source == "oracle":
            key = (cfg.xid_severity_mode, float(cfg.rho_43), int(cfg.seed))
            if key not in oracle_cache:
                oracle_cache[key] = build_oracle_risk_feed(bundle.fault_feed, bundle.num_epochs, xid_severity_mode=cfg.xid_severity_mode, rho_43=cfg.rho_43, seed=cfg.seed)
            rfeed = oracle_cache[key]
        else:
            raise ValueError(cfg.risk_source)

        res = RiskLabBloxEngine(bundle.topology, jobs, bundle.fault_feed, rfeed, cfg, bundle.num_epochs).run()
        res.summary["wall_time_s"] = round(time.perf_counter() - ts, 2)
        rdir = out_dir / "runs" / cfg.run_id
        rdir.mkdir(parents=True, exist_ok=True)
        save_run_manifest(rdir / "manifest.json", cfg, bundle.input_paths, res.summary)
        pd.DataFrame(res.daily_timeline).to_csv(rdir / "daily_timeline.csv", index=False)
        np.savez_compressed(rdir / "jcts.npz", all_jcts=res.job_jcts_all, ge8_jcts=res.job_jcts_ge8)
        if mode == "branch_compare":
            pd.DataFrame(res.hit_events).to_csv(rdir / "hit_events.csv", index=False)
            gpn = bundle.topology.gpus_per_node
            ss_jobs = [j for j in jobs if not j.in_warmup]
            pd.DataFrame({
                "job_id": [j.job_id for j in ss_jobs],
                "gpu_demand": np.array([j.gpu_demand for j in ss_jobs], dtype=np.int32),
                "duration_s": np.array([j.duration_s for j in ss_jobs], dtype=np.float32),
                "first_launch_epoch": np.array([j.first_launch_epoch for j in ss_jobs], dtype=np.int32),
                "first_launch_nodes": [",".join(str(n) for n in sorted({g // gpn for g in j.first_launch_gpus})) for j in ss_jobs],
                "first_launch_gpus": [",".join(str(g) for g in j.first_launch_gpus) for j in ss_jobs],
                "restart_count": np.array([j.restart_count for j in ss_jobs], dtype=np.int16),
                "rollback_gpu_s": np.array([j.checkpoint_rollback_gpu_s for j in ss_jobs], dtype=np.float64),
                "total_lost_gpu_s": np.array([j.failure_lost_gpu_s for j in ss_jobs], dtype=np.float64),
                "jct_s": np.array([(j.completion_s - j.submit_time_s) if j.completion_s >= 0 else np.nan for j in ss_jobs], dtype=np.float64),
            }).to_parquet(rdir / "job_outcomes.parquet", index=False)
        rows.append(res.summary)
        if cfg.record_surge_frames and res.surge_frames:
            replay_runs[cfg.run_id] = {"policy_name": cfg.policy_name, "summary": res.summary, "frames": res.surge_frames}
        s = res.summary
        extra_s = ""
        if "solver_contention_epochs" in s and s["solver_mode"] != "legacy_2opt":
            extra_s = f" | Cont={int(s['solver_contention_epochs']):5d} Imp={int(s['solver_improved_over_greedy']):4d} Avg={s['solver_ms_mean']:.2f}ms P95={s['solver_ms_p95']:.2f}ms"
        print(f"  [{cfg.run_id}] {s['wall_time_s']:5.1f}s | Rollback={int(round(s['checkpoint_rollback_gpu_s'])):9,d} GPU-s "
              f"(TotalLost={int(round(s['job_failure_lost_gpu_s'])):9,d}) | "
              f"Hits={s['active_xid_job_interruptions']:4d}(ge8:{s['large_job_interruptions_ge8']:3d}) | "
              f"MeanJCT={s['mean_jct_s']:8.3f}s{extra_s}", flush=True)

    sum_path = out_dir / ("summary_smoke.csv" if mode == "smoke" else "summary_all_runs.csv")
    new_df = pd.DataFrame(rows)
    if mode in ("param_study", "cutoff_study", "branch_compare", "algo_compare"):
        study_csv = out_dir / f"summary_{mode}.csv"
        if only_pcts and study_csv.exists():
            prev_s = pd.read_csv(study_csv)
            merged_s = pd.concat([prev_s[~prev_s["run_id"].isin(new_df["run_id"])], new_df], ignore_index=True)
            study_df = add_derived_baseline_metrics(merged_s)
        else:
            study_df = add_derived_baseline_metrics(new_df)
        study_df.to_csv(study_csv, index=False)
        print(f"\n[Done] Study summary ({len(study_df)} runs) -> {study_csv}", flush=True)
    if sum_path.exists() and mode != "smoke":
        old_df = pd.read_csv(sum_path)
        old_df = old_df[~old_df["run_id"].str.contains("Oracle", na=False)]
        comb = pd.concat([old_df[~old_df["run_id"].isin(new_df["run_id"])], new_df], ignore_index=True)
    else:
        comb = new_df
    comb = add_derived_baseline_metrics(comb)
    comb.to_csv(sum_path, index=False)
    print(f"\n[Done] Summary ({len(comb)} runs) -> {sum_path}", flush=True)

    if replay_runs:
        bpath = out_dir / "replay_bundle.json"
        bpath.write_text(json.dumps({
            "t0_iso": pd.to_datetime(bundle.t0_ns, unit="ns", utc=True).isoformat(),
            "num_gpus": bundle.topology.num_gpus, "num_nodes": bundle.topology.num_nodes,
            "surge_windows": [{"wave_id": i + 1, "start_ep": s, "end_ep": e, "xid_count": c} for i, (s, e, c) in enumerate(surge_info)],
            "runs": replay_runs,
        }, separators=(",", ":")), encoding="utf-8")
        # Build standalone HTML player via companion build_replay_player.py if present
        player_mod = THIS_DIR / "build_replay_player.py"
        if player_mod.exists():
            if str(THIS_DIR) not in sys.path:
                sys.path.insert(0, str(THIS_DIR))
            import build_replay_player
            build_replay_player.build_html_player(bpath, out_dir / "blox_replay_player.html")

    if mode in ("main", "all"):
        generate_all_reports(out_dir)


# =====================================================================
# 10. Automated IISE Report & 6 Publication Charts Generator
# =====================================================================
def generate_all_reports(out_dir: Path) -> None:
    csv_path = out_dir / "summary_all_runs.csv"
    if not csv_path.exists():
        csv_path = out_dir / "summary_smoke.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    main_df = df[df["run_id"].str.startswith(("T1_P", "T1_A", "SMOKE_P"), na=False)].copy()
    sanity_df = df[df["run_id"].str.startswith("T1_S", na=False)].copy()

    # Fig 1: 6+ Policy Comparison
    if not main_df.empty:
        m = main_df.assign(_o=main_df["policy_name"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)).sort_values("_o")
        names, cols, x = m["policy_name"].tolist(), [POLICY_COLORS.get(n, "#2563eb") for n in m["policy_name"]], np.arange(len(m))
        fig, ax = plt.subplots(2, 2, figsize=(15, 9.5))
        ax[0, 0].bar(x, m["checkpoint_rollback_gpu_hours"], color=cols, alpha=0.9, label="Rollback")
        ax[0, 0].bar(x, m["restart_overhead_gpu_hours"], bottom=m["checkpoint_rollback_gpu_hours"], color=cols, alpha=0.45, hatch="//", edgecolor="#0f172a", label="Restart")
        ax[0, 0].set_title("Job Failure Lost GPU-Hours (Lower is Better)"); ax[0, 0].set_ylabel("GPU-Hours"); ax[0, 0].set_xticks(x, names, rotation=22, ha="right"); ax[0, 0].legend(fontsize=8)
        ax[0, 1].bar(x - 0.18, m["active_xid_job_interruptions"], 0.36, color=cols, label="All Jobs")
        ax[0, 1].bar(x + 0.18, m["large_job_interruptions_ge8"], 0.36, color="#0f172a", alpha=0.8, label="Gang >=8 GPUs")
        ax[0, 1].set_title("Active XID Job Interruptions"); ax[0, 1].set_xticks(x, names, rotation=22, ha="right"); ax[0, 1].legend(fontsize=8)
        ax[1, 0].bar(x, m["avoided_xid_by_pm"], color="#10b981", label="PM/Cordon")
        ax[1, 0].bar(x, m["avoided_xid_by_placement_idle"], bottom=m["avoided_xid_by_pm"], color="#38bdf8", label="Placement/Idle")
        ax[1, 0].set_title("Passive Idle Avoidance (Higher is Better)"); ax[1, 0].set_xticks(x, names, rotation=22, ha="right"); ax[1, 0].legend(fontsize=8)
        ax[1, 1].bar(x - 0.18, m["mean_jct_s"] / 60.0, 0.36, color=cols, label="Mean JCT (m)")
        ax[1, 1].bar(x + 0.18, m["p95_jct_s"] / 60.0, 0.36, color="#475569", alpha=0.65, label="P95 JCT (m)")
        ax[1, 1].set_title("JCT Mean & P95 (min)"); ax[1, 1].set_xticks(x, names, rotation=22, ha="right"); ax[1, 1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fig_dir / "fig1_policy_comparison.png", dpi=180); plt.close(fig)

        # Fig 2: JCT CDF & Fig 6: 63-day Timeline
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
        ok = False
        for pol in ("Reactive-FIFO", "Tiresias-Default", "Temp Top-K", "Risk-Placement Only", "Joint Policy"):
            sub = main_df[main_df["policy_name"] == pol]
            if sub.empty:
                continue
            jp = out_dir / "runs" / str(sub.iloc[0]["run_id"]) / "jcts.npz"
            if jp.exists():
                d = np.load(jp)
                aj, g8 = np.sort(d["all_jcts"]) / 60.0, np.sort(d["ge8_jcts"]) / 60.0
                c = POLICY_COLORS.get(pol, "#2563eb")
                if len(aj): ax[0].plot(aj, np.linspace(0, 1, len(aj)), label=pol, color=c, lw=1.8); ok = True
                if len(g8): ax[1].plot(g8, np.linspace(0, 1, len(g8)), label=pol, color=c, lw=1.8)
        if ok:
            for a, t in ((ax[0], "All Jobs JCT CDF"), (ax[1], "Large Gang (>=8 GPUs) JCT CDF")):
                a.set_xscale("log"); a.set_xlabel("JCT (min, log)"); a.set_ylabel("CDF"); a.set_title(t); a.grid(True, alpha=0.3); a.legend(fontsize=8.5)
            fig.tight_layout(); fig.savefig(fig_dir / "fig2_jct_cdf_and_large_jobs.png", dpi=180)
        plt.close(fig)

        fig, a1 = plt.subplots(figsize=(13.5, 5.2))
        a2, drawn = a1.twinx(), False
        for pol in ("Reactive-FIFO", "Tiresias-Default", "Temp Top-K", "Risk-Placement Only", "Joint Policy"):
            sub = main_df[main_df["policy_name"] == pol]
            if sub.empty: continue
            tp = out_dir / "runs" / str(sub.iloc[0]["run_id"]) / "daily_timeline.csv"
            if tp.exists():
                tl = pd.read_csv(tp)
                if not drawn: a2.bar(tl["day_idx"], tl["xid_events"], alpha=0.18, color="#ef4444", label="Daily XIDs"); drawn = True
                a1.plot(tl["day_idx"], tl["cum_lost_gpu_hours"], lw=2.0, color=POLICY_COLORS.get(pol, "#2563eb"), label=pol)
        if drawn:
            a1.set_xlabel("Day"); a1.set_ylabel("Cumulative Lost GPU-Hours"); a2.set_ylabel("Daily XIDs", color="#dc2626")
            h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
            a1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5); a1.grid(True, alpha=0.3)
            fig.tight_layout(); fig.savefig(fig_dir / "fig6_temporal_63d_timeline.png", dpi=180)
        plt.close(fig)

    # Fig 3: Pareto K
    sk = df[(df["xid_severity_mode"] == "uniform_hardware") & (~df["node_correlated_fault"]) & (df["load_scale"] == 1.0)
            & (df["checkpoint_interval_s"] == 1800.0) & (df["restart_delay_s"] == 600.0) & (df["preemption_mode"] == "none") & (df["faults_enabled"])]
    if len(sk.loc[sk["pm_enabled"], "pm_budget_k"].unique()) >= 2:
        fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2))
        for pol in ("Temp Top-K", "Joint Policy"):
            p = sk[sk["policy_name"] == pol].sort_values("pm_budget_k")
            if not p.empty:
                c = POLICY_COLORS.get(pol, "#2563eb")
                ax[0].plot(p["pm_budget_k"], p["job_failure_lost_gpu_hours"], marker="o", lw=2, color=c, label=pol)
                ax[1].plot(p["pm_capacity_downtime_gpu_hours"], p["job_failure_lost_gpu_hours"], marker="s", lw=2, color=c, label=pol)
        ax[0].set_title("Lost GPU-Hours vs Budget K"); ax[0].set_xlabel("K"); ax[0].set_ylabel("Lost GPU-Hours"); ax[0].grid(True, alpha=0.3); ax[0].legend()
        ax[1].set_title("Pareto: Failure Loss vs PM Capacity"); ax[1].set_xlabel("PM Downtime (GPU-h)"); ax[1].set_ylabel("Lost GPU-Hours"); ax[1].grid(True, alpha=0.3); ax[1].legend()
        fig.tight_layout(); fig.savefig(fig_dir / "fig3_pareto_budget_K.png", dpi=180); plt.close(fig)

    # Fig 4: Track 2 & Track 3
    t2 = df[(df["xid_severity_mode"] == "differentiated_43_31") & (df["checkpoint_interval_s"] == 1800.0) & (df["restart_delay_s"] == 600.0) & (df["load_scale"] == 1.0) & (df["preemption_mode"] == "none") & (df["faults_enabled"])]
    t3 = df[df["node_correlated_fault"] & df["faults_enabled"]]
    if not t2.empty or not t3.empty:
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
        for pol in ("Tiresias-Default", "Temp Top-K", "Risk-Placement Only", "Joint Policy"):
            p = t2[t2["policy_name"] == pol].drop_duplicates("rho_43").sort_values("rho_43")
            if not p.empty:
                ax[0].plot(p["rho_43"], p["job_failure_lost_gpu_hours"], marker="o", lw=2, color=POLICY_COLORS.get(pol, "#2563eb"), label=pol)
        ax[0].set_title("Track 2: XID 43 Interruption Prob (rho_43)"); ax[0].set_xlabel("rho_43"); ax[0].set_ylabel("Lost GPU-Hours"); ax[0].grid(True, alpha=0.3); ax[0].legend(fontsize=8)
        if not t3.empty:
            t3o = t3.assign(_o=t3["policy_name"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)).sort_values("_o")
            ax[1].bar(np.arange(len(t3o)), t3o["job_failure_lost_gpu_hours"], color=[POLICY_COLORS.get(n, "#2563eb") for n in t3o["policy_name"]])
            ax[1].set_xticks(np.arange(len(t3o)), t3o["policy_name"], rotation=20, ha="right"); ax[1].set_title("Track 3: Node-Correlated Faults"); ax[1].set_ylabel("Lost GPU-Hours")
        fig.tight_layout(); fig.savefig(fig_dir / "fig4_xid_domain_tracks.png", dpi=180); plt.close(fig)

    # Fig 5: Break-Even Heatmaps
    ba = df[df["run_id"].str.startswith("BE_ckpt", na=False) & (df["policy_name"] == "Joint Policy")]
    bb = df[df["run_id"].str.startswith("BE_rec", na=False) & (df["policy_name"] == "Joint Policy")]
    if not ba.empty or not bb.empty:
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
        for a, sub, idx_c, col_c, title, yl, xl in (
            (ax[0], ba, "checkpoint_interval_s", "rho_43", "Break-Even A: Net Saved (Joint vs Tiresias)", "Checkpoint", "rho_43"),
            (ax[1], bb, "restart_delay_s", "load_scale", "Break-Even B: Net Saved (Joint vs Tiresias)", "Restart Delay", "Load Scale"),
        ):
            if sub.empty: continue
            piv = sub.pivot_table(index=idx_c, columns=col_c, values="net_gpu_hours_saved_vs_tiresias", aggfunc="mean")
            im = a.imshow(piv.to_numpy(), cmap="RdYlGn", aspect="auto")
            a.set_xticks(np.arange(len(piv.columns)), [str(c) for c in piv.columns])
            a.set_yticks(np.arange(len(piv.index)), [f"{int(r//60)}m" for r in piv.index])
            a.set_xlabel(xl); a.set_ylabel(yl); a.set_title(title)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    v = piv.iloc[i, j]
                    if np.isfinite(v): a.text(j, i, f"{v:+.1f}h", ha="center", va="center", fontsize=8.5, fontweight="bold")
            fig.colorbar(im, ax=a, label="Net GPU-h Saved")
        fig.tight_layout(); fig.savefig(fig_dir / "fig5_breakeven_heatmap.png", dpi=180); plt.close(fig)

    # Markdown Report
    lines = [
        "# Full-Scale Blox + RiskLab Counterfactual Simulation Report", "",
        "| Policy | Lost GPU-h | Lost Δ vs Tiresias | Active Hits (ge8) | Avoid PM | Avoid Idle | PM Cost (GPU-h) | Mean JCT (m) | P95 Wait (m) | Util |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if not main_df.empty:
        m = main_df.assign(_o=main_df["policy_name"].map({p: i for i, p in enumerate(POLICY_ORDER)}).fillna(99)).sort_values("_o")
        for r in m.itertuples():
            red = getattr(r, "lost_reduction_pct_vs_tiresias", np.nan)
            lines.append(
                f"| **{r.policy_name}** | {r.job_failure_lost_gpu_hours:.2f} | "
                f"{(f'{-red:+.1f}%' if np.isfinite(red) else '-')} | "
                f"{int(r.active_xid_job_interruptions)} ({int(r.large_job_interruptions_ge8)}) | "
                f"{int(r.avoided_xid_by_pm)} | {int(r.avoided_xid_by_placement_idle)} | "
                f"{r.pm_capacity_downtime_gpu_hours:.1f} | {r.mean_jct_s/60:.1f} | "
                f"{r.p95_queue_wait_s/60:.1f} | {r.gpu_utilization:.3f} |"
            )
    if not sanity_df.empty:
        lines.extend(["", "## No-Fault Sanity Check", "", "| Run | Completed | Mean JCT (m) | Util |", "| :--- | ---: | ---: | ---: |"])
        for r in sanity_df.itertuples():
            lines.append(f"| {r.policy_name} | {int(r.completed_jobs):,} | {r.mean_jct_s/60:.2f} | {r.gpu_utilization:.4f} |")
    (out_dir / "SIMULATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Report] Wrote SIMULATION_REPORT.md & charts -> {out_dir}", flush=True)


# =====================================================================
# 11. Built-In 7-Invariant Self-Check (--self-check)
# =====================================================================
def _make_csr(num_epochs: int, per_ep: dict[int, list[tuple[int, float, int]]]) -> CSRRiskFeed:
    offsets = np.zeros(num_epochs + 1, dtype=np.int32)
    gl, rl, rkl, cur = [], [], [], 0
    for ep in range(num_epochs):
        for g, s, rk in sorted(per_ep.get(ep, []), key=lambda x: (x[2], x[0])):
            gl.append(g); rl.append(s); rkl.append(rk)
        cur += len(per_ep.get(ep, []))
        offsets[ep + 1] = cur
    return CSRRiskFeed(num_epochs, "ml", offsets, np.array(gl, np.int32), np.array(rl, np.float32), np.array(rl, np.float32), np.array(rkl, np.uint16))


def run_self_check() -> None:
    print("[Self-Check] Running 7 core simulator invariant checks...", flush=True)

    # 1. Blox Consolidated Parity
    cl = FastClusterState(128, 8)
    for g, st, jid in ((0, GPUState.RUNNING, "b0"), (1, GPUState.RUNNING, "b0"), (2, GPUState.MAINTENANCE, None),
                       (8, GPUState.RUNNING, "b1"), (9, GPUState.RUNNING, "b1"), (10, GPUState.RUNNING, "b1"), (11, GPUState.RUNNING, "b1"),
                       (16, GPUState.FAILED_HARD, None), (24, GPUState.DRAINING, "b2"), (25, GPUState.DRAINING, "b2")):
        cl.set_gpu_state(g, st, jid)
    bdf = cl.to_blox_dataframe()
    jf = [Job(f"j{i}", i * 10.0, 1000.0, d) for i, d in enumerate((4, 2, 8, 12, 1, 16))]
    jr = [Job(j.job_id, j.submit_time_s, j.duration_s, j.gpu_demand) for j in jf]
    assert {j.job_id: g for j, g in place_consolidated_batch(cl, jf)} == blox_reference_consolidated_place(bdf, jr)
    print("  [PASS] 1. Blox Consolidated 100% GPU-ID Parity", flush=True)

    # 2. 10-Min Leakage Buffer on TempRiskFeed
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        t0 = 1_700_000_000_000_000_000
        bns = t0 + np.arange(20, dtype=np.int64) * STEP_NS
        np.savez_compressed(td / "grid_meta.npz", gpu_ids=np.array([f"n{i//8}-{i%8}" for i in range(16)]), bin_start_ns=bns)
        tm = np.full((20, 16), 50.0, dtype=np.float32)
        tm[7, 3], tm[8, 5], tm[9, 6], tm[10, 7] = 88.0, 95.0, 96.0, 99.0
        np.save(td / "temp.npy", tm)
        tf = build_temp_risk_feed(td / "temp.npy", None, TopologyFeed.from_grid_meta(td / "grid_meta.npz"), int(bns[10]), 5, top_k=5, leakage_buffer_bins=3)
        assert int(tf.snapshot(0).top_gpu_idx[0]) == 3
    print("  [PASS] 2. Causal TempRiskFeed 10-Min Buffer (No Leakage)", flush=True)

    # 3. Gang-Job Rollback & Conservation
    topo2 = TopologyFeed.synthetic(2, 8)
    jg = Job("gang8", 0.0, 1000.0, 8, checkpoint_interval_s=300.0)
    ff = FaultTapeFeed((FaultEvent(0, 0, 400.0, 2, 0, 0, 31, True, False),), 0, 20)
    res_g = RiskLabBloxEngine(topo2, [jg], ff, None, SimConfig("g", "Tiresias-Default", risk_source="none", checkpoint_interval_s=300.0, restart_delay_s=600.0, hard_xid_repair_s=900.0, warmup_hours=0.0), 20).run()
    assert jg.state == JobState.COMPLETED and jg.restart_count == 1 and abs(res_g.summary["job_failure_lost_gpu_hours"] - 5600.0 / 3600.0) < 1e-6
    print("  [PASS] 3. Gang-Job Checkpoint Rollback & Work Conservation", flush=True)

    # 4. Passive Avoidance Immutability + 3-Zone Risk Ranking + 2-Opt Swap
    topo4 = TopologyFeed.synthetic(4, 8)
    ml4 = _make_csr(15, {ep: [(g, 0.9 - 0.03 * g, g + 1) for g in range(8)] + [(8 + k, 0.4 - 0.02 * k, 9 + k) for k in range(4)] for ep in range(15)})
    ff4 = FaultTapeFeed((FaultEvent(0, 0, 450.0, 2, 0, 0, 31, True, False),), 0, 15)
    d_pre = ff4.compute_digest()
    rb = RiskLabBloxEngine(topo4, [Job("b8", 0.0, 1200.0, 8, checkpoint_interval_s=300.0)], ff4, None, SimConfig("b", "Tiresias-Default", risk_source="none", warmup_hours=0.0), 15).run()
    rj = RiskLabBloxEngine(topo4, [Job("b8", 0.0, 1200.0, 8, checkpoint_interval_s=300.0)], ff4, ml4, SimConfig("j", "Joint Policy", risk_source="ml", placement_mode="risk_weighted", pm_enabled=True, pm_budget_k=4, warmup_hours=0.0), 15).run()
    assert ff4.compute_digest() == d_pre and rb.summary["active_xid_job_interruptions"] == 1 and rj.summary["active_xid_job_interruptions"] == 0 and rj.summary["avoided_xid_by_pm"] == 1
    cl16, rbuf = FastClusterState(16, 8), RiskFieldBuffers(16, 8)
    rbuf.update(_make_csr(1, {0: [(g, 0.8, g + 1) for g in range(8)] + [(8 + g, 0.2, 9 + g) for g in range(8)]}).snapshot(0))
    lmap = {j.job_id: g for j, g in place_risk_weighted_batch(cl16, [Job("s", 0, 300, 8), Job("l", 0, 7200, 8)], rbuf, SimConfig("j", "Joint", placement_mode="risk_weighted"))}
    assert min(lmap["l"]) >= 8 and max(lmap["s"]) < 8
    print("  [PASS] 4. Passive Avoidance Immutability, 3-Zone & 2-Opt Swap", flush=True)

    # 5. Slack-Aware PM Zero Starvation
    ml_sat = _make_csr(25, {ep: [(g, 0.9 - 0.01 * g, g + 1) for g in range(16)] for ep in range(25)})
    res_s = RiskLabBloxEngine(topo2, [Job(f"s{i}", 0.0, 600.0, 8) for i in range(4)], FaultTapeFeed((), 0, 25), ml_sat,
                              SimConfig("sat", "Joint", risk_source="ml", placement_mode="risk_weighted", pm_enabled=True, pm_budget_k=16, pm_budget_mode="slack_aware", warmup_hours=0.0), 25).run()
    assert res_s.summary["completed_jobs"] == 4 and res_s.summary["effective_k_min"] == 0
    print("  [PASS] 5. Slack-Aware PM Zero Starvation Under 200% Saturation", flush=True)

    # 6. Determinism & Track 2 XID 43 Differentiation (rho_43=0.0)
    ff_t2 = FaultTapeFeed((FaultEvent(0, 10, 350.0, 2, 0, 0, 43, False, True), FaultEvent(1, 11, 700.0, 3, 8, 1, 31, True, False)), 0, 15)
    run_t2 = lambda rho: RiskLabBloxEngine(topo2, [Job("j0", 0, 1500, 8), Job("j1", 0, 1500, 8)], ff_t2, None,
                                           SimConfig("d", "Tiresias-Default", risk_source="none", xid_severity_mode="differentiated_43_31", rho_43=rho, warmup_hours=0.0, seed=42), 15).run().summary
    assert run_t2(0.5) == run_t2(0.5) and run_t2(0.0)["active_xid_job_interruptions"] == 1 and run_t2(0.0)["xid_soft43_no_interrupt"] == 1
    print("  [PASS] 6. Bit-Exact Determinism & Track 2 XID 43 Semantics", flush=True)

    # 7. Oracle 24h Lookahead Alignment
    ff_o = FaultTapeFeed((FaultEvent(0, 0, 1800.0, 6, 5, 0, 31, True, False), FaultEvent(1, 1, 600.0, 2, 12, 1, 43, False, True)), 0, 10)
    of = build_oracle_risk_feed(ff_o, 10)
    assert list(of.snapshot(0).top_gpu_idx) == [12, 5] and list(of.snapshot(2).top_gpu_idx) == [5]
    print("  [PASS] 7. Oracle 24h Lookahead Exact Ordering", flush=True)

    # 8. DenseRiskFeed Top-p% Slicing & Vectorized Single-Stage RiskFieldBuffers
    fmat = np.tile(np.linspace(1.0, 0.01, 16, dtype=np.float32), (10, 1))
    rmat = np.tile(np.arange(1, 17, dtype=np.uint16), (10, 1))
    dfeed = DenseRiskFeed(fmat, rmat, top_pct=100.0)
    assert int((dfeed.with_top_pct(0.0).dense_epoch(0) > 0).sum()) == 0
    assert int((dfeed.with_top_pct(25.0).dense_epoch(0) > 0).sum()) == 4
    assert int((dfeed.with_top_pct(100.0).dense_epoch(0) > 0).sum()) == 16
    rb_s = RiskFieldBuffers(16, 8)
    rb_s.update_single_stage(dfeed.dense_epoch(0), omega_node=0.5, node_agg="mean")
    expected_n0 = float(fmat[0, :8].mean())
    assert abs(float(rb_s.combined_gpu_risk[0]) - (0.5 * float(fmat[0, 0]) + 0.5 * expected_n0)) < 1e-6
    print("  [PASS] 8. DenseRiskFeed Top-p% Slicing & Vectorized Single-Stage Buffers", flush=True)

    # 9. Single-Stage Linear Solver: Avoidance, Soft Deferral + Anti-Starvation, Junho Comparator
    ff_ss = FaultTapeFeed((FaultEvent(0, 0, 450.0, 2, 0, 0, 31, True, False),), 0, 20)
    # Node 0 risky (0.9), Node 1 clean (0.0) -> Single-Stage picks Node 1 and avoids XID on GPU 0
    fmat2 = np.zeros((20, 16), dtype=np.float32)
    fmat2[:, :8] = 0.90
    rmat2 = np.tile(np.arange(1, 17, dtype=np.uint16), (20, 1))
    df2 = DenseRiskFeed(fmat2, rmat2, top_pct=100.0)
    cfg_ss = SimConfig("ss", "Single-Stage", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=100.0, omega_node=0.5, beta_risk=0.5, lambda_pack=1e-3, warmup_hours=0.0)
    res_ss = RiskLabBloxEngine(topo2, [Job("ss8", 0.0, 1200.0, 8, checkpoint_interval_s=300.0)], ff_ss, df2, cfg_ss, 20).run()
    assert res_ss.summary["active_xid_job_interruptions"] == 0 and res_ss.summary["completed_jobs"] == 1
    # Soft Deferral when ALL GPUs risky (0.9) with high beta_risk -> defers at t=0 then launches via anti-starvation aging
    fmat_all = np.full((30, 16), 0.90, dtype=np.float32)
    df_all = DenseRiskFeed(fmat_all, np.tile(np.arange(1, 17, dtype=np.uint16), (30, 1)), top_pct=100.0)
    cfg_def = SimConfig("sd", "Single-Stage", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=100.0, omega_node=0.5, beta_risk=0.5, lambda_pack=1e-3, allow_deferral=True, checkpoint_interval_s=600.0, warmup_hours=0.0)
    res_def = RiskLabBloxEngine(topo2, [Job("def1", 0.0, 300.0, 1, checkpoint_interval_s=600.0)], FaultTapeFeed((), 0, 30), df_all, cfg_def, 30).run()
    assert res_def.summary["soft_deferral_count"] >= 1 and res_def.summary["completed_jobs"] == 1
    # Junho comparator runs cleanly with zero deferrals
    cfg_jh = SimConfig("jh", "Junho-Style", optimization_stage="single_stage", risk_source="ml", placement_mode="risk_weighted", top_pct=100.0, omega_node=0.0, beta_risk=0.0, lambda_pack=0.0, allow_deferral=False, junho_lexicographic=True, warmup_hours=0.0)
    res_jh = RiskLabBloxEngine(topo2, [Job("jh8", 0.0, 1200.0, 8, checkpoint_interval_s=300.0)], ff_ss, df2, cfg_jh, 20).run()
    assert res_jh.summary["active_xid_job_interruptions"] == 0 and res_jh.summary["soft_deferral_count"] == 0
    print("  [PASS] 9. Single-Stage Linear Solver, Soft Deferral Aging & Junho Comparator", flush=True)
    print("\n[Self-Check] ALL 9 invariant checks PASSED!", flush=True)


# =====================================================================
# 12. CLI Entry Point
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Scale Blox + RiskLab Simulator (Single-File)")
    parser.add_argument("--self-check", action="store_true", help="Run 9 invariant unit tests and exit")
    parser.add_argument("--audit", action="store_true", help="Run Phase 0 real-data schema & load audit")
    parser.add_argument("--mode", choices=["smoke", "main", "tracks", "sensitivity", "param_study", "cutoff_study", "branch_compare", "algo_compare", "all"], default="main")
    parser.add_argument("--risk-tape", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "simulator")
    parser.add_argument("--budget-k", type=int, default=50)
    parser.add_argument("--omega", type=float, default=0.50, help="Single-Stage node spillover weight omega in [0,1]")
    parser.add_argument("--beta-risk", type=float, default=0.50, help="Single-Stage expected risk weight / Soft Deferral scale")
    parser.add_argument("--lambda-pack", type=float, default=1e-3, help="Single-Stage linear node-fragmentation penalty")
    parser.add_argument("--node-agg", choices=["mean", "max"], default="mean")
    parser.add_argument("--only-pcts", type=str, default=None, help="Comma-separated Top-p list for incremental cutoff_study (e.g. 40,60,70,80,90)")
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--skip-temp", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
        return
    if args.audit:
        run_phase0_audit(args.risk_tape, args.out_dir)
        return
    only_pcts = tuple(float(x.strip()) for x in args.only_pcts.split(",") if x.strip()) if args.only_pcts else None
    run_suite(
        args.mode, args.risk_tape, args.out_dir, args.budget_k, args.seed, args.skip_temp,
        omega=args.omega, beta_risk=args.beta_risk, lambda_pack=args.lambda_pack, node_agg=args.node_agg,
        only_pcts=only_pcts,
    )


if __name__ == "__main__":
    main()
