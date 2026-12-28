"""Track B Analyzer: 4 Optimization Algorithms (Greedy / SA / Tabu / MILP) x 3 Scenarios.

Consumes outputs from:
  python simulator/run_blox_simulator.py --mode algo_compare --beta-risk 0.0 --omega 0.5 --lambda-pack 0.001 --node-agg max

Produces (under outputs/simulator/algo_analysis/):
  - algo_summary_table.csv
  - algo_paired_tests.csv
  - ALGO_COMPARE_REPORT.md
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent


def load_daily_rollback_s(sim_dir: Path, run_id: str, warmup_days: int = 2) -> np.ndarray:
    tl = pd.read_csv(sim_dir / "runs" / run_id / "daily_timeline.csv").sort_values("day_idx")
    ss = tl[tl["day_idx"] >= warmup_days]
    if "rollback_gpu_s" in ss.columns:
        return ss["rollback_gpu_s"].to_numpy(dtype=np.float64)
    return ss["lost_gpu_hours"].to_numpy(dtype=np.float64) * 3600.0


def paired_daily_bootstrap(diff: np.ndarray, n_boot: int = 10_000, seed: int = 20261226) -> dict[str, float]:
    d = np.asarray(diff, dtype=np.float64)
    obs = float(d.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bt = d[idx].sum(axis=1)
    lo, hi = np.quantile(bt, [0.025, 0.975])
    nz = d[np.abs(d) > 1e-12]
    if len(nz) > 0:
        try:
            wp_two = float(stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
            wp_less = float(stats.wilcoxon(nz, alternative="less", zero_method="wilcox").pvalue)
        except ValueError:
            wp_two, wp_less = 1.0, 1.0
    else:
        wp_two, wp_less = 1.0, 1.0
    return {
        "obs_diff_gpu_s": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_boot_a_better": float((bt < 0.0).mean()),
        "wilcoxon_p_less": wp_less,
        "wilcoxon_p_two_sided": wp_two,
        "nonzero_days": int(len(nz)),
    }


def run_analysis(sim_dir: Path, n_boot: int = 10_000) -> None:
    out_dir = sim_dir / "algo_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sim_dir / "summary_algo_compare.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}. Run --mode algo_compare first.")

    df = pd.read_csv(csv_path)
    df["rollback_gpu_s"] = df["checkpoint_rollback_gpu_hours"].astype(float) * 3600.0
    df["total_lost_gpu_s"] = df["job_failure_lost_gpu_hours"].astype(float) * 3600.0

    # Map scenario & OFF baseline
    def _scen(rid: str) -> str:
        if rid.startswith("AC_S1_p50_1x"): return "S1: Top-50% (1.0x)"
        if rid.startswith("AC_S2_p50_25x"): return "S2: Top-50% (2.5x)"
        if rid.startswith("AC_S3_p100_1x"): return "S3: Top-100% (1.0x)"
        if rid == "AC_S1_1x_OFF": return "OFF (1.0x)"
        if rid == "AC_S2_25x_OFF": return "OFF (2.5x)"
        return "Other"

    df["scenario"] = df["run_id"].map(_scen)
    off_1x = float(df.loc[df["run_id"] == "AC_S1_1x_OFF", "rollback_gpu_s"].iloc[0]) if (df["run_id"] == "AC_S1_1x_OFF").any() else float("nan")
    off_25x = float(df.loc[df["run_id"] == "AC_S2_25x_OFF", "rollback_gpu_s"].iloc[0]) if (df["run_id"] == "AC_S2_25x_OFF").any() else float("nan")

    def _rb_red(row: pd.Series) -> float:
        base = off_25x if float(row["load_scale"]) > 1.5 else off_1x
        return 100.0 * (base - float(row["rollback_gpu_s"])) / base if np.isfinite(base) and base > 0 else float("nan")

    df["rollback_red_pct_vs_off"] = df.apply(_rb_red, axis=1)
    df.to_csv(out_dir / "algo_summary_table.csv", index=False)

    # Paired 61-day tests within each scenario
    pair_rows: list[dict[str, Any]] = []
    for s_tag, s_name in (("S1_p50_1x", "S1: Top-50% 1.0x"), ("S2_p50_25x", "S2: Top-50% 2.5x"), ("S3_p100_1x", "S3: Top-100% 1.0x")):
        for a, b in (("sa", "greedy"), ("tabu", "greedy"), ("milp", "greedy"), ("milp", "tabu"), ("tabu", "sa")):
            ra, rb = f"AC_{s_tag}_{a}", f"AC_{s_tag}_{b}"
            if (sim_dir / "runs" / ra / "daily_timeline.csv").exists() and (sim_dir / "runs" / rb / "daily_timeline.csv").exists():
                da = load_daily_rollback_s(sim_dir, ra)
                db = load_daily_rollback_s(sim_dir, rb)
                res = paired_daily_bootstrap(da - db, n_boot=n_boot)
                pair_rows.append({"scenario": s_name, "pair": f"{a.upper()} vs {b.upper()}", "run_a": ra, "run_b": rb, **res})
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "algo_paired_tests.csv", index=False)

    lines = [
        "# Track B: 4종 최적화 알고리즘 (Greedy / SA / Tabu / MILP) × 3개 시나리오 비교 보고서",
        "",
        "- **공통 모형**: 최종 확정 Single-Stage 선형 목적함수 (`ω=0.5 max-agg`, `λ_pack=0.001`, `β=0`, **2-Opt 제거**)",
        "- **단위 통일**: 순수 롤백 (`GPU초`), 평균 체류시간 (`초`), 경합 에포크 풀이 시간 (`ms`)",
        "",
        "## 1. 전체 4 × 3 비교표 (+ Risk OFF 기준선)",
        "",
        "| 시나리오 | 알고리즘 | 순수 롤백 (GPU초) | OFF 대비 | 총 손실 (GPU초) | 피격 (≥8) | 평균 체류 (초) | 경합 에포크 | Greedy 개선 에포크 | 목적함수 개선(%) | 평균 / P95 시간 (ms) | 전체 실행(s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]
    for r in df.itertuples():
        sm = str(getattr(r, "solver_mode", "off")).upper()
        if r.run_id.endswith("_OFF"):
            sm = "OFF"
        cont = int(r.solver_contention_epochs) if hasattr(r, "solver_contention_epochs") and pd.notna(r.solver_contention_epochs) else 0
        imp = int(r.solver_improved_over_greedy) if hasattr(r, "solver_improved_over_greedy") and pd.notna(r.solver_improved_over_greedy) else 0
        imp_p = f"{r.solver_obj_improv_pct:+.3f}%" if hasattr(r, "solver_obj_improv_pct") and pd.notna(r.solver_obj_improv_pct) else "—"
        ms_s = f"{r.solver_ms_mean:.2f} / {r.solver_ms_p95:.2f}" if hasattr(r, "solver_ms_mean") and pd.notna(r.solver_ms_mean) else "—"
        red_s = f"{-r.rollback_red_pct_vs_off:+.1f}%" if pd.notna(r.rollback_red_pct_vs_off) else "—"
        lines.append(
            f"| {r.scenario} | **{sm}** | **{int(round(r.rollback_gpu_s)):,d}** | {red_s} | "
            f"{int(round(r.total_lost_gpu_s)):,d} | {int(r.active_xid_job_interruptions)} ({int(r.large_job_interruptions_ge8)}) | "
            f"{r.mean_jct_s:,.3f} | {cont:,d} | {imp:,d} | {imp_p} | {ms_s} | {r.wall_time_s:.1f} |"
        )

    if not pair_df.empty:
        lines.extend([
            "",
            "## 2. 시나리오별 61일 쌍체 부트스트랩 (순수 롤백 GPU초 기준)",
            "",
            "| 시나리오 | 비교 (A vs B) | Δ (A − B, GPU초) | 95% 신뢰구간 | P(A < B) | 61일 Wilcoxon p (양측) |",
            "| :--- | :--- | ---: | :---: | ---: | ---: |",
        ])
        for r in pair_df.itertuples():
            lines.append(
                f"| {r.scenario} | {r.pair} | **{int(round(r.obs_diff_gpu_s)):+,d}** | "
                f"`[{int(round(r.ci95_lo)):+,d}, {int(round(r.ci95_hi)):+,d}]` | "
                f"{100.0 * r.p_boot_a_better:.1f}% | {r.wilcoxon_p_two_sided:.4f} |"
            )

    (out_dir / "ALGO_COMPARE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Done] Track B report written -> {out_dir / 'ALGO_COMPARE_REPORT.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Track B 4-algorithm x 3-scenario benchmark")
    parser.add_argument("--sim-dir", type=Path, default=PROJECT_ROOT / "outputs" / "simulator")
    parser.add_argument("--n-boot", type=int, default=10_000, help="Bootstrap resamples (default 10000)")
    args = parser.parse_args()
    run_analysis(args.sim_dir, n_boot=args.n_boot)


if __name__ == "__main__":
    main()
