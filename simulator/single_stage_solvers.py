"""Track B Solvers for the Finalized Single-Stage Linear GPU Placement Model (No 2-Opt).

Shared exact linear objective at epoch t over admitted jobs J_t and free GPUs F_t:
    Z(x, z) = sum_{j in J_t} [ V_j * sum_{i in F_t} r_tilde_i * x_{j,i}
                               + lam_pack * sum_{s in S} c_s * z_{j,s} ]
    where c_s = 1.0 + 0.1 * (free_count_s / gpn) is linear in z_{j,s} and encodes
    both minimum-node packing (primary) and tightest single-node best-fit (tie-break).

Four pluggable solvers (all strictly feasible under Gang, Exclusivity, Node-Coupling):
    1. greedy : Pure vulnerability-first sequential greedy (NO 2-Opt)
    2. sa     : Simulated Annealing (relocate + swap + 2-job repack, fixed budget & seed)
    3. tabu   : Tabu Search (best-improving neighbor search + tabu tenure + aspiration)
    4. milp   : Standard MILP via scipy.optimize.milp (HiGHS, mip_rel_gap=1e-3, time_limit=0.25s)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


@dataclass
class SolverTelemetry:
    """Lightweight per-run optimization telemetry (latency, contention epochs, objective sum)."""
    total_epochs: int = 0
    fast_path_epochs: int = 0
    contention_epochs: int = 0
    improved_over_greedy_epochs: int = 0
    greedy_obj_sum: float = 0.0
    solver_obj_sum: float = 0.0
    milp_calls: int = 0
    milp_optimal: int = 0
    milp_fallback: int = 0
    solve_ms: list[float] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        arr = np.asarray(self.solve_ms, dtype=np.float64) if self.solve_ms else np.zeros(1, dtype=np.float64)
        return {
            "solver_total_epochs": int(self.total_epochs),
            "solver_fast_path_epochs": int(self.fast_path_epochs),
            "solver_contention_epochs": int(self.contention_epochs),
            "solver_improved_over_greedy": int(self.improved_over_greedy_epochs),
            "solver_greedy_obj_sum": float(self.greedy_obj_sum),
            "solver_final_obj_sum": float(self.solver_obj_sum),
            "solver_obj_improv_pct": (100.0 * (self.greedy_obj_sum - self.solver_obj_sum) / max(self.greedy_obj_sum, 1e-12)) if self.greedy_obj_sum > 0 else 0.0,
            "solver_ms_mean": float(arr.mean()) if self.solve_ms else 0.0,
            "solver_ms_p95": float(np.quantile(arr, 0.95)) if self.solve_ms else 0.0,
            "solver_ms_p99": float(np.quantile(arr, 0.99)) if self.solve_ms else 0.0,
            "solver_ms_max": float(arr.max()) if self.solve_ms else 0.0,
            "solver_milp_calls": int(self.milp_calls),
            "solver_milp_optimal_pct": (100.0 * self.milp_optimal / max(self.milp_calls, 1)) if self.milp_calls > 0 else float("nan"),
            "solver_milp_fallbacks": int(self.milp_fallback),
        }


def _node_frag_cost(free_cnt: int, gpn: int, lam_pack: float) -> float:
    return lam_pack * (1.0 + 0.1 * (float(free_cnt) / float(gpn)))


def eval_assignment_objective(
    assign: Sequence[tuple[int, ...]],
    vulns: Sequence[float],
    r_tilde: np.ndarray,
    init_node_free: np.ndarray,
    gpn: int,
    lam_pack: float,
) -> float:
    """Exact linear Single-Stage objective shared identically across Greedy, SA, Tabu, MILP."""
    total = 0.0
    for gpus, vj in zip(assign, vulns):
        r_sum = 0.0
        nodes: set[int] = set()
        for g in gpus:
            r_sum += float(r_tilde[g])
            nodes.add(g // gpn)
        z_cost = sum(_node_frag_cost(int(init_node_free[n]), gpn, lam_pack) for n in nodes)
        total += vj * r_sum + z_cost
    return float(total)


def _greedy_place_one(
    dem: int, vj: float, r_tilde: np.ndarray, avail_mask: np.ndarray,
    node_free: np.ndarray, init_node_free: np.ndarray, gpn: int, lam_pack: float,
) -> tuple[int, ...] | None:
    """Pick exact lowest linear-cost GPUs for one job given current available GPU mask."""
    if int(node_free.sum()) < dem:
        return None
    n_nodes = len(node_free)
    r_2d = r_tilde.reshape(n_nodes, gpn)
    av_2d = avail_mask.reshape(n_nodes, gpn)

    if dem <= gpn:
        cands = np.flatnonzero(node_free >= dem)
        if len(cands):
            r_sub = np.where(av_2d[cands], r_2d[cands], np.float32(1e9))
            r_sums = np.sort(r_sub, axis=1)[:, :dem].sum(axis=1, dtype=np.float64)
            z_c = lam_pack * (1.0 + 0.1 * (init_node_free[cands].astype(np.float64) / float(gpn)))
            costs = vj * r_sums + z_c
            bn = int(cands[int(np.lexsort((cands, init_node_free[cands], costs))[0])])
            base = bn * gpn
            fl = [g for g in range(base, base + gpn) if avail_mask[g]]
            if dem < len(fl):
                fl.sort(key=lambda g: (float(r_tilde[g]), g))
            return tuple(fl[:dem])

    nonempty = np.flatnonzero(node_free > 0)
    if not len(nonempty):
        return None
    r_sub = np.where(av_2d[nonempty], r_2d[nonempty], np.float32(1e9))
    r_sorted = np.sort(r_sub, axis=1)
    cnt = node_free[nonempty].astype(np.int32)
    csum = np.cumsum(r_sorted, axis=1, dtype=np.float64)
    sum_all = csum[np.arange(len(nonempty)), cnt - 1]
    z_c = lam_pack * (1.0 + 0.1 * (init_node_free[nonempty].astype(np.float64) / float(gpn)))
    per_gpu = (vj * sum_all + z_c) / cnt
    ord_n = nonempty[np.lexsort((nonempty, -cnt, per_gpu))]

    rem, used, chosen = dem, set(), []
    for n_raw in ord_n:
        if rem <= 0:
            break
        if rem <= gpn:
            rs = np.array([int(n) for n in ord_n if int(n) not in used and int(node_free[int(n)]) >= rem], dtype=np.int32)
            if len(rs):
                rs_sub = np.where(av_2d[rs], r_2d[rs], np.float32(1e9))
                rs_sums = np.sort(rs_sub, axis=1)[:, :rem].sum(axis=1, dtype=np.float64)
                rz_c = lam_pack * (1.0 + 0.1 * (init_node_free[rs].astype(np.float64) / float(gpn)))
                c_rem = vj * rs_sums + rz_c
                bn = int(rs[int(np.lexsort((rs, init_node_free[rs], c_rem))[0])])
                base = bn * gpn
                fl = [g for g in range(base, base + gpn) if avail_mask[g]]
                if rem < len(fl):
                    fl.sort(key=lambda g: (float(r_tilde[g]), g))
                chosen.extend(fl[:rem])
                rem = 0
                break
        ni = int(n_raw)
        if ni in used:
            continue
        take = min(rem, int(node_free[ni]))
        base = ni * gpn
        fl = [g for g in range(base, base + gpn) if avail_mask[g]]
        if take < len(fl):
            fl.sort(key=lambda g: (float(r_tilde[g]), g))
        chosen.extend(fl[:take])
        used.add(ni)
        rem -= take
    return tuple(chosen) if len(chosen) == dem else None


def solve_greedy_batch(
    demands: Sequence[int], vulns: Sequence[float], r_tilde: np.ndarray,
    init_avail: np.ndarray, init_node_free: np.ndarray, gpn: int, lam_pack: float,
    order: Sequence[int] | None = None,
) -> list[tuple[int, ...]]:
    """Pure sequential greedy placement in vulnerability-descending (or custom) order. NO 2-Opt."""
    m = len(demands)
    if order is None:
        order = sorted(range(m), key=lambda k: (-vulns[k], -demands[k], k))
    av = init_avail.copy()
    nf = init_node_free.copy()
    res: list[tuple[int, ...]] = [() for _ in range(m)]
    for k in order:
        gpus = _greedy_place_one(demands[k], vulns[k], r_tilde, av, nf, init_node_free, gpn, lam_pack)
        if gpus is None:
            raise RuntimeError(f"Greedy failed to place job idx={k} (dem={demands[k]}, free={int(nf.sum())})")
        res[k] = gpus
        for g in gpus:
            av[g] = False
            nf[g // gpn] -= 1
    return res


def _is_trivial_lower_bound(
    assign: Sequence[tuple[int, ...]], demands: Sequence[int], r_tilde: np.ndarray,
    init_node_free: np.ndarray, gpn: int, lam_pack: float,
) -> bool:
    """True when every job gets 0 risk, minimum nodes ceil(g/8), and tightest possible node cost."""
    min_fc_global = int(init_node_free[init_node_free > 0].min()) if (init_node_free > 0).any() else gpn
    for gpus, dem in zip(assign, demands):
        for g in gpus:
            if float(r_tilde[g]) > 0.0:
                return False
        nodes = {g // gpn for g in gpus}
        if len(nodes) > (dem + gpn - 1) // gpn:
            return False
        if lam_pack > 0.0 and any(int(init_node_free[n]) > max(dem, min_fc_global) for n in nodes):
            return False
    return True


def _repack_subset(
    cur_assign: list[tuple[int, ...]], subset: Sequence[int], demands: Sequence[int],
    vulns: Sequence[float], r_tilde: np.ndarray, init_avail: np.ndarray,
    init_node_free: np.ndarray, gpn: int, lam_pack: float,
) -> list[tuple[int, ...]] | None:
    """Release GPUs of `subset` jobs and re-place them in the given `subset` order."""
    av = init_avail.copy()
    nf = init_node_free.copy()
    sub_set = set(subset)
    for k, gpus in enumerate(cur_assign):
        if k not in sub_set:
            for g in gpus:
                av[g] = False
                nf[g // gpn] -= 1
    nxt = list(cur_assign)
    for k in subset:
        gpus = _greedy_place_one(demands[k], vulns[k], r_tilde, av, nf, init_node_free, gpn, lam_pack)
        if gpus is None:
            return None
        nxt[k] = gpus
        for g in gpus:
            av[g] = False
            nf[g // gpn] -= 1
    return nxt


def _relocate_one_random(
    cur_assign: list[tuple[int, ...]], k: int, dem: int, r_tilde: np.ndarray,
    init_avail: np.ndarray, init_node_free: np.ndarray, gpn: int, rng: np.random.Generator,
) -> list[tuple[int, ...]] | None:
    """Move job k onto an alternative low-risk node set (for SA exploration)."""
    av = init_avail.copy()
    nf = init_node_free.copy()
    for j, gpus in enumerate(cur_assign):
        if j != k:
            for g in gpus:
                av[g] = False
                nf[g // gpn] -= 1
    if dem <= gpn:
        cands = np.flatnonzero(nf >= dem)
        if len(cands) <= 1:
            return None
        # Sample among top-8 lowest-risk candidate nodes
        r_2d = r_tilde.reshape(len(nf), gpn)
        av_2d = av.reshape(len(nf), gpn)
        r_sub = np.where(av_2d[cands], r_2d[cands], np.float32(1e9))
        r_sums = np.sort(r_sub, axis=1)[:, :dem].sum(axis=1)
        top_c = cands[np.argsort(r_sums)[: min(8, len(cands))]]
        cur_node = cur_assign[k][0] // gpn if len({g // gpn for g in cur_assign[k]}) == 1 else -1
        alts = [int(n) for n in top_c if int(n) != cur_node]
        if not alts:
            return None
        bn = int(alts[int(rng.integers(0, len(alts)))])
        base = bn * gpn
        fl = [g for g in range(base, base + gpn) if av[g]]
        fl.sort(key=lambda g: (float(r_tilde[g]), g))
        nxt = list(cur_assign)
        nxt[k] = tuple(fl[:dem])
        return nxt
    return None


def solve_sa_batch(
    demands: Sequence[int], vulns: Sequence[float], r_tilde: np.ndarray,
    init_avail: np.ndarray, init_node_free: np.ndarray, gpn: int, lam_pack: float,
    greedy_init: list[tuple[int, ...]], seed: int = 20261226, max_iters: int = 35,
) -> list[tuple[int, ...]]:
    """Simulated Annealing starting from Pure Greedy with 3 moves: swap, 2-job repack, relocate."""
    m = len(demands)
    if m < 2:
        return greedy_init
    rng = np.random.default_rng(seed)
    cur = list(greedy_init)
    cur_obj = eval_assignment_objective(cur, vulns, r_tilde, init_node_free, gpn, lam_pack)
    best, best_obj = list(cur), cur_obj
    t0 = max(cur_obj * 0.15, 1e-4)
    t_end = max(t0 * 0.01, 1e-7)
    alpha = (t_end / t0) ** (1.0 / max(max_iters, 1))
    temp = t0

    same_dem_pairs = [(i, j) for i in range(m) for j in range(i + 1, m) if demands[i] == demands[j]]
    for _ in range(max_iters):
        u = float(rng.random())
        cand: list[tuple[int, ...]] | None = None
        if u < 0.35 and same_dem_pairs:
            i, j = same_dem_pairs[int(rng.integers(0, len(same_dem_pairs)))]
            cand = list(cur)
            cand[i], cand[j] = cand[j], cand[i]
        elif u < 0.75:
            # Cross-demand 2-job or 3-job ruin-and-recreate in reversed/shuffled priority order
            sz = 2 if (m == 2 or rng.random() < 0.75) else min(3, m)
            sub = rng.choice(m, size=sz, replace=False).tolist()
            cand = _repack_subset(cur, sub, demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack)
        else:
            k = int(rng.integers(0, m))
            cand = _relocate_one_random(cur, k, demands[k], r_tilde, init_avail, init_node_free, gpn, rng)

        if cand is not None:
            c_obj = eval_assignment_objective(cand, vulns, r_tilde, init_node_free, gpn, lam_pack)
            delta = c_obj - cur_obj
            if delta < -1e-12 or (delta >= 0.0 and float(rng.random()) < math.exp(-delta / max(temp, 1e-12))):
                cur, cur_obj = cand, c_obj
                if c_obj < best_obj - 1e-12:
                    best, best_obj = list(cand), c_obj
        temp *= alpha
    return best


def solve_tabu_batch(
    demands: Sequence[int], vulns: Sequence[float], r_tilde: np.ndarray,
    init_avail: np.ndarray, init_node_free: np.ndarray, gpn: int, lam_pack: float,
    greedy_init: list[tuple[int, ...]], max_iters: int = 12, tenure: int = 4,
) -> list[tuple[int, ...]]:
    """Deterministic Tabu Search over swap + cross-demand 2-job repack neighborhood with aspiration."""
    m = len(demands)
    if m < 2:
        return greedy_init
    cur = list(greedy_init)
    cur_obj = eval_assignment_objective(cur, vulns, r_tilde, init_node_free, gpn, lam_pack)
    best, best_obj = list(cur), cur_obj
    tabu_until: dict[tuple[str, int, int], int] = {}

    # Focus on top-6 highest-V_j jobs (keeps per-epoch latency ~1-3 ms even in bursts)
    focus = sorted(range(m), key=lambda k: (-vulns[k], -demands[k], k))[: min(m, 6)]
    pairs = [(focus[a], focus[b]) for a in range(len(focus)) for b in range(a + 1, len(focus))]
    no_imp = 0

    for it in range(1, max_iters + 1):
        best_move = None
        best_cand: list[tuple[int, ...]] | None = None
        best_cand_obj = float("inf")

        for i, j in pairs:
            # Move 1: Exact swap if same demand
            if demands[i] == demands[j]:
                mkey = ("sw", i, j)
                cand = list(cur)
                cand[i], cand[j] = cand[j], cand[i]
                c_obj = eval_assignment_objective(cand, vulns, r_tilde, init_node_free, gpn, lam_pack)
                is_tabu = tabu_until.get(mkey, 0) >= it
                if (not is_tabu or c_obj < best_obj - 1e-12) and c_obj < best_cand_obj - 1e-12:
                    best_move, best_cand, best_cand_obj = mkey, cand, c_obj

            # Move 2: Cross-demand 2-job repack in reversed priority order (j before i -> escapes greedy lock-in)
            mkey = ("rp", j, i)
            cand = _repack_subset(cur, (j, i), demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack)
            if cand is not None and cand != cur:
                c_obj = eval_assignment_objective(cand, vulns, r_tilde, init_node_free, gpn, lam_pack)
                is_tabu = tabu_until.get(mkey, 0) >= it
                if (not is_tabu or c_obj < best_obj - 1e-12) and c_obj < best_cand_obj - 1e-12:
                    best_move, best_cand, best_cand_obj = mkey, cand, c_obj

        if best_cand is None or best_move is None:
            break
        cur, cur_obj = best_cand, best_cand_obj
        tabu_until[best_move] = it + tenure
        if cur_obj < best_obj - 1e-12:
            best, best_obj = list(cur), cur_obj
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 3:
                break
    return best


def _select_lossless_candidate_nodes(
    demands: Sequence[int], r_tilde: np.ndarray, init_avail: np.ndarray,
    init_node_free: np.ndarray, greedy_assign: Sequence[tuple[int, ...]], gpn: int,
) -> list[int]:
    """Select candidate nodes containing Greedy's nodes + all partial nodes + sufficient clean/low-risk empty nodes."""
    n_nodes = len(init_node_free)
    must_keep: set[int] = set()
    for gpus in greedy_assign:
        for g in gpus:
            must_keep.add(g // gpn)

    total_slots_needed = sum((d + gpn - 1) // gpn for d in demands) + len(demands) + 4
    r_2d = r_tilde.reshape(n_nodes, gpn)
    av_2d = init_avail.reshape(n_nodes, gpn)

    partial_clean: list[tuple[int, int]] = []
    empty_clean: list[int] = []
    risky_nodes: list[tuple[float, int, int]] = []

    for s in range(n_nodes):
        fc = int(init_node_free[s])
        if fc <= 0 or s in must_keep:
            continue
        rmax = float(np.where(av_2d[s], r_2d[s], -1.0).max())
        if rmax <= 0.0:
            if fc < gpn:
                partial_clean.append((fc, s))
            else:
                empty_clean.append(s)
        else:
            ravg = float(np.where(av_2d[s], r_2d[s], 0.0).sum()) / fc
            risky_nodes.append((ravg, -fc, s))

    # Keep up to 3 partial clean nodes per distinct free_count, plus bounded empty/risky nodes
    kept = set(must_keep)
    cap_nodes = max(len(must_keep) + 8, min(total_slots_needed, 24))
    by_fc: dict[int, list[int]] = {}
    for fc, s in sorted(partial_clean):
        by_fc.setdefault(fc, []).append(s)
    for slist in by_fc.values():
        for s in slist[:3]:
            if len(kept) < cap_nodes:
                kept.add(s)
    for s in empty_clean:
        if len(kept) < cap_nodes:
            kept.add(s)

    risky_nodes.sort()
    for _, _, s in risky_nodes:
        if len(kept) < cap_nodes:
            kept.add(s)
        else:
            break

    return sorted(kept)


def solve_milp_batch(
    demands: Sequence[int], vulns: Sequence[float], r_tilde: np.ndarray,
    init_avail: np.ndarray, init_node_free: np.ndarray, gpn: int, lam_pack: float,
    greedy_init: list[tuple[int, ...]], mip_rel_gap: float = 1e-3, time_limit: float = 0.25,
) -> tuple[list[tuple[int, ...]], bool, bool]:
    """Standard HiGHS MILP (scipy.optimize.milp) on exact linear objective.

    Returns `(assignment, is_optimal, used_fallback)`.
    """
    m = len(demands)
    g_obj = eval_assignment_objective(greedy_init, vulns, r_tilde, init_node_free, gpn, lam_pack)
    cand_nodes = _select_lossless_candidate_nodes(demands, r_tilde, init_avail, init_node_free, greedy_init, gpn)
    cand_gpus: list[int] = []
    node_to_local_gpus: list[list[int]] = []
    for s in cand_nodes:
        base = s * gpn
        loc = []
        for g in range(base, base + gpn):
            if init_avail[g]:
                loc.append(len(cand_gpus))
                cand_gpus.append(g)
        node_to_local_gpus.append(loc)

    n_g = len(cand_gpus)
    n_s = len(cand_nodes)
    n_x = m * n_g
    n_z = m * n_s
    n_var = n_x + n_z

    # Objective vector c
    c = np.zeros(n_var, dtype=np.float64)
    r_cand = np.array([float(r_tilde[g]) for g in cand_gpus], dtype=np.float64)
    for j in range(m):
        c[j * n_g : (j + 1) * n_g] = vulns[j] * r_cand
    z_costs = np.array([_node_frag_cost(int(init_node_free[s]), gpn, lam_pack) for s in cand_nodes], dtype=np.float64)
    for j in range(m):
        c[n_x + j * n_s : n_x + (j + 1) * n_s] = z_costs

    # Sparse constraint matrix A:
    #   1) m equalities: sum_i x_{j,i} == demands[j]
    #   2) n_g inequalities: sum_j x_{j,i} <= 1
    #   3) m * n_s aggregated node-coupling: sum_{i in F_s} x_{j,i} - min(g_j, |F_s|) * z_{j,s} <= 0
    rows_i: list[int] = []
    cols_j: list[int] = []
    vals: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    r_idx = 0

    for j in range(m):
        off = j * n_g
        for gi in range(n_g):
            rows_i.append(r_idx); cols_j.append(off + gi); vals.append(1.0)
        lb.append(float(demands[j])); ub.append(float(demands[j]))
        r_idx += 1

    for gi in range(n_g):
        for j in range(m):
            rows_i.append(r_idx); cols_j.append(j * n_g + gi); vals.append(1.0)
        lb.append(-np.inf); ub.append(1.0)
        r_idx += 1

    for j in range(m):
        x_off = j * n_g
        z_off = n_x + j * n_s
        dj = int(demands[j])
        for si, loc in enumerate(node_to_local_gpus):
            if not loc:
                continue
            cap = float(min(dj, len(loc)))
            for gi in loc:
                rows_i.append(r_idx); cols_j.append(x_off + gi); vals.append(1.0)
            rows_i.append(r_idx); cols_j.append(z_off + si); vals.append(-cap)
            lb.append(-np.inf); ub.append(0.0)
            r_idx += 1

    A = csc_matrix((vals, (rows_i, cols_j)), shape=(r_idx, n_var))
    res = milp(
        c=c,
        integrality=np.ones(n_var, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, np.array(lb), np.array(ub)),
        options={"mip_rel_gap": float(mip_rel_gap), "time_limit": float(time_limit), "disp": False},
    )

    if res.x is None or not np.isfinite(res.fun):
        return greedy_init, False, True

    # Decode binary solution & verify strict feasibility
    sol_x = np.rint(res.x[:n_x]).astype(np.int8).reshape(m, n_g)
    assign: list[tuple[int, ...]] = []
    used_gpus: set[int] = set()
    valid = True
    for j in range(m):
        picked = tuple(cand_gpus[gi] for gi in np.flatnonzero(sol_x[j] > 0))
        if len(picked) != demands[j] or any(g in used_gpus for g in picked):
            valid = False
            break
        used_gpus.update(picked)
        assign.append(picked)

    if not valid:
        return greedy_init, False, True
    m_obj = eval_assignment_objective(assign, vulns, r_tilde, init_node_free, gpn, lam_pack)
    if m_obj > g_obj + 1e-9:
        return greedy_init, False, True
    return assign, bool(res.status == 0), False


def dispatch_single_stage_solver(
    solver_mode: str,
    demands: Sequence[int],
    vulns: Sequence[float],
    r_tilde: np.ndarray,
    init_avail: np.ndarray,
    init_node_free: np.ndarray,
    gpn: int,
    lam_pack: float,
    seed: int = 20261226,
    telemetry: SolverTelemetry | None = None,
) -> list[tuple[int, ...]]:
    """Unified entry point for Greedy / SA / Tabu / MILP on the finalized Single-Stage linear objective."""
    t0 = time.perf_counter()
    greedy_assign = solve_greedy_batch(demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack)
    if telemetry is not None:
        telemetry.total_epochs += 1

    m = len(demands)
    g_obj = eval_assignment_objective(greedy_assign, vulns, r_tilde, init_node_free, gpn, lam_pack)
    is_trivial = (m == 1 and demands[0] <= gpn) or _is_trivial_lower_bound(greedy_assign, demands, r_tilde, init_node_free, gpn, lam_pack)

    if solver_mode == "greedy" or is_trivial:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if telemetry is not None:
            if is_trivial:
                telemetry.fast_path_epochs += 1
            else:
                telemetry.contention_epochs += 1
                telemetry.greedy_obj_sum += g_obj
                telemetry.solver_obj_sum += g_obj
                telemetry.solve_ms.append(elapsed_ms)
        return greedy_assign

    if solver_mode == "sa":
        final_assign = solve_sa_batch(demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack, greedy_assign, seed=seed)
    elif solver_mode == "tabu":
        final_assign = solve_tabu_batch(demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack, greedy_assign)
    elif solver_mode == "milp":
        final_assign, is_opt, used_fb = solve_milp_batch(demands, vulns, r_tilde, init_avail, init_node_free, gpn, lam_pack, greedy_assign)
        if telemetry is not None:
            telemetry.milp_calls += 1
            telemetry.milp_optimal += int(is_opt)
            telemetry.milp_fallback += int(used_fb)
    else:
        raise ValueError(f"Unsupported solver_mode: {solver_mode}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    f_obj = eval_assignment_objective(final_assign, vulns, r_tilde, init_node_free, gpn, lam_pack)
    if telemetry is not None:
        telemetry.contention_epochs += 1
        telemetry.greedy_obj_sum += g_obj
        telemetry.solver_obj_sum += f_obj
        if f_obj < g_obj - 1e-9:
            telemetry.improved_over_greedy_epochs += 1
        telemetry.solve_ms.append(elapsed_ms)
    return final_assign


def run_self_check() -> None:
    print("[Self-Check] Testing Greedy / SA / Tabu / MILP on synthetic contention instances...", flush=True)
    gpn, n_nodes = 8, 6
    ng = gpn * n_nodes
    init_avail = np.ones(ng, dtype=bool)
    # Node 0: 8 free, low risk 0.01 | Node 1: 4 free, zero risk 0.0 | Node 2: 8 free, high risk 0.40
    # Node 3..5: full (0 free)
    init_avail[8:12] = False
    init_avail[24:] = False
    init_nf = init_avail.reshape(n_nodes, gpn).sum(axis=1).astype(np.int8)
    r_tilde = np.zeros(ng, dtype=np.float32)
    r_tilde[0:8] = 0.01
    r_tilde[8:16] = 0.0
    r_tilde[16:24] = 0.40

    # Node 0: 8 free risk 0.0 | Node 1: 4 free risk 0.00005 | Node 2: 8 free risk 0.50
    # Greedy places Job 0 (4 GPU, V=50) on Node 0 (splits Node 0 -> 4 left), forcing Job 1 (8 GPU, V=40)
    # to split across Node 0+Node 1 (2 nodes -> heavy fragmentation penalty).
    # Optimal MILP/Tabu places Job 0 on Node 1 (4 GPU) and Job 1 on Node 0 (8 GPU, 1 clean node)!
    r_tilde[:] = 0.0
    r_tilde[0:8] = 0.0
    r_tilde[8:16] = 5e-5
    r_tilde[16:24] = 0.50
    demands = [4, 8]
    vulns = [50.0, 40.0]
    lam = 0.05

    objs = {}
    for sm in ("greedy", "sa", "tabu", "milp"):
        a = dispatch_single_stage_solver(sm, demands, vulns, r_tilde, init_avail, init_nf, gpn, lam, seed=42)
        used = [g for gpus in a for g in gpus]
        assert len(used) == len(set(used)) == sum(demands), f"{sm} violated exclusivity!"
        assert all(init_avail[g] for g in used), f"{sm} used busy GPU!"
        objs[sm] = eval_assignment_objective(a, vulns, r_tilde, init_nf, gpn, lam)
    print(f"  Objectives: Greedy={objs['greedy']:.5f} | SA={objs['sa']:.5f} | Tabu={objs['tabu']:.5f} | MILP={objs['milp']:.5f}", flush=True)
    assert objs["milp"] < objs["greedy"] - 1e-6, "MILP must strictly beat Greedy on lock-in instance!"
    assert objs["tabu"] <= objs["milp"] + 1e-6, "Tabu must find optimal on 2-job lock-in instance!"
    assert objs["sa"] <= objs["greedy"] + 1e-9, "SA must be at least as good as Greedy!"
    print("  [PASS] Feasibility, Greedy lock-in escape, Tabu & MILP optimality verified!", flush=True)


if __name__ == "__main__":
    run_self_check()
