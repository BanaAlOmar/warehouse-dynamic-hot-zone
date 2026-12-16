"""Shared machinery for the reviewer-revision experiments (rev_*.py).

Everything here reuses the archived pipeline (Layout, ReslotProblem, solve_a1,
eval_week); nothing changes the archived policies.  Outputs go to
``exp/out/revision``.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exp import policies as P                      # noqa: E402
from exp.core import Layout, WALK_SPEED            # noqa: E402
from exp.problem import ReslotProblem              # noqa: E402
from exp.runner import eval_week, load_all         # noqa: E402
from exp.solvers import solve_a1                   # noqa: E402

OUT = ROOT / "exp" / "out"
REV = OUT / "revision"
REV.mkdir(parents=True, exist_ok=True)
TRAIN = list(range(1, 13))
TEST = list(range(13, 22))
K_POOL = 1600
HANDLING_S = 60.0


def load():
    meta, skus, F, X, lines, orders, unit_vol, imputed = load_all()
    cal = json.load(open(OUT / "calib_chosen.json"))
    return dict(meta=meta, skus=skus, F=F, X=X, lines=lines, orders=orders,
                unit_vol=unit_vol, imputed=imputed, B=int(cal["B"]),
                lam=float(cal["lambda"]), alpha=float(cal["alpha"]),
                kappa=float(cal["move_cost_m"]))


# ---------------------------------------------------------------------------
# forecasters: row t = forecast FOR week t+1 (1-based) from data through t-1
# ---------------------------------------------------------------------------
def fc_naive(X):
    return np.vstack([X[0:1], X[:-1]]).astype(float)


def fc_es(X, alpha):
    F = np.zeros_like(X, dtype=float)
    F[0] = X[0]
    for t in range(1, len(X)):
        F[t] = alpha * X[t - 1] + (1 - alpha) * F[t - 1]
    return F


def fc_ma(X, k=4):
    F = np.zeros_like(X, dtype=float)
    F[0] = X[0]
    for t in range(1, len(X)):
        F[t] = X[max(0, t - k):t].mean(0)
    return F


def fc_tsb(X, a_p=0.2, a_z=0.2):
    """Teunter-Syntetos-Babai intermittent-demand forecast."""
    X = X.astype(float)
    p = (X[0] > 0).astype(float)
    z = np.where(X[0] > 0, X[0], X[X > 0].mean() if (X > 0).any() else 0.0)
    F = np.zeros_like(X)
    F[0] = p * z
    for t in range(1, len(X)):
        occ = X[t - 1] > 0
        p = p + a_p * (occ - p)
        z = np.where(occ, z + a_z * (X[t - 1] - z), z)
        F[t] = p * z
    return F


def mase(actual, fc, insample):
    denom = np.mean(np.abs(np.diff(insample, axis=0)), axis=0) + 1e-9
    return float(np.mean(np.mean(np.abs(actual - fc), axis=0) / denom))


# ---------------------------------------------------------------------------
# policy steps
# ---------------------------------------------------------------------------
def a1_step(F, lay, B, lam=0.0, alpha=0.1, K=K_POOL, **kw):
    def step(prev, w):
        prob = ReslotProblem(prev, F[w - 1], lay, B, lam, alpha, K=K)
        return solve_a1(prob, **kw)
    return step


def reclass_step(X, F, lay, B, window=12, rank_on="trailing", lam=0.0, alpha=0.1):
    """Weekly reclassification (budgeted re-ABC), identical to retail2_pass2.

    A fresh full-turnover target is computed from the trailing ``window`` weeks
    of realized demand (``rank_on='trailing'``) or from the forecast
    (``rank_on='forecast'``).  ``budget_repair`` then accepts relocations
    toward that target in decreasing order of the misplacement score
        m_s = dhat_s * (c[l_{t-1}(s)] - c[l*(s)]),
    i.e. forecast pick lines times the depot-distance reduction from moving s
    to its target slot, charging 1 per fill and 2 per exchange, until B
    relocated SKUs.
    """
    def step(prev, w):
        if rank_on == "trailing":
            score = X[max(0, w - 1 - window):w - 1].sum(0)
        else:
            score = F[w - 1]
        target = P.b1_abc(score, lay)
        pr = ReslotProblem(prev, F[w - 1], lay, B, lam, alpha, K=K_POOL)
        return pr.budget_repair(target)
    return step


def run_traj(name, lay, D, weeks, init, step, do_des=True, n_pickers=25,
             keep_assign=False):
    assign = init.copy()
    rows, store = [], {}
    for w in weeks:
        new = step(assign, w)
        assert len(np.unique(new)) == len(new), f"{name} w{w}: duplicate slots"
        moves = int((new != assign).sum())
        reloc = relocation_costs(lay, assign, new, D["unit_vol"])
        assign = new
        m = eval_week(lay, assign, D["lines"], D["orders"], w, n_pickers, do_des)
        m.update(policy=name, moves=moves, **reloc)
        rows.append(m)
        if keep_assign:
            store[w] = assign.copy()
    df = pd.DataFrame(rows)
    return (df, store) if keep_assign else df


# ---------------------------------------------------------------------------
# relocation effort (R1-2 / R2-4) and budget audit (R2-3)
# ---------------------------------------------------------------------------
def move_structure(prev, new):
    """Decompose the weekly reassignment prev -> new into chains and cycles of
    slot-to-slot transfers.  A chain ending in a previously empty slot can be
    executed with k physical transfers; a closed cycle of k SKUs needs k + 1
    (one temporary buffer placement)."""
    moved = np.where(prev != new)[0]
    nxt = {int(prev[s]): int(new[s]) for s in moved}       # src slot -> tgt slot
    srcs = set(nxt)
    tgts = set(nxt.values())
    seen, n_cycles, n_chains, cyc_len, chain_len = set(), 0, 0, [], []
    for start in [s for s in srcs if s not in tgts]:       # chain heads
        k, cur = 0, start
        while cur in nxt:
            seen.add(cur); cur = nxt[cur]; k += 1
        n_chains += 1; chain_len.append(k)
    for s in srcs:
        if s in seen:
            continue
        k, cur = 0, s
        while cur not in seen:
            seen.add(cur); cur = nxt[cur]; k += 1
        n_cycles += 1; cyc_len.append(k)
    return {"relocated_skus": len(moved), "n_chains": n_chains,
            "n_cycles": n_cycles,
            "physical_transfers": len(moved) + n_cycles,
            "max_cycle_len": max(cyc_len) if cyc_len else 0,
            "max_chain_len": max(chain_len) if chain_len else 0}


def relocation_costs(lay, prev, new, unit_vol, handling_s=HANDLING_S, v=WALK_SPEED):
    """Travel-equivalent relocation effort (metres) under four cost models.

    kappa_const : kappa = 2*median(c) + v*h per relocated SKU (manuscript Eq. 13)
    dedicated   : one dedicated trip per transfer, depot -> source -> target ->
                  depot, plus handling; cycles add one buffer handling
    chained     : one operator executes all transfers in a single tour
                  (nearest-neighbour order), plus handling
    volume      : dedicated trips with handling time scaled by
                  (unit volume / median)^(1/3), clipped to [0.5, 3]
    """
    moved = np.where(prev != new)[0]
    ms = move_structure(prev, new)
    hm = v * handling_s
    kappa = 2 * float(np.median(lay.slot_depot)) + hm
    out = {"kappa_m": kappa, **ms,
           "reloc_kappa_m": kappa * len(moved)}
    if len(moved) == 0:
        out.update(reloc_dedicated_m=0.0, reloc_chained_m=0.0, reloc_volume_m=0.0)
        return out
    src, tgt = prev[moved], new[moved]
    c = lay.slot_depot
    carry = lay.slot_distance(src, tgt)
    extra = ms["n_cycles"] * hm
    out["reloc_dedicated_m"] = float((c[src] + carry + c[tgt]).sum() + hm * len(moved) + extra)
    vol = np.asarray(unit_vol, dtype=float)
    scale = np.clip((vol[moved] / np.median(vol)) ** (1 / 3), 0.5, 3.0)
    out["reloc_volume_m"] = float((c[src] + carry + c[tgt]).sum()
                                  + (hm * scale).sum() + extra)
    # chained tour: nearest neighbour over transfers starting from depot
    left = list(range(len(moved)))
    pos_depot, cur, tour = True, None, 0.0
    while left:
        if pos_depot:
            dist = c[src[left]]
        else:
            dist = lay.slot_distance(np.full(len(left), cur), src[left])
        k = int(np.argmin(dist))
        i = left.pop(k)
        tour += float(dist[k]) + float(carry[i])
        cur, pos_depot = int(tgt[i]), False
    tour += float(c[cur])
    out["reloc_chained_m"] = tour + hm * len(moved) + extra
    return out


def trace_audit(trace, prev, new):
    """Audit greedy operations against the final-state budget (R2-3)."""
    touches = {}
    charge = 0
    for sku, src, tgt, occ in trace:
        touches[sku] = touches.get(sku, 0) + 1
        charge += 1 if occ < 0 else 2
        if occ >= 0:
            touches[occ] = touches.get(occ, 0) + 1
    final = set(np.where(prev != new)[0].tolist())
    multi = [s for s, k in touches.items() if k > 1]
    return {"greedy_ops": len(trace),
            "ops_fills": sum(1 for t in trace if t[3] < 0),
            "ops_exchanges": sum(1 for t in trace if t[3] >= 0),
            "cumulative_op_charge": charge,
            "skus_touched": len(touches),
            "skus_touched_more_than_once": len(multi),
            "skus_touched_but_unchanged": len(set(touches) - final),
            "final_relocated_skus": len(final)}


def save(df, name):
    path = REV / name
    df.to_csv(path, index=False)
    print("wrote", path, flush=True)
    return path


def des_components(lay, assign, D, w, n_pickers=25, pick_time=10.0, aisle_cap=3):
    """Same event logic as core.des_replay, but returns the per-order
    decomposition throughput = picker-queue wait + aisle-blocking wait + service.
    Used only to explain throughput-time effects (R1-7)."""
    import heapq
    from exp.runner import week_orders
    O, si, ptr = week_orders(D["lines"], D["orders"], w)
    slot = assign[si]
    oa, ob, oy = lay.slot_a[slot], lay.slot_b[slot], lay.slot_y[slot]
    travel_s = lay.route_lengths(oa, ob, oy, ptr, "sshape") / WALK_SPEED
    t0 = (O["t0"] - O["t0"].min()).dt.total_seconds().values
    nl = np.diff(ptr)
    seqs = [list(dict.fromkeys(zip(ob[ptr[i]:ptr[i + 1]], oa[ptr[i]:ptr[i + 1]])))
            for i in range(len(O))]
    free = [0.0] * n_pickers
    heapq.heapify(free)
    occ_all = {}
    q = np.zeros(len(O)); blk = np.zeros(len(O)); svc = travel_s + nl * pick_time
    for oi in np.argsort(t0):
        start = max(heapq.heappop(free), t0[oi])
        q[oi] = start - t0[oi]
        seg = svc[oi] / max(len(seqs[oi]), 1)
        t = start
        for A in seqs[oi]:
            occ = occ_all.setdefault(A, [])
            while occ and occ[0] <= t:
                heapq.heappop(occ)
            if len(occ) >= aisle_cap:
                fa = heapq.heappop(occ)
                if fa > t:
                    blk[oi] += fa - t
                    t = fa
            heapq.heappush(occ, t + seg)
            t += seg
        heapq.heappush(free, t)
    return {"service_min": svc.mean() / 60, "queue_min": q.mean() / 60,
            "blocking_min": blk.mean() / 60,
            "tput_min": (q + blk + svc).mean() / 60,
            "work_h": svc.sum() / 3600,
            "active_hours": float(O["t0"].dt.floor("h").nunique())}
