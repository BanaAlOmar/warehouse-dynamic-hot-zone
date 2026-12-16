"""Revision R1-3 / R2-5: search controls on matched feasible sets.

Paired same-state diagnostic (each week, every solver starts from the deployed
A1 trajectory's start-of-week assignment, uses the same forecast and B = 100):
  A1_full            deployed greedy (fills + exchanges over the shared pool)
  Exact_fullpool     certified optimum over the SAME pool as A1_full
                     (solvers.solve_exact_fullpool; Lagrangian bound + MIP)
  A1_swaponly        greedy restricted to exchanges among decision SKUs
  Exact_ownslot      archived sparse exact model (permutations of own slots),
                     warm arcs from A1_swaponly -> same feasible set as A1_swaponly
  GA_cold_s{0..9}    direct-assignment GA, NO warm start, 10 seeds
  GA_warm_s0         GA with the archived warm start (for reference)
Independent trajectories vs the fitted baseline (policy-level comparison):
  traj_A1, traj_Exact_fullpool, traj_GA_cold_s{0..9}
Outputs: revision/search_sameState_weekly.csv, search_sameState_effects.csv,
         search_traj_weekly.csv, search_traj_effects.csv
"""
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from revision_common import (Layout, P, ReslotProblem, TEST, load, run_traj, save,
                             solve_a1)
from solvers import solve_a2, solve_exact_assignment, solve_exact_fullpool
from runner import eval_week
from inference import diff_row, effect_row

D = load()
X, F, B = D["X"], D["F"], D["B"]
lay = Layout()
init = P.b1_abc(X[:12].sum(0), lay)
SEEDS = range(10)
ROUTE = lambda a, w: eval_week(lay, a, D["lines"], D["orders"], w, do_des=False)["travel_total_km"]

# ---------------- paired same-state diagnostic ----------------
rows, diag = [], []
assign = init.copy()
for w in TEST:
    prob = ReslotProblem(assign, F[w - 1], lay, B, 0.0, 0.1, K=1600)
    cands = {}
    t = time.time(); cands["A1_full"] = solve_a1(prob); ta1 = time.time() - t
    ex, info = solve_exact_fullpool(prob, warm_assign=cands["A1_full"])
    cands["Exact_fullpool"] = ex
    diag.append({"week": w, "solver": "Exact_fullpool", "a1_s": ta1,
                 **{k: v for k, v in info.items() if k != "candidate_scope"}})
    cands["A1_swaponly"] = solve_a1(prob, LEV=10 ** 6, EMPTY=0)
    ex2, info2 = solve_exact_assignment(prob, warm_assign=cands["A1_swaponly"],
                                        partners_per_sku=30, time_limit=300)
    cands["Exact_ownslot"] = ex2
    diag.append({"week": w, "solver": "Exact_ownslot",
                 **{k: v for k, v in info2.items() if k not in ("candidate_scope",)}})
    for s in SEEDS:
        cands[f"GA_cold_s{s}"] = solve_a2(prob, seed=s, warm=None)
    cands["GA_warm_s0"] = solve_a2(prob, seed=0, warm=cands["A1_full"])
    base_obj = prob.objective(assign)
    for name, a in cands.items():
        rows.append({"week": w, "solver": name, "travel_total_km": ROUTE(a, w),
                     "surrogate_gain": base_obj - prob.objective(a),
                     "moves": int((a != assign).sum())})
    print(w, {r["solver"]: round(r["travel_total_km"], 2) for r in rows[-len(cands):]
              if not r["solver"].startswith("GA_cold_s") or r["solver"] == "GA_cold_s0"},
          "gap%", round(info["certified_gap_pct"], 6), flush=True)
    assign = cands["A1_full"]
ss = pd.DataFrame(rows)
save(ss, "search_sameState_weekly.csv")
save(pd.DataFrame(diag), "search_sameState_diagnostics.csv")

p = ss.pivot(index="week", columns="solver", values="travel_total_km").loc[TEST]
g = ss.pivot(index="week", columns="solver", values="surrogate_gain").loc[TEST]
ga_cold = [f"GA_cold_s{s}" for s in SEEDS]
p["GA_cold_best"] = p[ga_cold].min(axis=1)
p["GA_cold_mean"] = p[ga_cold].mean(axis=1)
g["GA_cold_mean"] = g[ga_cold].mean(axis=1)
eff = []
for a, b, scope in [("Exact_fullpool", "A1_full", "identical feasible set (full shared pool)"),
                    ("Exact_ownslot", "A1_swaponly", "identical feasible set (own-slot permutations)"),
                    ("Exact_ownslot", "A1_full", "archived comparison (different feasible sets)"),
                    ("GA_cold_mean", "A1_full", "identical pool, no warm start, mean of 10 seeds"),
                    ("GA_cold_best", "A1_full", "best of 10 seeds per week (optimistic)"),
                    ("GA_warm_s0", "A1_full", "archived warm-started GA"),
                    ("A1_swaponly", "A1_full", "effect of disallowing fills")]:
    r = effect_row(f"{a} vs {b}", p[a], p[b], scope=scope)
    r["surrogate_gain_diff_pct"] = 100 * (g[a].sum() / g[b].sum() - 1) if a in g and b in g else np.nan
    # equivalence reading: is the 95% interval inside +/-0.5% ?
    r["ci_within_pm0.5pct"] = bool(r["cbb_lo"] > -0.5 and r["cbb_hi"] < 0.5)
    eff.append(r)
eff = pd.DataFrame(eff)
save(eff, "search_sameState_effects.csv")
pd.set_option("display.width", 250)
print(eff[["comparison", "mean_weekly_pct", "cbb_lo", "cbb_hi", "hac_lo", "hac_hi",
           "favorable_weeks", "surrogate_gain_diff_pct"]].round(3).to_string(index=False))

# ---------------- independent trajectories ----------------
def exact_step(prev, w):
    prob = ReslotProblem(prev, F[w - 1], lay, B, 0.0, 0.1, K=1600)
    return solve_exact_fullpool(prob, warm_assign=solve_a1(prob))[0]

def ga_step(seed):
    def step(prev, w):
        return solve_a2(ReslotProblem(prev, F[w - 1], lay, B, 0.0, 0.1, K=1600),
                        seed=seed, warm=None)
    return step

frames = [run_traj("B1", lay, D, TEST, init, lambda a, w: a, do_des=False),
          run_traj("traj_A1", lay, D, TEST, init,
                   lambda a, w: solve_a1(ReslotProblem(a, F[w - 1], lay, B, 0.0, 0.1, K=1600)),
                   do_des=False),
          run_traj("traj_Exact_fullpool", lay, D, TEST, init, exact_step, do_des=False)]
for s in SEEDS:
    frames.append(run_traj(f"traj_GA_cold_s{s}", lay, D, TEST, init, ga_step(s), do_des=False))
    print("GA traj seed", s, frames[-1].travel_total_km.mean(), flush=True)
tr = pd.concat(frames, ignore_index=True)
save(tr, "search_traj_weekly.csv")
pt = tr.pivot(index="week", columns="policy", values="travel_total_km").loc[TEST]
teff = [effect_row(f"{c} vs B1", pt[c], pt["B1"]) for c in pt.columns if c != "B1"]
teff.append(effect_row("traj_Exact_fullpool vs traj_A1", pt["traj_Exact_fullpool"], pt["traj_A1"]))
teff = pd.DataFrame(teff)
ga_eff = teff[teff.comparison.str.startswith("traj_GA_cold")]["mean_weekly_pct"]
teff["ga_cold_seed_sd_pp"] = ga_eff.std(ddof=1)
save(teff, "search_traj_effects.csv")
print(teff[["comparison", "mean_weekly_pct", "cbb_lo", "cbb_hi", "favorable_weeks"]].round(3).to_string(index=False))
