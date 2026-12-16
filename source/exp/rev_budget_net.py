"""Revision R1-2 / R2-4 / R1-5 / R2-3: budget sweep, net savings, budget audit.

For each weekly budget B (and an unconstrained run) the deployed A1 trajectory
is replayed on held-out weeks 13-21.  For every week we record routed travel,
the greedy operation trace and four relocation-effort models
(revision_common.relocation_costs).  Net saving = routed-travel saving vs the
fitted baseline minus relocation effort, both in travel-equivalent km.
Intervals: circular block bootstrap (b = 4) and Newey-West HAC.
Outputs: revision/budget_weekly.csv, budget_summary.csv, budget_audit.csv,
         budget_pairwise_vs_B100.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from revision_common import (Layout, P, ReslotProblem, TEST, WALK_SPEED, load,
                             relocation_costs, save, solve_a1, trace_audit)
from runner import eval_week
from inference import diff_row, effect_row

D = load()
X, F = D["X"], D["F"]
lay = Layout()
init = P.b1_abc(X[:12].sum(0), lay)
UNCONSTRAINED = 10 ** 6
BUDGETS = [0, 25, 50, 100, 150, 200, 300, UNCONSTRAINED]

rows, audit = [], []
for B in BUDGETS:
    label = "unconstrained" if B == UNCONSTRAINED else str(B)
    assign = init.copy()
    for w in TEST:
        trace = []
        if B == 0:
            new = assign.copy()
        else:
            prob = ReslotProblem(assign, F[w - 1], lay, B, 0.0, 0.1, K=1600)
            new = solve_a1(prob, trace=trace)
        reloc = relocation_costs(lay, assign, new, D["unit_vol"])
        aud = trace_audit(trace, assign, new)
        assign = new
        m = eval_week(lay, assign, D["lines"], D["orders"], w, do_des=True)
        m.update(budget=label, budget_value=B, moves=int(reloc["relocated_skus"]),
                 **reloc)
        rows.append(m)
        audit.append({"budget": label, "week": w, **aud,
                      "physical_transfers": reloc["physical_transfers"],
                      "n_cycles": reloc["n_cycles"], "n_chains": reloc["n_chains"],
                      "max_cycle_len": reloc["max_cycle_len"],
                      "max_chain_len": reloc["max_chain_len"],
                      "iteration_cap_hit": len(trace) >= 2000})
    print(label, np.mean([r["travel_total_km"] for r in rows[-len(TEST):]]),
          np.mean([r["moves"] for r in rows[-len(TEST):]]), flush=True)

wk = pd.DataFrame(rows)
b1 = wk[wk.budget == "0"].set_index("week")["travel_total_km"]
wk["gross_saving_km"] = wk["week"].map(b1) - wk["travel_total_km"]
for mdl in ["kappa", "dedicated", "chained", "volume"]:
    wk[f"net_saving_{mdl}_km"] = wk["gross_saving_km"] - wk[f"reloc_{mdl}_m"] / 1000
save(wk, "budget_weekly.csv")
save(pd.DataFrame(audit), "budget_audit.csv")

to_h = 1000 / 3600 / WALK_SPEED          # km of walking -> hours
summ = []
b1_tput = wk[wk.budget == "0"].set_index("week")
for label, g in wk[wk.budget != "0"].groupby("budget", sort=False):
    g = g.set_index("week").loc[TEST]
    e = effect_row(f"A1(B={label}) vs B1", g["travel_total_km"], b1.loc[TEST])
    row = {"budget": label, "mean_relocated_skus": g["moves"].mean(),
           "mean_physical_transfers": g["physical_transfers"].mean(),
           "effect_mean_weekly_pct": e["mean_weekly_pct"],
           "effect_cbb_lo": e["cbb_lo"], "effect_cbb_hi": e["cbb_hi"],
           "favorable_weeks": e["favorable_weeks"]}
    for q in ["gross_saving_km"] + [f"net_saving_{m}_km" for m in
                                     ["kappa", "dedicated", "chained", "volume"]]:
        d = diff_row(q, g[q])
        row[q] = d["mean"]
        row[f"{q}_lo"], row[f"{q}_hi"] = d["cbb_lo"], d["cbb_hi"]
        row[f"{q}_hours"] = d["mean"] * to_h
        row[f"{q}_weeks_positive"] = int((g[q] > 0).sum())
    for col in ["tput_mean_min", "tput_p90_min"]:
        e2 = effect_row(col, g[col], b1_tput.loc[TEST, col])
        row[f"{col}_pct"], row[f"{col}_lo"], row[f"{col}_hi"] = (
            e2["mean_weekly_pct"], e2["cbb_lo"], e2["cbb_hi"])
    summ.append(row)
summ = pd.DataFrame(summ)

# paired differences between budgets (is B=100 distinguishable from others?)
ref = wk[wk.budget == "100"].set_index("week")
pair = []
for label, g in wk[(wk.budget != "100") & (wk.budget != "0")].groupby("budget", sort=False):
    g = g.set_index("week").loc[TEST]
    e = effect_row(f"A1(B={label}) vs A1(B=100)", g["travel_total_km"],
                   ref.loc[TEST, "travel_total_km"])
    dn = diff_row("net_kappa_diff_km",
                  g["net_saving_kappa_km"] - ref.loc[TEST, "net_saving_kappa_km"])
    pair.append({"comparison": e["comparison"], "routed_pct": e["mean_weekly_pct"],
                 "routed_lo": e["cbb_lo"], "routed_hi": e["cbb_hi"],
                 "weeks_lower_than_B100": e["favorable_weeks"],
                 "net_kappa_diff_km": dn["mean"], "net_kappa_diff_lo": dn["cbb_lo"],
                 "net_kappa_diff_hi": dn["cbb_hi"]})
save(summ, "budget_summary.csv")
save(pd.DataFrame(pair), "budget_pairwise_vs_B100.csv")
pd.set_option("display.width", 250)
print(summ[["budget", "mean_relocated_skus", "effect_mean_weekly_pct", "effect_cbb_lo",
            "effect_cbb_hi", "gross_saving_km", "net_saving_kappa_km",
            "net_saving_kappa_km_lo", "net_saving_kappa_km_hi",
            "net_saving_dedicated_km", "net_saving_chained_km"]].round(2).to_string(index=False))
print(pd.DataFrame(pair).round(3).to_string(index=False))
print(pd.DataFrame(audit).groupby("budget", sort=False).mean(numeric_only=True).round(1).to_string())
