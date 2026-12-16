"""Revision R1-1 / R2-1 / R2-6: family of reference policies on the primary test window.

References (all static, fitted on training weeks 1-12 unless stated):
  B1_fitted_turnover   full-turnover storage by training pick lines (manuscript B1)
  CB_class_calibrated  class-based ABC storage, random placement within zones;
                       zone sizes calibrated on training data (membership fitted on
                       weeks 1-8, zone sizes chosen by routed travel on weeks 9-12,
                       then membership refitted on weeks 1-12)
  COI_volume           cube-per-order index (unit volume / training pick lines)
  RND_random           uniform random storage (validity check)
Dynamic policies (start from B1 unless stated, B = 100):
  A1_forecast          deployed forecast-driven policy (ES forecast)
  A1_naive             same mechanism, previous-week demand as forecast
  A1_perfect           same mechanism, realized demand of the week (perfect foresight)
  RECLASS_weekly       budgeted weekly reclassification (leak-free trailing 12 weeks)
  A1_from_CB           A1 started from the calibrated class-based layout
Outputs: revision/baselines_weekly.csv, baselines_effects.csv, baselines_rho.csv,
         baselines_prop3.csv, class_based_calibration.csv, baseline_seed_spread.csv
"""
import itertools
import numpy as np
import pandas as pd

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from revision_common import (Layout, P, TEST, a1_step, load, reclass_step,
                             run_traj, save)
from inference import effect_row, cbb_ci
from runner import eval_week

D = load()
X, F, B = D["X"], D["F"], D["B"]
lay = Layout()
n = X.shape[1]
vel12 = X[:12].sum(0)

# ---------------- class-based zone calibration (training only) ----------------
vel8 = X[:8].sum(0)
grid = []
for a, b in itertools.product([0.05, 0.10, 0.15, 0.20, 0.30],
                              [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]):
    if b <= a + 0.05:
        continue
    tr = []
    for seed in range(3):
        asg = P.class_based(vel8, lay, a, b, seed)
        tr.append(np.mean([eval_week(lay, asg, D["lines"], D["orders"], w,
                                     do_des=False)["travel_total_km"] for w in (9, 10, 11, 12)]))
    grid.append({"a_frac": a, "b_frac_cum": b, "train_travel_km": float(np.mean(tr))})
    print(grid[-1], flush=True)
grid = pd.DataFrame(grid).sort_values("train_travel_km")
save(grid, "class_based_calibration.csv")
A_FRAC, B_FRAC = float(grid.iloc[0]["a_frac"]), float(grid.iloc[0]["b_frac_cum"])
print("calibrated zones:", A_FRAC, B_FRAC, flush=True)

refs = {
    "B1_fitted_turnover": P.b1_abc(vel12, lay),
    "CB_class_calibrated": P.class_based(vel12, lay, A_FRAC, B_FRAC, seed=0),
    "COI_volume": P.b2_coi(vel12, D["unit_vol"], lay),
    "RND_random": P.random_storage(n, lay, seed=0),
}
static = lambda asg: (lambda prev, w: asg)

frames = []
for name, asg in refs.items():
    frames.append(run_traj(name, lay, D, TEST, asg, static(asg)))
    print(name, frames[-1].travel_total_km.mean(), flush=True)
init = refs["B1_fitted_turnover"]
dyn = {
    "A1_forecast": (init, a1_step(F, lay, B)),
    "A1_naive": (init, a1_step(np.vstack([X[0:1], X[:-1]]).astype(float), lay, B)),
    "A1_perfect": (init, a1_step(X.astype(float), lay, B)),
    "RECLASS_weekly": (init, reclass_step(X, F, lay, B)),
    "A1_from_CB": (refs["CB_class_calibrated"], a1_step(F, lay, B)),
}
for name, (start, step) in dyn.items():
    frames.append(run_traj(name, lay, D, TEST, start, step))
    print(name, frames[-1].travel_total_km.mean(), flush=True)
weekly = pd.concat(frames, ignore_index=True)
weekly["cb_a_frac"], weekly["cb_b_frac_cum"] = A_FRAC, B_FRAC
save(weekly, "baselines_weekly.csv")

p = weekly.pivot(index="week", columns="policy", values="travel_total_km")

# ---------------- effects of each treatment against each reference ----------------
rows = []
for ref in refs:
    for treat in ["A1_forecast", "A1_naive", "A1_perfect", "RECLASS_weekly"]:
        rows.append(effect_row(f"{treat} vs {ref}", p[treat], p[ref],
                               treatment=treat, reference=ref))
rows.append(effect_row("A1_forecast vs RECLASS_weekly", p["A1_forecast"],
                       p["RECLASS_weekly"], treatment="A1_forecast",
                       reference="RECLASS_weekly"))
rows.append(effect_row("A1_from_CB vs CB_class_calibrated", p["A1_from_CB"],
                       p["CB_class_calibrated"], treatment="A1_from_CB",
                       reference="CB_class_calibrated"))
eff = pd.DataFrame(rows)
save(eff, "baselines_effects.csv")

# ---------------- reference ratios and Proposition 3 check ----------------
rho = []
for ref in refs:
    r = p[ref].sum() / p["B1_fitted_turnover"].sum()
    e = eff[(eff.treatment == "A1_forecast") & (eff.reference == ref)].iloc[0]
    e_b1 = eff[(eff.treatment == "A1_forecast") &
               (eff.reference == "B1_fitted_turnover")].iloc[0]["aggregate_pct"]
    # Prop. 3 with Q = B1 and R = ref:  1 + E(P,R)/100 = rho_{B1,R} (1 + E(P,B1)/100)
    pred = 100 * ((1 + e_b1 / 100) / r - 1)
    rho.append({"reference": ref, "travel_ratio_ref_over_B1": r,
                "rho_B1_over_ref": 1 / r, "mean_ref_km_week": p[ref].mean(),
                "A1_aggregate_pct": e["aggregate_pct"],
                "A1_prop3_predicted_pct": pred,
                "A1_mean_weekly_pct": e["mean_weekly_pct"],
                "fold_vs_B1_effect": e["mean_weekly_pct"] /
                eff[(eff.treatment == "A1_forecast") &
                    (eff.reference == "B1_fitted_turnover")].iloc[0]["mean_weekly_pct"]})
save(pd.DataFrame(rho), "baselines_rho.csv")

# ---------------- R2-1: distinguishability of two methods under each reference ----
prop = []
for a, b in [("A1_forecast", "A1_perfect"), ("A1_forecast", "RECLASS_weekly"),
             ("A1_naive", "A1_forecast")]:
    for ref in refs:
        da = 100 * (p[a] / p[ref] - 1)
        db = 100 * (p[b] / p[ref] - 1)
        diff = (da - db).to_numpy()
        m, lo, hi = cbb_ci(diff, 4)
        boot_se = (hi - lo) / (2 * 1.96)
        prop.append({"pair": f"{a} minus {b}", "reference": ref,
                     "gap_pp": m, "cbb_lo": lo, "cbb_hi": hi,
                     "standardized_gap": m / boot_se if boot_se > 0 else np.nan,
                     "gap_relative_to_A1_effect_pct": 100 * abs(m) / abs(da.mean()),
                     "same_sign_weeks": int((np.sign(diff) == np.sign(m)).sum())})
save(pd.DataFrame(prop), "baselines_prop3.csv")

# ---------------- seed spread for the randomized references ----------------
spread = []
for seed in range(10):
    for name, asg in [("CB_class_calibrated", P.class_based(vel12, lay, A_FRAC, B_FRAC, seed)),
                      ("RND_random", P.random_storage(n, lay, seed))]:
        tr = np.array([eval_week(lay, asg, D["lines"], D["orders"], w, do_des=False)["travel_total_km"]
                       for w in TEST])
        e = 100 * (p["A1_forecast"].to_numpy() / tr - 1)
        spread.append({"reference": name, "seed": seed, "mean_ref_km": tr.mean(),
                       "A1_mean_weekly_pct": e.mean()})
save(pd.DataFrame(spread), "baseline_seed_spread.csv")
print(pd.DataFrame(rho).round(3).to_string(index=False))
print(eff[["comparison", "mean_weekly_pct", "cbb_lo", "cbb_hi", "favorable_weeks"]].round(3).to_string(index=False))
