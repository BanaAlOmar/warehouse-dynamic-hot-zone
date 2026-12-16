"""Revision R1-6 / R2-8: training calibration (Algorithm 1) and parameter sensitivity.

Part A, training data only (weeks 1-12):
  A1  forecaster selection by MASE (prep.py rule, validation weeks 5-8) AND by an
      operational criterion: routed travel of A1 (B = 100) on training weeks 7-12.
  A2  relocation-budget curve on training weeks 7-12 and the selected budget
      B*(kappa) of Eq. (14) for handling times h in {30, 60, 90, 120, 180} s.
  Two designs: 'insample' (initial layout fitted on weeks 1-12, as in the
  archived Retail II calibration code) and 'holdout' (initial layout fitted on
  weeks 1-6, replay on weeks 7-12).
Part B, held-out weeks 13-21 (sensitivity only; nothing is re-selected):
  B1  forecasters: naive, MA(4), ES(alpha) grid, TSB, perfect foresight
  B2  pool/neighbourhood sizes, one factor at a time around the deployed values
      K = 1600 (ReslotProblem pool), LEV = 1600, TOPK = 200 (H), EMPTY = 400 (U)
Outputs: revision/calib_forecast.csv, calib_budget_curve.csv, calib_Bstar_kappa.csv,
         sens_forecast_test.csv, sens_pool_test.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from revision_common import (Layout, P, ReslotProblem, TEST, fc_es, fc_ma, fc_naive,
                             fc_tsb, load, mase, run_traj, save, solve_a1)
from inference import effect_row

D = load()
X = D["X"].astype(float)
lay = Layout()
CAL_WEEKS = list(range(7, 13))
FORECASTERS = {"naive": fc_naive(X), "ma4": fc_ma(X, 4),
               **{f"es_{a}": fc_es(X, a) for a in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)},
               "tsb": fc_tsb(X), "perfect": X.copy()}
INITS = {"insample": P.b1_abc(X[:12].sum(0), lay),
         "holdout": P.b1_abc(X[:6].sum(0), lay)}


def a1(F, B=100):
    def step(prev, w):
        if B == 0:
            return prev.copy()
        return solve_a1(ReslotProblem(prev, F[w - 1], lay, B, 0.0, 0.1, K=1600))
    return step


def mean_travel(df):
    return float(df["travel_total_km"].mean())


# ---------------- A1: forecaster selection ----------------
rows = []
val = slice(4, 8)
for name, F in FORECASTERS.items():
    r = {"forecaster": name,
         "mase_val_w5_8": mase(X[val], F[val], X[:8]) if name != "perfect" else 0.0}
    for design, init in INITS.items():
        df = run_traj(name, lay, D, CAL_WEEKS, init, a1(F), do_des=False)
        r[f"train_travel_km_{design}"] = mean_travel(df)
    rows.append(r)
    print(r, flush=True)
fc = pd.DataFrame(rows)
for design in INITS:
    fc[f"rank_operational_{design}"] = fc[f"train_travel_km_{design}"].rank()
fc["rank_mase"] = fc["mase_val_w5_8"].rank()
save(fc, "calib_forecast.csv")

# ---------------- A2: budget curve and B*(kappa) ----------------
F0 = FORECASTERS["es_0.5"]
BGRID = [0, 25, 50, 100, 150, 200, 300, 400]
curve = []
for design, init in INITS.items():
    for B in BGRID:
        df = run_traj(f"B{B}", lay, D, CAL_WEEKS, init, a1(F0, B), do_des=False)
        curve.append({"design": design, "B": B, "train_travel_km": mean_travel(df),
                      "mean_moves": float(df["moves"].mean())})
        print(curve[-1], flush=True)
curve = pd.DataFrame(curve)
curve["marginal_m_per_unit"] = np.nan
for design, g in curve.groupby("design"):
    t, b = g["train_travel_km"].to_numpy(), g["B"].to_numpy()
    marg = np.r_[np.nan, -np.diff(t) * 1000 / np.diff(b)]
    curve.loc[g.index, "marginal_m_per_unit"] = marg
save(curve, "calib_budget_curve.csv")

median_c = float(np.median(lay.slot_depot))
bstar = []
for h in (30, 60, 90, 120, 180):
    kappa = 2 * median_c + 1.0 * h
    for design, g in curve.groupby("design"):
        ok = g[(g["B"] > 0) & (g["marginal_m_per_unit"] >= kappa)]
        bstar.append({"handling_s": h, "kappa_m": kappa, "design": design,
                      "B_star": int(ok["B"].max()) if len(ok) else 0})
save(pd.DataFrame(bstar), "calib_Bstar_kappa.csv")
print(pd.DataFrame(bstar).to_string(index=False), flush=True)

# ---------------- B: held-out sensitivity ----------------
init = INITS["insample"]
b1 = run_traj("B1", lay, D, TEST, init, lambda a, w: a, do_des=False)["travel_total_km"].to_numpy()
rows = []
for name, F in FORECASTERS.items():
    df = run_traj(name, lay, D, TEST, init, a1(F), do_des=False)
    rows.append(effect_row(f"A1[{name}] vs B1", df["travel_total_km"].to_numpy(), b1,
                           forecaster=name))
    print(rows[-1]["comparison"], round(rows[-1]["mean_weekly_pct"], 3), flush=True)
save(pd.DataFrame(rows), "sens_forecast_test.csv")

BASE = dict(K=1600, LEV=1600, TOPK=200, EMPTY=400)
GRID = {"K": [400, 800, 1200, 2400], "LEV": [400, 800, 2400],
        "TOPK": [50, 100, 400], "EMPTY": [100, 200, 800]}
rows = []
configs = [("base", BASE)] + [(f"{k}={v}", {**BASE, k: v}) for k, vs in GRID.items() for v in vs]
for label, cfg in configs:
    def step(prev, w, cfg=cfg):
        prob = ReslotProblem(prev, F0[w - 1], lay, 100, 0.0, 0.1, K=cfg["K"])
        return solve_a1(prob, LEV=cfg["LEV"], TOPK=cfg["TOPK"], EMPTY=cfg["EMPTY"])
    df = run_traj(label, lay, D, TEST, init, step, do_des=False)
    rows.append(effect_row(f"A1[{label}] vs B1", df["travel_total_km"].to_numpy(), b1,
                           config=label, **cfg, mean_moves=float(df["moves"].mean())))
    print(label, round(rows[-1]["mean_weekly_pct"], 3), flush=True)
save(pd.DataFrame(rows), "sens_pool_test.csv")
