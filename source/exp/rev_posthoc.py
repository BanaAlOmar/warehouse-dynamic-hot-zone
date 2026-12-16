"""Revision post-hoc analyses from saved weekly outputs (no new optimisation).

R1-7  throughput time: per-staffing effects with intervals, plus a
      decomposition into service-time reduction and queueing amplification.
R1-5  interval for the archived exact-vs-A1 routed-travel comparison.
R2-7  Retail II open assortment: does the A1 effect weaken in weeks with more
      demand from previously unseen SKUs?
Inputs: exp/out/sens_pickers.csv, exact_replay_comparison.csv,
        retail2_open_confirm.csv, orders.parquet, lines.parquet
Outputs: revision/throughput_effects.csv, exact_archived_ci.csv,
         open_assortment_intensity.csv, open_assortment_intensity_terciles.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from revision_common import OUT, TEST, save
from core import PICK_TIME, WALK_SPEED
from inference import cbb_ci, diff_row, effect_row, hac_ci

ARCHIVE = OUT.parents[2] / "results"          # archived result tables


def src(name):
    """Prefer a fresh rerun in exp/out, fall back to the archived results/."""
    return OUT / name if (OUT / name).exists() else ARCHIVE / name

# ---------------- R1-7 throughput ----------------
sp = pd.read_csv(src("sens_pickers.csv"))
orders = pd.read_parquet(OUT / "orders.parquet")
span_h = {}
for w in TEST:
    t = orders.loc[orders["w"] == w, "t0"]
    span_h[w] = (t.max() - t.min()).total_seconds() / 3600
rows = []
for npk, g in sp.groupby("n_pickers"):
    a = g[g.policy == "A1"].set_index("week").loc[TEST]
    b = g[g.policy == "B1"].set_index("week").loc[TEST]
    # offered work per week (hours) = travel time + pick time
    work = lambda d: d["travel_total_km"] * 1000 / WALK_SPEED / 3600 + d["lines"] * PICK_TIME / 3600
    wa, wb = work(a), work(b)
    util_b = (wb / (npk * pd.Series(span_h))).mean()
    r = {"n_pickers": npk, "B1_utilisation_offered": util_b,
         "travel_share_of_service_B1": float((b["travel_total_km"] * 1000 / WALK_SPEED / 3600 / wb).mean())}
    for col, lab in [("travel_total_km", "travel"), ("tput_mean_min", "tput_mean"),
                     ("tput_p90_min", "tput_p90"), ("block_wait_total_h", "blocking")]:
        e = effect_row(lab, a[col].to_numpy(), b[col].to_numpy())
        r[f"{lab}_pct"], r[f"{lab}_lo"], r[f"{lab}_hi"] = e["mean_weekly_pct"], e["cbb_lo"], e["cbb_hi"]
        r[f"{lab}_fav_weeks"] = e["favorable_weeks"]
        r[f"{lab}_aggregate_pct"] = e["aggregate_pct"]
    e = effect_row("service", wa.to_numpy(), wb.to_numpy())
    r["service_time_pct"], r["service_lo"], r["service_hi"] = e["mean_weekly_pct"], e["cbb_lo"], e["cbb_hi"]
    r["queueing_amplification"] = r["tput_mean_pct"] / r["service_time_pct"]
    rows.append(r)
tp = pd.DataFrame(rows)
save(tp, "throughput_effects.csv")
print(tp.round(3).to_string(index=False))

# ---------------- R1-5 archived exact comparison ----------------
ex = pd.read_csv(src("exact_replay_comparison.csv"))
d = diff_row("exact_vs_a1_pct", ex["exact_vs_a1_pct"])
save(pd.DataFrame([d]), "exact_archived_ci.csv")
print(d)

# ---------------- R2-7 new-product intensity ----------------
op = pd.read_csv(src("retail2_open_confirm.csv"))
p = op.pivot(index="week", columns="policy", values="travel_total_km")
meta = op[op.policy == "B1_open"].set_index("week")
df = pd.DataFrame({
    "effect_vs_B1_pct": 100 * (p["A1_open"] / p["B1_open"] - 1),
    "effect_vs_reABC_pct": 100 * (p["A1_open"] / p["reABC_open"] - 1),
    "unseen_line_share_pct": 100 * meta["previously_unseen_lines"] / meta["lines"],
    "admissions": meta["mandatory_admissions"]})
save(df.reset_index(), "open_assortment_intensity.csv")
summ = []
for col in ["effect_vs_B1_pct", "effect_vs_reABC_pct"]:
    rho, pv = spearmanr(df["unseen_line_share_pct"], df[col])
    slope = np.polyfit(df["unseen_line_share_pct"], df[col], 1)[0]
    df["tercile"] = pd.qcut(df["unseen_line_share_pct"], 3, labels=["low", "mid", "high"])
    for t, g in df.groupby("tercile", observed=True):
        m, lo, hi = cbb_ci(g[col].to_numpy(), 4)
        summ.append({"effect": col, "tercile": t, "n_weeks": len(g),
                     "unseen_share_range": f"{g['unseen_line_share_pct'].min():.1f}-{g['unseen_line_share_pct'].max():.1f}",
                     "mean_effect_pct": m, "cbb_lo": lo, "cbb_hi": hi,
                     "favorable_weeks": int((g[col] < 0).sum()),
                     "spearman_rho_all_weeks": rho, "spearman_p": pv,
                     "slope_pp_per_pp_unseen": slope})
summ = pd.DataFrame(summ)
save(summ, "open_assortment_intensity_terciles.csv")
print(summ.round(3).to_string(index=False))

# ---------------- R1-7 DES decomposition (recomputes A1 states, ~1 min) ----------------
from revision_common import Layout, P, a1_step, des_components, load
D = load()
lay = Layout()
init = P.b1_abc(D["X"][:12].sum(0), lay)
step = a1_step(D["F"], lay, D["B"])
states, a = {}, init.copy()
for w in TEST:
    a = step(a, w); states[w] = a.copy()
rows = []
for npk in (5, 15, 25, 40, 50):
    for w in TEST:
        for pol, asg in (("B1", init), ("A1", states[w])):
            c = des_components(lay, asg, D, w, n_pickers=npk)
            rows.append({"n_pickers": npk, "week": w, "policy": pol, **c})
dc = pd.DataFrame(rows)
save(dc, "throughput_decomposition_weekly.csv")
out = []
for npk, g in dc.groupby("n_pickers"):
    a = g[g.policy == "A1"].set_index("week").loc[TEST]
    b = g[g.policy == "B1"].set_index("week").loc[TEST]
    r = {"n_pickers": npk,
         "in_shift_utilisation_B1": float((b["work_h"] / (npk * b["active_hours"])).mean())}
    for col in ["service_min", "queue_min", "blocking_min", "tput_min"]:
        r[f"B1_{col}"] = b[col].mean()
        r[f"A1_{col}"] = a[col].mean()
        e = effect_row(col, a[col].to_numpy(), b[col].to_numpy())
        r[f"{col}_pct"], r[f"{col}_lo"], r[f"{col}_hi"] = e["mean_weekly_pct"], e["cbb_lo"], e["cbb_hi"]
        r[f"{col}_aggregate_pct"] = e["aggregate_pct"]
    out.append(r)
out = pd.DataFrame(out)
save(out, "throughput_decomposition.csv")
print(out[["n_pickers", "in_shift_utilisation_B1", "B1_service_min", "B1_queue_min",
           "B1_blocking_min", "B1_tput_min", "service_min_pct", "queue_min_pct",
           "blocking_min_pct", "tput_min_pct", "tput_min_lo", "tput_min_hi",
           "tput_min_aggregate_pct"]].round(2).to_string(index=False))

# ---------------- R1-2 / R2-4: conservative net saving per PHYSICAL transfer ----------------
bw_path = OUT / "revision" / "budget_weekly.csv"
if bw_path.exists():
    bw = pd.read_csv(bw_path)
    rows = []
    for label, g in bw[bw.budget != "0"].groupby("budget", sort=False):
        g = g.set_index("week").loc[TEST]
        net_t = g["gross_saving_km"] - g["kappa_m"] * g["physical_transfers"] / 1000
        d = diff_row("net_saving_kappa_per_transfer_km", net_t.to_numpy())
        rows.append({"budget": label, "mean_relocated_skus": g["moves"].mean(),
                     "mean_physical_transfers": g["physical_transfers"].mean(),
                     "net_per_transfer_km": d["mean"], "lo": d["cbb_lo"], "hi": d["cbb_hi"],
                     "net_per_transfer_hours": d["mean"] / 3.6,
                     "weeks_positive": int((net_t > 0).sum())})
    save(pd.DataFrame(rows), "budget_net_per_transfer.csv")
    print(pd.DataFrame(rows).round(2).to_string(index=False))
