"""Revision R2-2: sensitivity to the number of storage locations.

The source data list 16,326 distinct location codes but provide no
coordinates, so the primary replay uses a 3,440-slot geometry sized to the
3,240 SKUs with demand (94% utilisation).  Here the same A1 decisions and
fitted baseline are replayed on progressively larger layouts, up to one with
about as many slots as there are location codes, keeping the slot pitch,
aisle pitch, block structure and depot rule of the base geometry.
Two ways of adding capacity are tested: more aisles (aisle length fixed) and
longer aisles (aisle count fixed).
Output: revision/layout_scale_weekly.csv, layout_scale_effects.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from revision_common import Layout, P, TEST, a1_step, load, run_traj, save
from inference import effect_row

D = load()
X, F, B = D["X"], D["F"], D["B"]
n_sku = X.shape[1]
CONFIGS = [
    ("base_20x43", dict(n_aisles=20, slots_per_side_block=43)),
    ("aisles_24x43", dict(n_aisles=24, slots_per_side_block=43)),
    ("aisles_30x43", dict(n_aisles=30, slots_per_side_block=43)),
    ("aisles_48x43", dict(n_aisles=48, slots_per_side_block=43)),
    ("aisles_95x43", dict(n_aisles=95, slots_per_side_block=43)),
    ("long_20x86", dict(n_aisles=20, slots_per_side_block=86)),
    ("long_20x204", dict(n_aisles=20, slots_per_side_block=204)),
]
frames, eff = [], []
for tag, kw in CONFIGS:
    lay = Layout(**kw)
    init = P.b1_abc(X[:12].sum(0), lay)
    b1 = run_traj("B1", lay, D, TEST, init, lambda a, w: a, do_des=False)
    a1 = run_traj("A1", lay, D, TEST, init, a1_step(F, lay, B), do_des=False)
    for df in (b1, a1):
        df["layout"], df["n_slots"] = tag, lay.n_slots
        df["utilisation"] = n_sku / lay.n_slots
    frames += [b1, a1]
    eff.append(effect_row(f"A1 vs B1 [{tag}]", a1["travel_total_km"].to_numpy(),
                          b1["travel_total_km"].to_numpy(), layout=tag,
                          n_slots=lay.n_slots, utilisation=n_sku / lay.n_slots,
                          B1_mean_km=b1["travel_total_km"].mean(),
                          mean_moves=a1["moves"].mean(),
                          n_empty_slots=lay.n_slots - n_sku))
    print(tag, lay.n_slots, round(eff[-1]["mean_weekly_pct"], 3), flush=True)
save(pd.concat(frames, ignore_index=True), "layout_scale_weekly.csv")
save(pd.DataFrame(eff), "layout_scale_effects.csv")
print(pd.DataFrame(eff)[["layout", "n_slots", "utilisation", "B1_mean_km", "mean_weekly_pct",
                         "cbb_lo", "cbb_hi", "favorable_weeks"]].round(3).to_string(index=False))
