"""Revision R2-2 helper: describe the structure of the raw location codes.

The manuscript replays a modelled 3,440-slot geometry because the public
Warehouse Science file has location CODES but no coordinates.  This script
summarises those codes so the authors can state precisely how 16,326 codes
relate to the modelled slots, and test whether a measured geometry can be
recovered (e.g. if codes encode zone-aisle-bay-level).

Requires source/data/picks_clean.parquet (created by prepare_inputs.py).
Writes source/exp/out/revision/location_codes_*.csv/json.  Read-only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "picks_clean.parquet"
OUT = ROOT / "exp" / "out" / "revision"
OUT.mkdir(parents=True, exist_ok=True)


def shape(code: str) -> str:
    """Character-class pattern: letters -> A, digits -> 9, others kept."""
    return re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "A", str(code)))


def main() -> None:
    cols = ["SKU", "FROM_LOC", "TO_LOC", "ORDER_TYPE", "DT_START"]
    df = pd.read_parquet(DATA, columns=cols)
    cust = df[df["ORDER_TYPE"] != "internal move"]
    moves = df[df["ORDER_TYPE"] == "internal move"]
    summary = {
        "rows": int(len(df)),
        "customer_rows": int(len(cust)),
        "internal_move_rows": int(len(moves)),
        "distinct_from_loc_all": int(df["FROM_LOC"].nunique()),
        "distinct_from_loc_customer": int(cust["FROM_LOC"].nunique()),
        "distinct_to_loc_internal_moves": int(moves["TO_LOC"].nunique()),
        "distinct_skus_customer": int(cust["SKU"].nunique()),
        "mean_pick_locations_per_sku": float(cust.groupby("SKU")["FROM_LOC"].nunique().mean()),
        "share_skus_single_pick_location": float(
            (cust.groupby("SKU")["FROM_LOC"].nunique() == 1).mean()),
        "mean_skus_per_location": float(cust.groupby("FROM_LOC")["SKU"].nunique().mean()),
    }
    pats = cust["FROM_LOC"].astype(str).map(shape).value_counts()
    pats.rename("customer_rows").to_frame().head(50).to_csv(OUT / "location_codes_patterns.csv")
    # split the dominant pattern into alphanumeric segments and count levels
    seg = cust["FROM_LOC"].astype(str).str.findall(r"[A-Za-z]+|[0-9]+")
    nseg = seg.map(len)
    dominant = int(nseg.mode().iloc[0])
    parts = pd.DataFrame(seg[nseg == dominant].tolist())
    levels = {f"segment_{i}": {"distinct": int(parts[i].nunique()),
                               "examples": parts[i].value_counts().head(8).index.tolist()}
              for i in parts.columns}
    summary["dominant_segment_count"] = dominant
    summary["segments"] = levels
    (OUT / "location_codes_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
