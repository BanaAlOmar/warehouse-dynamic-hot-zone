# Warehouse Dynamic Hot-Zone Identification — rerun and verification artifact

Replication artifact for forecast-driven warehouse re-slotting under a binding
relocation budget. It contains the portable experiment source, the compact
processed inputs, and the final result tables for the runs described in
[`Warehouse_Manuscript.md`](Warehouse_Manuscript.md).

## Directories

- `source/`: portable experiment source used for the reruns.
- `processed_inputs/`: compact derived arrays/tables needed to repeat policy evaluation without rebuilding the public raw datasets.
- `results/`: weekly results, exact-MIP diagnostics, sensitivity outputs, filtering/calibration metadata, and robust-inference tables.

## Fast rerun from bundled processed inputs

```bash
mkdir -p source/exp/out
cp processed_inputs/* source/exp/out/
cp results/calib_chosen.json results/retail2_gates.json \
   results/retail2_calib.json source/exp/out/
cd source
python exp/run_exact_actions.py
python exp/retail2_pass2.py confirm
python exp/retail2_open.py
python exp/run_routing_arms.py
python exp/run_sens.py
python exp/robust_inference.py
```

Install the pinned dependencies first (Python 3.12.13):

```bash
pip install -r requirements.txt
```

## Full rebuild from public raw inputs

Place `picks.csv`, `SKUs.csv`, and `online_retail_II.xlsx` in `source/data/`, then run:

```bash
cd source
python prepare_inputs.py
python exp/prep.py
python exp/retail2_gates.py
python exp/retail2_pass2.py calib
python exp/retail2_pass2.py confirm
python exp/run_exact_actions.py
python exp/retail2_open.py
python exp/run_routing_arms.py
python exp/run_sens.py
python exp/robust_inference.py
```

The raw Warehouse Science and Online Retail II files are public but are not duplicated here.

## Key result files

- `results/exact_actions_diagnostics.csv`: exact sparse-assignment status, gaps, dimensions, objective gains, and solve times.
- `results/exact_replay_comparison.csv`: weekly routed-distance sign of exact versus A1.
- `results/retail2_open_confirm.csv`: full-universe weekly replay including all 628 test-only SKUs.
- `results/open_assortment_symmetry_audit.csv`: per-week admission, eviction, membership, slot, and budget symmetry checks.
- `results/routing_arms.csv`: routing and FCFS batching sensitivity.
- `results/sens_ofat.csv`, `sens_pickers.csv`, `sens_factorial.csv`: final-solver layout and staffing sensitivity.
- `results/robust_inference.csv`: moving-block bootstrap and HAC intervals.
- `results/robust_four_week_blocks.csv`: four-week circular-block effects per comparison.
- `results/verification_summary.json`: machine-readable answers to the gap, scope, replay, open-assortment, and weekly-sign questions.

## Revision analyses (reviewer round 1)

The `source/exp/rev_*.py` scripts add the analyses requested in the first
review round. They reuse the archived pipeline (same layout, `ReslotProblem`,
`solve_a1`, `eval_week`) and write to `source/exp/out/revision/`; archived
copies are in `results/revision/`.

```bash
cd source
python exp/rev_baselines.py          # R1-1, R2-1, R2-6  (~10 min)
python exp/rev_budget_net.py         # R1-2, R2-4, R1-5, R2-3 (~40 min)
python exp/rev_search_controls.py    # R1-3, R2-5 (~2.5 h; exact LAP/MIP + GA)
python exp/rev_calibration_sens.py   # R1-6, R2-8 (~40 min)
python exp/rev_layout_scale.py       # R2-2 (~10 min)
python exp/rev_posthoc.py            # R1-7, R2-7, R1-5 (needs budget run first)
python inspect_locations.py          # R2-2 helper; needs raw picks (source/data)
```

New shared code: `exp/revision_common.py` (forecasters, weekly
reclassification, relocation-effort models, budget audit, DES decomposition),
`exp/inference.py` (block bootstrap and HAC helpers), `policies.class_based`
and `policies.random_storage`, `Layout.slot_distance`, a non-intrusive
`trace` argument on `solvers.solve_a1`, and `solvers.solve_exact_fullpool`
(certified optimum over A1's full candidate pool via Lagrangian bound + MIP).
Archived scripts and their outputs are unchanged; `solve_a1` with
`trace=None` is bit-identical to the archived runs (verified on weeks 13-21).

## Licence

Code under MIT (`LICENSE`). Derived data, result tables and report text under
CC BY 4.0 (`LICENSE-DATA`). Neither raw source dataset is redistributed; see
`LICENSE-DATA` for third-party attribution, including Online Retail II
(Chen, D., 2012, UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D).

## Citation

Manuscript under review. Citation metadata are in `CITATION.cff`, and
`.zenodo.json` pre-fills the Zenodo record. Enabling the GitHub-Zenodo
integration and publishing a GitHub release mints the DOI; add it to
`CITATION.cff`, this README and the manuscript's Data Availability statement.
