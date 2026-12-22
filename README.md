# CAST-Net reproduction guide

This repository reproduces every simulated table in the manuscript. All
commands run from this directory; results are written to `../results/` and
datasets to `../data/` (relative to `code/`).

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `matplotlib`, `torch` (CPU works; GPU used automatically if present)

```bash
pip install numpy pandas matplotlib torch
```

## Pipeline

Run the steps in order. Each is idempotent and later steps reuse saved
artifacts, so individual phases can be re-run without repeating earlier ones.

```bash
# 1. Generate the SignalGrid-4x4 benchmark (episodes, adjacency, splits)
python gen_dataset.py
#    -> ../data/episodes.pkl, ../data/adj.npy
#    -> prints per-regime operating-point stats (rho / jam% / spill% / entryq)
#       = manuscript tab:regimes

# 2. Train and evaluate all models (5 seeds) and all aux experiments
python run_experiments.py all
#    phases can also be run individually:
#    python run_experiments.py main       -> ../results/main.json     (+ model_*.pt, pred_*.npz)
#    python run_experiments.py ablation   -> ../results/ablation.json
#    python run_experiments.py robust     -> ../results/robust.json
#    python run_experiments.py transfer   -> ../results/transfer.json (+ transfer_windows.npz)
#    python run_experiments.py agg5       -> ../results/agg5.json

# 3. Regenerate figures and print the LaTeX table bodies
python make_figs.py
#    -> ../figs/*.pdf
#    -> prints LaTeX rows for tab:main, tab:params, tab:ablation to stdout

# 4. (optional) Export every artifact to long-format CSVs
python to_csv.py
#    -> ../results/csv_exports/, ../data/csv_exports/
```

## Manuscript table -> source

| Manuscript table | Produced by / source file |
|---|---|
| `tab:regimes` (operating points) | `gen_dataset.py` stdout summary |
| `tab:main` (main comparison) | `main.json`; LaTeX rows printed by `make_figs.py` (`table_main`); `table_main.csv` |
| `tab:seeds` (5-seed mean +/- s.d.) | per-seed entries of `main.json` / `pred_*.npz` |
| `tab:dm` (Diebold-Mariano) | computed from `pred_*.npz` prediction arrays |
| `tab:ablation` (component ablation) | `ablation.json`; LaTeX rows via `make_figs.py` (`table_ablation`) |
| `tab:robust` (corrupted-input robustness) | `robust.json` |
| `tab:agg` (aggregation sensitivity) | `agg5.json` |
| `tab:params` (parameter counts, train time) | `make_figs.py` (`table_params`); `model_*.pt` |
| `tab:planfed` / transfer | `transfer.json`, `transfer_windows.npz` |
| linkwise / phase-transition tables | `table_linkwise.csv`, `table_phasetrans.csv` |
| `tab:field` (Bidhannagar field study) | **not reproducible** - raw field counts are not public; see the availability statement in the manuscript |

## Smoke tests

Quick sanity checks (no training):

```bash
python smoke_sim.py        # simulator invariants
python smoke_train.py      # data pipeline + one train step
python smoke_baselines.py  # baseline forward passes
```

## Notes

- `run_all.log` records a full pipeline run; console output includes per-seed
  metrics identical to those stored in the JSON files.
- See `../results/PLOTTING_GUIDE.md` for the CSV -> figure mapping.
