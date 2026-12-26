# MinPI experiments

Run commands from the repository root with Python 3.11 or later. Follow the [reproduction instructions](../README.md#reproduce-the-results) for a clean checkout. The command `python -m experiment --help` lists the available steps. The script form `python experiment/run.py` accepts the same arguments.

## Code guide

| Location | Purpose |
| --- | --- |
| [run.py](run.py) | Run one step or the full pipeline |
| [paths.py](paths.py) | Resolve input and output paths from the repository root |
| [benchmarks/prepare_data.py](benchmarks/prepare_data.py) | Acquire missing CSVs and verify their SHA-256 digests |
| [algorithms/](algorithms/) | Solve regret problems and compute conditional power indices |
| [benchmarks/](benchmarks/) | Load datasets, split cohorts, group features and fit predictors |
| [fit_subsets.py](fit_subsets.py) | Score all 256 subsets of eight feature groups for Linear, CART and LightGBM |
| [evaluate_rules.py](evaluate_rules.py) | Freeze validation decisions and evaluate joint deletion and advance nomination |
| [simulations.py](simulations.py) | Run paired linear and nonlinear substitution experiments |
| [baselines/](baselines/) | Implement and compare SBE, grouped permutation importance and ShapG |
| [reports/](reports/) | Compute [paired ablations](reports/ablation.py), check [transfer bounds](reports/transfer_bounds.py), compare [proxy correlations](reports/proxy_strength.py) and generate [tables and figures](reports/summary.py) |
| [tests/](tests/) | Check the solvers, benchmark protocol, cache and packaging |

## Inputs

Run [`python download_data.py`](../download_data.py) or `python -m experiment prepare-data` from the repository root. Use `python download_data.py --list` to review the providers and their terms before downloading. The script fetches five datasets from UCI and one from ULB on Kaggle. Four come from statsmodels and four from scikit-learn. All data stays local.

If you already have authorized copies, place the original provider files in `data/downloads/` under the names below. The script uses these files before contacting a provider, preserves your originals and checks the processed CSVs before saving them.

| Source | Original files in `data/downloads/` |
| --- | --- |
| [UCI](https://archive.ics.uci.edu/) | `abalone.zip`, `spambase.zip`, `madelon.zip`, `gisette.zip` |
| [UCI ISOLET CSV](https://archive.ics.uci.edu/static/public/54/data.csv) | `isolet.csv` (rename the official `data.csv`) |
| [ULB on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | `creditcardfraud.zip` |

The following processed files can be reused offline. Keep them out of commits and shared archives.

| Location | Files |
| --- | --- |
| `data/raw/` | `abalone.csv`, `credit_card_fraud.csv`, `gisette.csv`, `isolet.csv`, `madelon.csv`, `spambase.csv` |
| `data/statsmodels/datasets/<name>/<name>.csv` | One file for each of `anes96`, `fair`, `randhie` and `star98` |

The [configuration files](../configs/) and [benchmark protocol](benchmarks/protocol.py) specify the expected input hashes. Run `python -m experiment check` to validate the data. The full pipeline also requires the external baseline libraries, including `shapG` and `loguru`.

## Pipeline

Each command below takes the form `python -m experiment COMMAND`. Paths in the last column are relative to the local `result/` directory. Git ignores that directory.

| Command | Action | Output |
| --- | --- | --- |
| `smoke --workers 2` | Test one fold on three tasks and six simulation seeds | `smoke/` |
| `audit --workers 4` | Check the empty and full panels | `subset_scores/quick_health_check.csv` |
| `fit --workers 8` | Fit the benchmark subsets | `subset_scores/validation/`, `subset_scores/external/` |
| `evaluate` | Lock validation choices, then score held-out panels | `rule_evaluation/` |
| `supplementary` | Recompute all six quotas and both withdrawal references from the validation lock and held-out tables | `supplementary/` |
| `simulate --workers 8` | Run 500 paired seeds at 12 linear and six nonlinear correlations | `simulations/` |
| `diagnostics` | Render diagnostic tables and figures | `diagnostics/` |
| `external --workers 8` | Check fold assignments, feature groups and cohort cutoffs against the locked scores, then evaluate external baselines | `baselines/`, `summary/` |
| `report` | Recompute paired differences, bound checks and proxy contrasts, then generate tables and figures | `ablation/`, `bounds/`, `simulations/`, `summary/` |
| `package` | Bundle available results except smoke tests | `experiment_results.zip` |
| `verify` | Normalize whitespace and check the SHA-256 digests of all 14 archived tables against the reference run | Console status and any differing filenames |

Run `python -m experiment all --workers 8` to execute the pipeline from fitting through packaging. Fitting reuses validated score files. Use `--overwrite` to refit them. Keep the same fraud sampling ratio for fitting and the external comparison.

To rebuild the report after a full run, use `python -m experiment report`, then `python -m experiment package` and `python -m experiment verify`. The verifier reads the archive, so repeat the packaging step whenever you regenerate outputs.

Run `python -m pytest -q` for the test suite. The Abalone integration test requires the corresponding local CSV.
