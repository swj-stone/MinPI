# Min-Marginal Power Indices for Multi-Objective Feature Selection

**Wenjie Shi and Chi Zhao** · Saint Petersburg State University

[How it works](#how-it-works) · [Results](#results) · [Repository guide](#repository-guide) · [Reproduce the results](#reproduce-the-results)

**MinPI** helps you decide which feature groups to remove. You can choose two groups together or commit to one before you know which other group will become unavailable.

On the first Breast Cancer split, the linear model favored dropping **groups 7 and 8** together. But if group 2 or 5 disappeared first, dropping **group 8** was still optimal and dropping group 7 cost more.

## How it works

1. **Score each subset.** Fit a model for every subset of feature groups and evaluate it on two validation cohorts.
2. **Choose a pair with Segment.** Score each pair across feature budgets as the cohort mix changes. Pick the pair that stays closest to the best choice in the worst case.
3. **Choose one group with All.** Compare choosing now with waiting to see which other group disappears. Pick the group with the smallest worst-case cost of choosing early.

<details>
<summary>How does MinPI calculate the two costs?</summary>

**Pair selection.** At cohort share $t$, let $F_B(t)$ be the weighted sum of the best scores at each budget after removing pair $B$. Segment minimizes the worst gap to the best pair's score $F^\star(t)$.

```math
R(B)=\max_{0\le t\le 1}\big[F^\star(t)-F_B(t)\big]
```

**Advance selection.** If group $h$ disappears, the best partner gives risk $m_h$. Committing to $i$ gives risk $R_{ih}$. The worst extra cost equals the negative of the conditional power index.

```math
-P_i^{(1)}=\max_{h\ne i}(R_{ih}-m_h)
```

</details>

## Results

Across **11 datasets** with five splits each, Segment reduced mean loss by **17–30%** compared with threshold MinPI. All reduced the cost of choosing early by **6–9%** compared with Initial, which picks randomly among groups in optimal pairs.

The table shows mean test costs multiplied by 1,000. Lower is better.

| Model | Threshold → Segment | Initial → All |
| :--- | ---: | ---: |
| Linear | 21.03 → **14.72** | 10.41 → **9.76** |
| CART | 26.07 → **21.61** | 16.05 → **14.60** |
| LightGBM | 20.87 → **14.86** | 9.27 → **8.62** |

<details>
<summary>How does All compare with cheaper ways to choose one group?</summary>

Among these four methods, grouped permutation importance (PFI) led on Linear and All led on both tree models.

| Method | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| Backward elimination | 10.77 | 18.76 | 10.92 |
| Grouped PFI | **9.45** | 16.26 | 8.99 |
| ShapG | 14.22 | 17.35 | 11.83 |
| **All** | 9.76 | **14.60** | **8.62** |

PFI and ShapG use the same splits as the main experiment, so their scores differ slightly from the originally reported values.

</details>

## Repository guide

```mermaid
flowchart LR
    A["Fit all subsets"] --> B["Validation tables"]
    B --> C["Segment risks"]
    C --> D["Choose a pair"]
    C --> E["Score each nominee"]
    D --> F["Evaluate locked decisions"]
    E --> F
    A --> G["Held-out tables"]
    G --> F
```

| Location | What to look for |
| :--- | :--- |
| [`experiment/run.py`](experiment/run.py) · [`paths.py`](experiment/paths.py) | Command dispatch, worker settings, input paths and result packaging |
| [`experiment/algorithms/`](experiment/algorithms/) | [Segment solver](experiment/algorithms/segment_regret.py), [conditional indices](experiment/algorithms/conditional_indices.py), [nomination rules and menus](experiment/algorithms/decision_rules.py), [endpoint bounds](experiment/algorithms/endpoint_bounds.py) and [Box](experiment/algorithms/box_regret.py) |
| [`download_data.py`](download_data.py) · [`configs/`](configs/) | Official dataset downloads, local paths and checksums |
| [`experiment/benchmarks/`](experiment/benchmarks/) | [Data preparation](experiment/benchmarks/prepare_data.py), [cohort construction and model fitting](experiment/benchmarks/protocol.py), feature grouping and scoring |
| [`fit_subsets.py`](experiment/fit_subsets.py) · [`evaluate_rules.py`](experiment/evaluate_rules.py) | Build score tables, lock decisions on validation data and evaluate on held-out data |
| [`experiment/baselines/`](experiment/baselines/) · [`simulations.py`](experiment/simulations.py) | External comparisons and paired signal–proxy experiments |
| [`experiment/reports/`](experiment/reports/) · [`experiment/tests/`](experiment/tests/) | Diagnostics, [summary tables and figures](experiment/reports/summary.py), solver and workflow tests |
| `data/` · `result/` | Local datasets and generated results, both [ignored by Git](.gitignore) |

## Reproduce the results

Run the following commands in Bash or Git Bash with **Python 3.11 or later**. Use the same Python environment throughout. The final output is `result/experiment_results.zip`.

### 1. Clone MinPI and install dependencies

```bash
git clone https://github.com/swj-stone/MinPI.git
cd MinPI
python -m pip install -r requirements.txt
```

The [dependency file](requirements.txt) pins scikit-learn 1.9.0 for fold assignment, [ShapG 0.14.2](https://github.com/vectorsss/shapG/tree/v0.14.2) for the external comparisons and statsmodels 0.14.6 for its four data files.

<details>
<summary>Match the numerical environment used for verification</summary>

The Windows verification run used Python 3.13.9. To use the same numerical libraries with Python 3.13, install them alongside the project requirements.

```bash
python -m pip install -r requirements.txt numpy==2.4.6 scipy==1.18.0 pandas==3.0.3 scikit-learn==1.9.0 lightgbm==4.7.0 networkx==3.6.1
```

</details>

### 2. Prepare and verify the 14 candidate datasets

MinPI does not redistribute datasets. Check each provider's license and access terms before downloading. Run `python download_data.py --list` to see the official sources without downloading anything.

```bash
python download_data.py
python -m experiment check
python -m pytest -q
```

| Official source | Datasets | How they are loaded |
| :--- | :--- | :--- |
| UCI Machine Learning Repository | [Abalone](https://archive.ics.uci.edu/dataset/1/abalone), [Spambase](https://archive.ics.uci.edu/dataset/94/spambase), [Madelon](https://archive.ics.uci.edu/dataset/171/madelon), [Gisette](https://archive.ics.uci.edu/dataset/170/gisette), [ISOLET](https://archive.ics.uci.edu/dataset/54/isolet) | Downloaded and converted locally |
| Machine Learning Group, ULB | [Credit Card Fraud Detection on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | Downloaded from the publisher's Kaggle account |
| [scikit-learn](https://scikit-learn.org/stable/datasets/toy_dataset.html) | Breast Cancer, Diabetes, Digits, Wine | Read from the installed package |
| [statsmodels](https://www.statsmodels.org/stable/datasets/index.html) | ANES96, Fair, RAND HIE, STAR98 | Read from the installed package |

The [downloader](download_data.py) checks the SHA-256 digests of the ten local CSVs and reuses verified files. It leaves existing files untouched if a checksum fails. The `data/` directory stays out of Git and the results archive. Confirm that `check` prints `Verified 14 datasets.` before running the full study.

<details>
<summary>Download selected datasets or handle restricted access</summary>

Use `python download_data.py --only abalone spambase` to prepare a subset. The full benchmark needs all 14 datasets.

If Kaggle requests sign-in or acceptance of terms, follow the instructions on [ULB's dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). If you have access, save the original ZIP as `data/downloads/creditcardfraud.zip` and rerun the script. The script never accepts terms on your behalf. See the [input guide](experiment/README.md#inputs) for other local files.

</details>

The main benchmark includes 11 tasks. Each has at least 350 observations and at least one model family that improves utility over the intercept by 0.02 or more. Wine and STAR98 fall below the size cutoff, and RAND HIE falls below the gain cutoff.

### 3. Run the study

```bash
python -m experiment all --workers 8
```

The [workflow](experiment/README.md) fits all subsets, freezes the validation decisions, evaluates held-out losses, runs both 500-seed simulations and the external baselines, then generates the tables, figures and results archive. [Threshold sensitivity](experiment/reports/quota.py) and the [alternative withdrawal reference](experiment/reports/cross_reference.py) are computed from the same scores and simulation draws.

> [!TIP]
> If a download is interrupted, rerun `python download_data.py` to reuse verified files. Rerunning `all` reuses validated subset scores. Add `--overwrite` to refit them. On Windows, if joblib reports a temporary-path encoding error, run `python -m experiment all --workers 1`. Keep the default fraud sampling ratio of four negatives per positive and the default inclusion cutoffs to reproduce the results above.

### 4. Read and verify the outputs

After the run finishes, check the 11 summary tables in `result/experiment_results.zip`.

```bash
python -m experiment verify
```

The verifier normalizes whitespace and compares each table’s SHA-256 digest with the reference from the verified run. It reports missing or differing tables by name.

All paths below are relative to `result/`.

| Output | Contents |
| :--- | :--- |
| `subset_scores/validation/` and `subset_scores/external/` | Separate score tables for each task and rotation |
| `rule_evaluation/health_check_tasks.csv` and `rule_evaluation/lock.json` | Main task pool and validation decisions |
| `rule_evaluation/exp1_upstream_summary.csv` | Cost of removing two groups together |
| `rule_evaluation/exp2_nomination_r2_summary.csv` | Cost of choosing one group in advance |
| `rule_evaluation/exp2_nomination_r2_contrasts.csv` | Paired differences and confidence intervals |
| `rule_evaluation/fig2_breast_cancer_profile.csv` | Initial and conditional costs in the opening example |
| `supplementary/quota_panels.csv` | Sensitivity to the MinPI threshold |
| `rule_evaluation/exp2_nomination_r3_summary.csv` | Three withdrawals |
| `simulations/simA_summary.csv` and `simulations/simB_summary.csv` | Linear and nonlinear substitution experiments |
| `supplementary/cross_reference_panels.csv` and `simulations/simA_reference_summary.csv` | Alternative withdrawal references |
| `baselines/external_baselines_perm_summary.csv` | Backward elimination, PFI and ShapG comparisons |
| `diagnostics/` and `summary/` | Diagnostic plots, figures and summary tables |
| `experiment_results.zip` | Archive of the available study outputs |

To recover the Segment and All columns above, select the 11-task pool (`main`), covariate split (`pc`) and locked loss (`L`). Multiply both means by 1,000.

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

folder = Path("result/rule_evaluation")

def main_loss(filename):
    rows = pd.read_csv(folder / filename)
    return rows.query("pool == 'main' and regime == 'pc' and metric == 'L'")

joint = main_loss("exp1_upstream_summary.csv")
nom = main_loss("exp2_nomination_r2_summary.csv")
scores = pd.DataFrame({
    "Segment": joint.query("rule == 'segment'").set_index("family")["mean"],
    "All": nom.set_index("family")["all"],
})
print((1000 * scores.loc[["linear", "cart", "lgbm"]]).round(2))
PY
```

The reference run gives the following values. Small numerical differences can arise across library versions and hardware.

```text
        Segment    All
family
linear    14.72   9.76
cart      21.61  14.60
lgbm      14.86   8.62
```

<details>
<summary>Verify the opening example from the saved validation scores</summary>

The [index implementation](experiment/algorithms/conditional_indices.py) takes two arrays in subset-mask order. Bit zero represents group 1. The first row of `power` gives the initial indices and the second gives the indices after one withdrawal. Their negatives are costs.

```bash
python - <<'PY'
import json
from pathlib import Path
from experiment.algorithms.conditional_indices import assess

path = Path("result/subset_scores/validation/breast_cancer-0.json")
tables = json.loads(path.read_text(encoding="utf-8"))["families"]["linear"]["pc"]
out = assess(tables["first"], tables["second"], r=2)

def groups(mask):
    return [i + 1 for i in range(out["n"]) if mask & (1 << i)]

print([groups(mask) for mask in out["selected"]])
for group in (7, 8):
    costs = [round(max(0.0, -stage[group - 1]) * 1000, 3) for stage in out["power"]]
    print(group, costs)
PY
```

```text
[[7, 8]]
7 [0.0, 0.452]
8 [0.0, 0.0]
```

</details>
