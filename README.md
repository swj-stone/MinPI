# Min-Marginal Power Indices for Multi-Objective Feature Selection

**Wenjie Shi and Chi Zhao** · Saint Petersburg State University

[How it works](#how-it-works) · [Results](#results) · [Repository guide](#repository-guide) · [Reproduce the results](#reproduce-the-results)

**MinPI** helps select feature groups to remove when models must serve several size budgets. You can choose a pair together or name one group before you know which other group will become unavailable.

On the first Breast Cancer split, the linear model favored dropping **groups 7 and 8** together. Group 8 was an optimal partner for every possible withdrawal. Committing to group 7 cost extra when group 2 or 5 disappeared.

## How it works

We introduce two min-marginal power indices. **Threshold MinPI** records the smallest change in a binary pass/fail score when a group is added across all subsets of the other groups. **Conditional MinPI** measures how much extra regret a decision can incur when other groups become unavailable.

1. **Score the subsets.** Fit a model for each of the 256 subsets of eight groups. Score each model on two validation cohorts.
2. **Choose a pair with Segment.** Vary the cohort mix for all models together. At each budget, track the highest-scoring model that survives the deletion. Choose the pair with the smallest worst-case regret across mixtures.
3. **Name one group with All.** For each possible withdrawal, compare committing now with waiting until the withdrawal is known. Choose the group with the smallest worst-case extra cost.

<details>
<summary>How are the two costs calculated?</summary>

**Joint deletion.** At cohort share $t$, let $\Phi_B(t)$ be the weighted sum of the best surviving scores across budgets after removing pair $B$. Let $\Phi^\star(t)$ be the largest such sum over all pairs. Segment evaluates the endpoints and the interior shares where the best surviving model changes.

```math
R(B)=\max_{0\le t\le 1}\big[\Phi^\star(t)-\Phi_B(t)\big]
```

**Advance nomination.** If group $h$ disappears, the best available partner gives risk $m_h=\min_{j\ne h} R_{jh}$. Naming $i$ earlier commits us to the pair risk $R_{ih}$. The worst extra cost is the negative of Conditional MinPI.

```math
C_i(R)=-P_i^{(1)}=\max_{h\ne i}(R_{ih}-m_h)
```

</details>

<details>
<summary>Why retain the pairwise risks?</summary>

For two deletions, at least six groups and positive budget weights, the main theorem constructs one monotone score table per group. All tables agree on the optimal pairs, threshold indices, Shapley and Banzhaf values, and mean conditional costs. Each group is the unique safest nominee on one table.

For six groups with hypervolume weights, the exact minimax expected excess cost among randomized rules using these summaries is $13\eta/36$ on this family, where $0<\eta<1/2$ is the size of the perturbation to the scores.

</details>

<details>
<summary>When can we restrict the search to members of optimal pairs?</summary>

Let $I$ contain the groups in optimal pairs, and let $c_I$ be the lowest conditional cost among them. The best pair involving any outside group incurs at least $g$ extra regret relative to the optimum. When $g\ge c_I$, we can stop the search inside $I$. This test certified a globally optimal nominee in **92 of 165** benchmark panels.

Proposition 1 shows that the potential gain from searching outside $I$ can reach the full gap $c_I-g$ when $g<c_I$. Even a unique optimal pair can exclude the safest nominee.

</details>

## Results

Across **11 tasks** and five rotations per task, Segment reduced mean joint deletion loss by **17–30%** relative to Threshold MinPI. Compared with Initial, which chooses uniformly among groups in optimal pairs, All reduced mean nomination cost by **6–9%** with locked menus and **20–61%** with test-time reselection.

| Model | Joint deletion<br>Threshold → Segment | Locked nomination<br>Initial → All | Reselection<br>Initial → All |
| :--- | ---: | ---: | ---: |
| Linear | 21.03 → **14.72** | 10.41 → **9.76** | 4.46 → **2.73** |
| CART | 26.07 → **21.61** | 16.05 → **14.60** | 6.08 → **2.34** |
| LightGBM | 20.87 → **14.86** | 9.27 → **8.62** | 4.90 → **3.93** |

All costs are multiplied by 1,000. Lower is better. The first two comparisons use **locked menus** chosen on validation data for each budget and cohort share. The last column allows **model reselection** on test data. All three keep the deletion decisions fixed.

<details>
<summary>When does the worst conditional cost help?</summary>

**All** uses the worst extra cost across withdrawals. **Mean** averages those costs. On the benchmarks, the paired 95% intervals for All minus Mean included zero for all three model families.

In the nonlinear simulation, All cost less on average for both tree models at correlations of 0.80, 0.90, 0.95 and 0.99. We compared each gap with its value at zero correlation. Of the 15 simultaneous 95% intervals, one excluded zero. For LightGBM at 0.90, the change in All minus Mean was **−1.36** [−2.65, −0.08].

</details>

<details>
<summary>How much loss comes from model choice, and how tight are the bounds?</summary>

Choosing a model that fell short of the best surviving model accounted for **79–90%** of Segment's mean loss. A separate comparison held the deleted pair fixed. Allowing model choice to vary with the cohort share lowered mean CART loss from 23.87 to 21.61. The paired intervals for switching included zero in all three families.

The transfer inequalities held for **4,620 pairs and 1,320 nominees** across 165 panels. Using the observed validation and test scores, median excess loss was 1.32 for pair deletion and 1.03 for nomination. The corresponding median endpoint bounds were 152.77 and 305.53.

</details>

<details>
<summary>How does All compare with cheaper ways to choose one group?</summary>

Among these four methods, grouped permutation importance (PFI) led on Linear and All led on both tree models.

| Method | Linear | CART | LightGBM |
| :--- | ---: | ---: | ---: |
| Backward elimination | 10.77 | 18.76 | 10.92 |
| Grouped PFI | **9.45** | 16.26 | 8.99 |
| ShapG | 14.22 | 17.35 | 11.83 |
| **All** | 9.76 | **14.60** | **8.62** |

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
| [`experiment/reports/`](experiment/reports/) · [`experiment/tests/`](experiment/tests/) | [Ablation study](experiment/reports/ablation.py), [transfer bounds](experiment/reports/transfer_bounds.py), [proxy correlations](experiment/reports/proxy_strength.py), [tables and figures](experiment/reports/summary.py) and tests |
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
python -m pip install -r requirements.txt numpy==2.4.6 scipy==1.18.0 pandas==3.0.3 scikit-learn==1.9.0 lightgbm==4.7.0 networkx==3.6.1 matplotlib==3.11.0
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

The [downloader](download_data.py) checks the SHA-256 digests of the ten local CSVs and reuses verified files. It leaves existing files untouched if a checksum fails. The `data/` directory stays out of Git and the results archive. Confirm that `check` prints `Verified 14 datasets.` and that the external baseline packages `shapG` and `loguru` are available before running the full study.

<details>
<summary>Download selected datasets or handle restricted access</summary>

Use `python download_data.py --only abalone spambase` to prepare a subset. The full benchmark needs all 14 datasets.

If Kaggle requests sign-in or acceptance of terms, follow the instructions on [ULB's dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). If you have access, save the original ZIP as `data/downloads/creditcardfraud.zip` and rerun the script. The script never accepts terms on your behalf. See the [input guide](experiment/README.md#inputs) for other local files.

</details>

The main pool requires at least 350 observations. For each model family, the screen averages the full model's gain over the intercept across the two validation cohorts with equal weights and then across the five rotations. At least one family must reach 0.02. Wine and STAR98 fall below the size cutoff and RAND HIE falls below the validation cutoff. This leaves the 11 tasks used in the main comparisons.

### 3. Run the study

```bash
python -m experiment all --workers 8
```

The [workflow](experiment/README.md) fits 256 subsets per panel, locks the decisions on validation scores and evaluates them on held-out data. It runs both simulations and the external baselines, computes the ablations and transfer bounds, then builds the figures, table rows and archive.

Simulation A covers 12 correlations. Simulation B uses the same 500 seeds at **0, 0.50, 0.80, 0.90, 0.95 and 0.99**. Each seed supplies three model families and three evaluation policies, giving 27,000 rows in `simB_seeds.csv`.

<details>
<summary>Resume an earlier study that used only correlation 0.90 in Simulation B</summary>

Use this path when `result/` already contains the subset scores, Simulation A, the supplementary results and the same-fold external baselines, including `summary/external-baselines.tex`. Keep the original 500 seeds. The simulation checks each saved block and computes the missing correlations.

```bash
python -m experiment evaluate
python -m experiment supplementary
python -m experiment.simulations --which simB --n-seeds 500 --workers 8 --reuse-b result/simulations/simB_seeds.csv
python -m experiment diagnostics
python -m experiment report
python -m experiment package
```

If all six correlations are present, the same commands regenerate the summaries without fitting any models. The commands update the local `result/` directory. Continue with the checks below.

</details>

> [!TIP]
> If a download is interrupted, rerun `python download_data.py` to reuse verified files. Rerunning `all` reuses validated subset scores. Add `--overwrite` to refit them. On Windows, if joblib reports a temporary-path encoding error, run `python -m experiment all --workers 1`. Keep the default fraud sampling ratio of four negatives per positive and the default inclusion cutoffs to reproduce the results above.

### 4. Read and verify the outputs

After the run finishes, check the 14 summary tables in `result/experiment_results.zip`.

```bash
python -m experiment verify
```

The verifier normalizes whitespace and compares each table’s SHA-256 digest with the reference from the verified run. It reports missing or differing tables by name.

The verifier reads the archive. If you regenerate the reports separately, run `python -m experiment package` before verifying again. For older 11-table runs, follow the instructions in Step 3 to generate the missing results.

All paths below are relative to `result/`.

| Output | Result |
| :--- | :--- |
| `subset_scores/validation/` and `subset_scores/external/` | Separate score tables for each task and rotation |
| `rule_evaluation/health_check_tasks.csv` and `rule_evaluation/lock.json` | Main task pool and validation decisions |
| `rule_evaluation/exp1_upstream_summary.csv` | Joint deletion and loss components, Tables 1, A2 and A4 |
| `rule_evaluation/exp2_nomination_r2_summary.csv` | Advance nomination, Tables 2 and A3 |
| `rule_evaluation/exp2_nomination_r2_contrasts.csv` | Paired differences and intervals for Figure 1b |
| `rule_evaluation/exp2_cert_g_ci_summary.csv` | Counts of panels certified by Eq. (7) and selections outside optimal pairs |
| `rule_evaluation/fig2_breast_cancer_profile.csv` | Initial and conditional costs in the opening example |
| `ablation/ablation_summary.csv` and `ablation/ablation_tasks.csv` | Six paired contrasts per model family, Table 3 |
| `ablation/loss_decomposition.csv` | Deletion loss, model-choice loss and the fixed policy |
| `bounds/transfer_summary.csv` and `bounds/transfer_panels.csv` | Theorem 4 and Eq. (10) on the 165 panels, Table 4 |
| `bounds/transfer_pairs.csv` and `bounds/transfer_groups.csv` | Individual deletion and nomination checks |
| `supplementary/quota_panels.csv` | Threshold sensitivity, Table A5 |
| `rule_evaluation/exp2_nomination_r3_summary.csv` | Three withdrawals, Table A6 |
| `baselines/external_baselines_perm_summary.csv` | SBE, PFI and ShapG comparisons, Table A7 |
| `simulations/simA_summary.csv` and `simulations/simB_summary.csv` | Linear simulation and nonlinear results at 0.90, Table A8 |
| `simulations/simB_contrasts.csv` | All minus Mean at each correlation with pointwise intervals, Figure 3b |
| `simulations/simB_summary.csv` and `simulations/simB_strength.csv` | Six correlations and 15 paired changes from independence with simultaneous intervals, Table A9 |
| `supplementary/cross_reference_panels.csv` and `simA_reference_summary.csv` under `simulations/` or, in older runs, `supplementary/` | Alternative withdrawal references, Table A10 |
| `diagnostics/` and `summary/` | Diagnostic plots, figures and generated table rows |
| `experiment_results.zip` | Archive of the available study outputs |

To reproduce the results table above, select the 11-task pool (`main`) and the covariate split (`pc`). The CSV files use `L` for locked menus and `Rv` for test-time reselection. The script below reads the packaged results.

```bash
python - <<'PY'
from zipfile import ZipFile
import pandas as pd

def main_pool(archive, name):
    with archive.open(f"rule_evaluation/{name}.csv") as stream:
        rows = pd.read_csv(stream)
    return rows.query("pool == 'main' and regime == 'pc'")

with ZipFile("result/experiment_results.zip") as archive:
    joint = main_pool(archive, "exp1_upstream_summary")
    nom = main_pool(archive, "exp2_nomination_r2_summary")

pairs = joint.query("metric == 'L'").pivot(index="family", columns="rule", values="mean")
locked = nom.query("metric == 'L'").set_index("family")
reselect = nom.query("metric == 'Rv'").set_index("family")
scores = pd.DataFrame({
    "Threshold": pairs["minpi"], "Segment": pairs["segment"],
    "Initial-L": locked["initial"], "All-L": locked["all"],
    "Initial-Rv": reselect["initial"], "All-Rv": reselect["all"],
})
print((1000 * scores.loc[["linear", "cart", "lgbm"]]).to_string(float_format="{:.2f}".format))
PY
```

```text
        Threshold  Segment  Initial-L  All-L  Initial-Rv  All-Rv
family
linear      21.03    14.72      10.41   9.76        4.46    2.73
cart        26.07    21.61      16.05  14.60        6.08    2.34
lgbm        20.87    14.86       9.27   8.62        4.90    3.93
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
