"""Paired ablations on the original validation-locked benchmark decisions.

Use the five rotations to estimate each task's mean, then bootstrap whole tasks.
All output costs and intervals use raw utility units, before the paper's scaling.
"""

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

from experiment.algorithms.decision_rules import CORE_NOMINATION_METHODS
from experiment.benchmarks.protocol import FAMILIES
from experiment.evaluate_rules import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    EPS,
    _bootstrap_paired_diff,
    _write_csv,
)
from experiment.paths import EVALUATION_DIR, RESULT_DIR

CONTRASTS = (
    ("joint", "Segment", "Endpoints"),
    ("joint", "Segment", "Fixed"),
    ("nomination", "restricted", "initial"),
    ("nomination", "all", "restricted"),
    ("nomination", "all", "mean"),
    ("nomination", "all", "center"),
)


def task_means(evaluation_dir: Path) -> pd.DataFrame:
    """Match all methods on task, family and fold before averaging rotations."""
    health = pd.read_csv(evaluation_dir / "health_check_tasks.csv")
    main = health.loc[health.admitted_main == 1]
    if len(main) != 11 or not main.task_id.is_unique or not main.n_folds.eq(5).all():
        raise ValueError("Expected the eleven main tasks with five rotations each")

    keys = ["family", "task_id", "fold_id"]
    expected = pd.MultiIndex.from_product(
        [sorted(FAMILIES), sorted(main.task_id), range(5)], names=keys
    )

    def matched(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        rows = frame.loc[(frame.regime == "pc") & frame.task_id.isin(main.task_id)]
        rows = rows.set_index(keys).sort_index()
        if not rows.index.equals(expected):
            raise ValueError(f"Missing, duplicate or unexpected {label} panels")
        return rows

    joint = pd.read_csv(
        evaluation_dir / "exp1_upstream_panels.csv", float_precision="round_trip"
    )
    nom = pd.read_csv(
        evaluation_dir / "exp2_nomination_r2_panels.csv", float_precision="round_trip"
    )
    segment = matched(joint.loc[joint.rule == "segment"], "Segment")
    endpoints = matched(joint.loc[joint.rule == "two_views"], "Endpoints")
    locked = matched(nom.loc[nom.metric == "L"], "nomination")

    # Fixed uses the very same deletions as Segment. It changes the menu alone.
    panel = segment[["L", "Fixed", "Delete", "Choose"]].rename(columns={"L": "Segment"})
    panel["Endpoints"] = endpoints.L
    panel = panel.join(locked[list(CORE_NOMINATION_METHODS)])
    if not np.isfinite(panel.to_numpy()).all():
        raise ValueError("Nonfinite ablation input")
    if not np.allclose(panel.Segment, panel.Delete + panel.Choose, atol=EPS, rtol=0):
        raise ValueError("Locked loss must equal Delete + Choose on every panel")
    return panel.groupby(level=["family", "task_id"]).agg(fmean)


def report(evaluation_dir: Path, out: Path) -> None:
    means = task_means(evaluation_dir)
    tasks, summary, decomposition = [], [], []
    for family in FAMILIES:
        block = means.loc[family].sort_index()
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, len(block), size=(BOOTSTRAP_DRAWS, len(block))
        )
        for decision, left, right in CONTRASTS:
            diff = block[left] - block[right]
            key = dict(family=family, decision=decision, left=left, right=right)
            for task, value in diff.items():
                tasks.append(
                    dict(
                        **key,
                        task_id=task,
                        left_value=block.at[task, left],
                        right_value=block.at[task, right],
                        diff=value,
                    )
                )
            summary.append(
                dict(
                    **key,
                    n_tasks=len(block),
                    left_mean=block[left].mean(),
                    right_mean=block[right].mean(),
                    **_bootstrap_paired_diff(diff.to_numpy(), draws),
                )
            )

        # Share of the mean locked loss, not an average of panel-level ratios.
        avg = block.mean()
        decomposition.append(
            dict(
                family=family,
                n_tasks=len(block),
                L=avg.Segment,
                Delete=avg.Delete,
                Choose=avg.Choose,
                choose_share=avg.Choose / avg.Segment,
                Fixed=avg.Fixed,
            )
        )

    _write_csv(out / "ablation_tasks.csv", tasks)
    _write_csv(out / "ablation_summary.csv", summary)
    _write_csv(out / "loss_decomposition.csv", decomposition)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION_DIR)
    parser.add_argument("--out", type=Path, default=RESULT_DIR / "ablation")
    args = parser.parse_args()
    report(args.evaluation, args.out)
    print(f"Wrote paired ablations to {args.out}")


if __name__ == "__main__":
    main()
