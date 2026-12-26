"""Audit transfer of Segment and All from validation to locked deployment.

Use the verified Stage 2 lock, never refit or reselect on the test endpoints.
All numeric outputs are in utility units. The tighter bounds use the observed
test discrepancies, so they are retrospective diagnostics.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

from experiment.algorithms.decision_rules import decompose_menus_exact, r2_nomination_profile
from experiment.algorithms.segment_regret import EPS
from experiment.benchmarks.protocol import FAMILIES, N_GROUPS
from experiment.paths import RESULT_DIR
from experiment.reports.quota import iter_locked_panels

PANEL = ["task_id", "fold_id", "family"]


def _main_tasks(scores: Path, evaluation: Path) -> set[str]:
    """Rebuild the main pool from validation alone, then verify the cached flags."""
    inputs = []
    for path in sorted((scores / "validation").glob("*.json")):
        block = json.loads(path.read_bytes())
        row = dict(task_id=block["task_id"], fold_id=block["fold_id"], n=block["meta"]["n_total"])
        for family in FAMILIES:
            pc = block["families"][family]["pc"]
            row[family] = fmean(pc[key][-1] - pc[key][0] for key in ("first", "second"))
        inputs.append(row)
    df = pd.DataFrame(inputs)
    if df.duplicated(["task_id", "fold_id"]).any() or any(
        set(folds) != set(range(5)) for _, folds in df.groupby("task_id")["fold_id"]
    ):
        raise ValueError("Expected five distinct rotations per task")
    means = df.groupby("task_id").mean()
    admitted = set(means.index[(means.n >= 350) & (means[list(FAMILIES)].max(axis=1) >= .02)])
    flags = pd.read_csv(evaluation / "health_check_tasks.csv")
    if set(flags.task_id) != set(means.index) or admitted != set(flags.task_id[flags.admitted_main == 1]):
        raise ValueError("Task pool does not match the cached evaluation")
    return admitted


def _excess(validation, test, picks, bound):
    """Check every minimizer, preserving the paper's uniform treatment of ties."""
    cutoff = min(validation.values()) + EPS
    expected = sorted(k for k, value in validation.items() if value <= cutoff)
    if sorted(picks) != expected:
        raise ValueError("Locked decisions and validation minimizers differ")
    best = min(test.values())
    excess = [test[k] - best for k in picks]
    if max(excess) > bound + EPS:
        raise ArithmeticError("Excess exceeds the discrepancy bound for a validation minimizer")
    return fmean(test[k] for k in picks), best, fmean(excess), max(excess)


def audit_panel(va, vb, ta, tb, plan, n=N_GROUPS):
    """Return each pair and group, and the two decision-level comparisons."""
    up = plan["upstream"]
    picks = up["chosen"]["segment"]
    nominees = plan["nomination_r2"]["nominees"]["all"]
    scores, delta = decompose_menus_exact(va, vb, ta, tb, up["menus"], n=n, r=2)
    weight = (n - 1) / n + .1  # positive budgets, with reference point (1.1, 1.1)
    point_bound = 2 * weight * delta
    ru = {d: row["validation"] for d, row in scores.items()}
    locked = {d: row["policy"] for d, row in scores.items()}
    cached = {int(k): v for k, v in up["risks"].items()}
    if ru.keys() != cached.keys() or any(abs(ru[d] - cached[d]) > EPS for d in ru):
        raise ValueError("Reconstructed risks do not match the validation lock")

    pairs = []
    for d, row in scores.items():
        e = locked[d] - ru[d]
        if not (row["oracle"] <= locked[d] + EPS and abs(e) <= point_bound + EPS):
            raise ArithmeticError(f"Transfer inequality failed for mask {d}")
        pairs.append(dict(
            mask=d, selected=int(d in picks), Ru=ru[d], Rv=row["oracle"], L=locked[d],
            error=e, abs_error=abs(e), point_bound=point_bound,
        ))

    errors = [row["error"] for row in pairs]
    omega = max(errors) - min(errors)
    if omega > 2 * point_bound + EPS:
        raise ArithmeticError("Oscillation exceeds the endpoint bound")
    c_u = dict(enumerate(r2_nomination_profile(ru, n)["p1"]))
    c_l = dict(enumerate(r2_nomination_profile(locked, n)["p1"]))
    groups = []
    for i in range(n):
        gap = abs(c_l[i] - c_u[i])
        if gap > omega + EPS:
            raise ArithmeticError(f"Conditional cost transfer failed for group {i + 1}")
        groups.append(dict(
            group=i + 1, selected=int(i in nominees), C_Ru=c_u[i], C_L=c_l[i],
            abs_error=gap, omega=omega,
        ))

    seg, best_pair, del_excess, worst_seg = _excess(ru, locked, picks, omega)
    all_cost, best_group, nom_excess, worst_all = _excess(c_u, c_l, nominees, 2 * omega)
    panel = dict(
        W=weight, delta=delta, omega=omega, max_abs_error=max(map(abs, errors)),
        point_bound=point_bound, max_cost_error=max(row["abs_error"] for row in groups),
        segment_ties=len(picks), segment_L=seg, best_L=best_pair,
        deletion_excess=del_excess, worst_tied_deletion_excess=worst_seg,
        deletion_bound=2 * point_bound, all_ties=len(nominees),
        all_C_L=all_cost, best_C_L=best_group,
        nomination_excess=nom_excess, worst_tied_nomination_excess=worst_all,
        nomination_bound=4 * point_bound, twice_omega=2 * omega,
    )
    return panel, pairs, groups


def _verify_evaluation(panels, evaluation):
    """Match each panel against the same locked losses used in Tables 1 and 2."""
    for name, selector, column, actual in (
        ("exp1_upstream_panels", "rule == 'segment'", "L", "segment_L"),
        ("exp2_nomination_r2_panels", "metric == 'L'", "all", "all_C_L"),
        ("exp1_certificates", None, "delta_inf", "delta"),
    ):
        frame = pd.read_csv(evaluation / f"{name}.csv", float_precision="round_trip")
        if selector:
            frame = frame.query(f"regime == 'pc' and {selector}")
        merged = panels.merge(frame[PANEL + [column]], how="left", on=PANEL, validate="1:1")
        if not np.allclose(merged[actual], merged[column], atol=EPS, rtol=0):
            raise ValueError(f"Panel values differ from {name}")


def summarize(panels):
    """Use one observation per panel. Ratios exclude zero denominators."""
    rows = []
    for family, group in [("pooled", panels), *panels.groupby("family")]:
        for actual, limit in (
            ("max_abs_error", "point_bound"),
            ("max_cost_error", "omega"),
            ("deletion_excess", "omega"),
            ("deletion_excess", "deletion_bound"),
            ("nomination_excess", "twice_omega"),
            ("nomination_excess", "nomination_bound"),
        ):
            x, y = group[actual], group[limit]
            ratio = x[y > EPS] / y[y > EPS]
            rows.append(dict(
                family=family, quantity=actual, bound=limit, panels=len(group),
                violations=int((x > y + EPS).sum()), zero_actual=int((x <= EPS).sum()),
                zero_bound=int((y <= EPS).sum()), below_W=int((y < group.W - EPS).sum()),
                mean_actual=x.mean(), mean_bound=y.mean(),
                median_actual=x.median(), median_bound=y.median(),
                p90_actual=x.quantile(.9), p90_bound=y.quantile(.9),
                median_ratio=ratio.median(), p90_ratio=ratio.quantile(.9), max_ratio=ratio.max(),
            ))
    return pd.DataFrame(rows)


def run(results: Path, out: Path) -> None:
    scores = results / "subset_scores"
    evaluation = results / "rule_evaluation"
    admitted = _main_tasks(scores, evaluation)
    panels, pairs, groups = [], [], []
    for task, fold, family, regime, va, vb, ta, tb, plan in iter_locked_panels(scores, evaluation):
        if regime != "pc" or task not in admitted:
            continue
        key = dict(task_id=task, fold_id=fold, family=family)
        panel, pair_rows, group_rows = audit_panel(va, vb, ta, tb, plan)
        panels.append({**key, **panel})
        pairs.extend({**key, **row} for row in pair_rows)
        groups.extend({**key, **row} for row in group_rows)
    panel_df = pd.DataFrame(panels)
    indices = set(panel_df[PANEL].itertuples(index=False, name=None))
    if not admitted or indices != set(product(admitted, range(5), FAMILIES)):
        raise ValueError("Incomplete main benchmark panels")
    _verify_evaluation(panel_df, evaluation)
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("panels", panel_df), ("pairs", pd.DataFrame(pairs)),
        ("groups", pd.DataFrame(groups)), ("summary", summarize(panel_df)),
    ):
        path = out / f"transfer_{filename}.csv"
        table.to_csv(path, index=False, lineterminator="\n")
        print(f"Wrote {len(table)} rows to {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULT_DIR, help="Existing Stage 1 and 2 results")
    parser.add_argument("--out", type=Path, default=RESULT_DIR / "bounds")
    args = parser.parse_args()
    run(args.results, args.out)


if __name__ == "__main__":
    main()
