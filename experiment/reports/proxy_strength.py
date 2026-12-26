"""Paired changes in the effect of using worst rather than mean withdrawal cost."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from experiment.benchmarks.protocol import FAMILIES
from experiment.paths import SIMULATIONS_DIR
from experiment.simulations import SIM_B_GRID, _student_ci, _write_csv, write_manifest


def strength_contrasts(frame: pd.DataFrame) -> list[dict]:
    """Use one seed as a block across all six correlations and three predictors."""
    primary = frame.loc[frame["metric"] == "L"].copy()
    primary["difference"] = primary["all"] - primary["mean"]
    panel = primary.pivot(index="seed", columns=["family", "rho"], values="difference")
    expected = pd.MultiIndex.from_product([FAMILIES, SIM_B_GRID])
    if (len(panel) < 2 or not panel.columns.sort_values().equals(expected.sort_values())
            or not np.isfinite(panel.to_numpy()).all()):
        raise ValueError("Each seed must cover every predictor and correlation exactly once")
    n = len(panel)
    tests = (len(SIM_B_GRID) - 1) * len(FAMILIES)
    critical = float(t.ppf(1 - 0.025 / tests, n - 1))
    rows = []
    for family in FAMILIES:
        baseline = panel[family, 0.0]
        for rho in SIM_B_GRID:
            if rho == 0.0:
                continue
            paired = panel[family, rho] - baseline
            stats = _student_ci(paired.tolist())
            radius = critical * stats["se"]
            rows.append({
                "family": family, "rho": rho, "reference_rho": 0.0, "metric": "L",
                "n_seeds": n, "delta": stats["mean"], "se": stats["se"],
                "low": stats["low"], "high": stats["high"], "n_contrasts": tests,
                "simultaneous_low": stats["mean"] - radius,
                "simultaneous_high": stats["mean"] + radius,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=Path, default=SIMULATIONS_DIR)
    args = parser.parse_args()
    data = pd.read_csv(args.simulations / "simB_seeds.csv", float_precision="round_trip")
    rows = strength_contrasts(data)
    _write_csv(args.simulations / "simB_strength.csv", rows)
    write_manifest(args.simulations)


if __name__ == "__main__":
    main()
