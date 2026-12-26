"""Checks for the paired nonlinear sweep, independent of training."""

from itertools import product

import pandas as pd
import pytest

from experiment.benchmarks.protocol import FAMILIES
from experiment.reports.proxy_strength import strength_contrasts
from experiment.simulations import SIM_B_GRID, _load_b_rows, _write_csv


def sample():
    return pd.DataFrame([
        {"seed": seed, "family": family, "rho": rho, "metric": "L",
         "all": (seed + 1) * (1 - rho), "mean": seed / 2}
        for family, rho, seed in product(FAMILIES, SIM_B_GRID, (0, 1, 2))
    ])


def test_pair_within_seed_before_estimating_uncertainty():
    rows = strength_contrasts(sample().sample(frac=1, random_state=42))
    assert len(rows) == 15
    for row in rows:
        assert row["delta"] == pytest.approx(-2 * row["rho"])
        assert row["se"] == pytest.approx(row["rho"] / 3**0.5)
        assert row["simultaneous_low"] < row["low"] < row["high"] < row["simultaneous_high"]


def test_incomplete_or_duplicated_pairs_are_rejected():
    frame = sample()
    with pytest.raises(ValueError):
        strength_contrasts(frame.iloc[1:])
    with pytest.raises(ValueError):
        strength_contrasts(pd.concat([frame, frame.iloc[:1]]))


def test_reuse_requires_all_metrics_and_families(tmp_path):
    rows = [
        dict(sim="B_nonlinear_rho090", family=f, rho=0.9, seed=123, lambda_N=1.0,
             u_empty_pop=0, u_full_pop=0.1, delta_u_pop=0.1, certified_g_ge_cI=0,
             picked_outside_I=0, metric=metric, initial=0, restricted=0, all=0, mean=0, center=0)
        for f, metric in product(FAMILIES, ("Rv", "L", "Fixed"))
    ]
    path = tmp_path / "cache.csv"
    _write_csv(path, rows)
    assert _load_b_rows(path, [123]) == rows
    for invalid in [rows[1:], rows + rows[:1]]:
        _write_csv(path, invalid)
        with pytest.raises(ValueError):
            _load_b_rows(path, [123])
