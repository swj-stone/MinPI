"""Check matching, signs and sampling units in the paired ablation report."""

import pandas as pd
import pytest

from experiment.benchmarks.protocol import FAMILIES
from experiment.reports.ablation import report, task_means


@pytest.fixture
def evaluation(tmp_path):
    tasks = [f"task{i}" for i in range(11)]
    pd.DataFrame(dict(task_id=tasks, admitted_main=1, n_folds=5)).to_csv(
        tmp_path / "health_check_tasks.csv", index=False
    )
    keys = pd.MultiIndex.from_product(
        [FAMILIES, tasks, range(5)], names=["family", "task_id", "fold_id"]
    ).to_frame(index=False)
    keys["regime"] = "pc"
    # The menu difference varies by fold but is constant after averaging by task.
    segment = keys.assign(
        rule="segment",
        L=0.10,
        Delete=0.03,
        Choose=0.07,
        Fixed=0.05 + 0.01 * keys.fold_id,
    )
    endpoints = segment.assign(rule="two_views", L=0.12, Choose=0.09)
    pd.concat([segment, endpoints.iloc[::-1]]).to_csv(
        tmp_path / "exp1_upstream_panels.csv", index=False
    )
    keys.assign(
        metric="L", initial=0.08, restricted=0.05, all=0.04, mean=0.03, center=0.06
    ).to_csv(tmp_path / "exp2_nomination_r2_panels.csv", index=False)
    return tmp_path


def test_whole_task_resampling_and_contrast_signs(evaluation):
    report(evaluation, evaluation / "out")
    summary = pd.read_csv(evaluation / "out/ablation_summary.csv")
    assert len(summary) == 6 * len(FAMILIES)
    assert summary.n_tasks.eq(11).all()
    assert summary.lo95.tolist() == pytest.approx(
        [-0.02, 0.03, -0.03, -0.01, 0.01, -0.02] * len(FAMILIES)
    )
    assert summary.hi95.tolist() == pytest.approx(summary.lo95.tolist())
    loss = pd.read_csv(evaluation / "out/loss_decomposition.csv")
    assert loss.choose_share.tolist() == pytest.approx([0.7] * len(FAMILIES))


def test_missing_fold_is_not_silently_dropped(evaluation):
    path = evaluation / "exp2_nomination_r2_panels.csv"
    pd.read_csv(path).iloc[1:].to_csv(path, index=False)
    with pytest.raises(ValueError, match="nomination panels"):
        task_means(evaluation)
