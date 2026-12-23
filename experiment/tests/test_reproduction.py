"""Check input acquisition, baseline alignment and summary table verification."""

from email.message import Message
from hashlib import sha256
from io import BytesIO
from itertools import combinations
from types import SimpleNamespace
from zipfile import ZipFile

import pandas as pd
import pytest
import yaml

from experiment import run
from experiment.benchmarks import prepare_data
from experiment.benchmarks.protocol import check_panel_alignment
from experiment.reports.quota import _quota_choices, iter_locked_panels
from experiment.simulations import run_sim_a_seed, summarize_references


def test_prepare_data_checks_csv_before_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ("abalone",))
    monkeypatch.setattr(prepare_data, "STATSMODELS_FOUR", {})
    csv = b"Rings\r\n7\r\n"
    spec = {"raw_path": "data/raw/abalone.csv", "raw_sha256": sha256(csv).hexdigest()}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/abalone.yaml").write_text(yaml.safe_dump({"dataset": spec}))
    dest = tmp_path / spec["raw_path"]

    monkeypatch.setattr(prepare_data, "_raw_frame", lambda *_: pd.DataFrame({"Rings": [9]}))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.prepare_data(tmp_path)
    assert not dest.exists()
    monkeypatch.setattr(prepare_data, "_raw_frame", lambda *_: pd.DataFrame({"Rings": [7]}))
    prepare_data.prepare_data(tmp_path)
    assert dest.read_bytes() == csv

    monkeypatch.setattr(prepare_data, "_raw_frame", lambda *_: pytest.fail("unexpected download"))
    prepare_data.prepare_data(tmp_path)
    dest.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_data.prepare_data(tmp_path)
    assert dest.read_bytes() == b"modified"


def test_prepare_data_resumes_at_the_first_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ("a", "b"))
    monkeypatch.setattr(prepare_data, "STATSMODELS_FOUR", {})
    (tmp_path / "configs").mkdir()
    for name in ("a", "b"):
        digest = sha256(b"x\r\n1\r\n").hexdigest()
        spec = {"raw_path": f"data/raw/{name}.csv", "raw_sha256": digest}
        (tmp_path / f"configs/{name}.yaml").write_text(yaml.safe_dump({"dataset": spec}))
    calls = []

    def fetch(name, root, work):
        calls.append(name)
        if calls == ["a", "b"]:
            raise TimeoutError
        return pd.DataFrame({"x": [1]})

    monkeypatch.setattr(prepare_data, "_raw_frame", fetch)
    with pytest.raises(TimeoutError):
        prepare_data.prepare_data(tmp_path)
    prepare_data.prepare_data(tmp_path)
    assert calls == ["a", "b", "b"]


def test_sources_can_be_reviewed_offline(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["download_data.py", "--list"])
    monkeypatch.setattr(prepare_data, "urlopen", lambda *_: pytest.fail("unexpected network"))
    prepare_data.main()
    sources = dict(line.split() for line in capsys.readouterr().out.splitlines())
    assert set(sources) == set(prepare_data.ALL_TASKS)
    assert sources["credit_card_fraud"] == "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
    for name in set(prepare_data.RAW_SIX) - {"credit_card_fraud"}:
        assert sources[name].startswith("https://archive.ics.uci.edu/dataset/")


def test_only_selected_uci_dataset_is_fetched(tmp_path, monkeypatch):
    # Synthetic test rows. Nothing in this test is copied from a dataset.
    calls = []

    def fetch(url, path):
        calls.append(url)
        with ZipFile(path, "w") as archive:
            archive.writestr("abalone.data", "I,1,2,3,4,5,6,7,8\n")

    csv = (
        b"Sex,Length,Diameter,Height,Whole weight,Shucked weight,Viscera weight,Shell weight,Rings\r\n"
        b"1,1,2,3,4,5,6,7,8\r\n"
    )
    spec = {"raw_path": "data/raw/abalone.csv", "raw_sha256": sha256(csv).hexdigest()}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/abalone.yaml").write_text(yaml.safe_dump({"dataset": spec}))
    monkeypatch.setattr(prepare_data, "_download", fetch)
    prepare_data.prepare_data(tmp_path, only={"abalone"})
    assert calls == ["https://archive.ics.uci.edu/static/public/1/abalone.zip"]
    assert (tmp_path / spec["raw_path"]).read_bytes() == csv
    assert not list((tmp_path / "tmp").iterdir())


def test_local_kaggle_archive_is_preserved_and_never_sent(tmp_path, monkeypatch):
    src = tmp_path / "data/downloads/creditcardfraud.zip"
    src.parent.mkdir(parents=True)
    with ZipFile(src, "w") as archive:
        archive.writestr("creditcard.csv", "Time,V1,Amount,Class\n1,2,3,0\n")
    monkeypatch.setattr(prepare_data, "_download", lambda *_: pytest.fail("unexpected download"))
    frame = prepare_data._raw_frame("credit_card_fraud", tmp_path, tmp_path)
    assert list(frame.columns) == ["V1", "Amount", "Class"]
    assert src.exists()


def test_access_denied_stops_without_mirror_or_credentials(tmp_path, monkeypatch):
    calls = []

    def deny(request, timeout):
        calls.append(request.full_url)
        assert not request.has_header("Authorization")
        raise prepare_data.HTTPError(request.full_url, 403, "Access denied", {}, None)

    monkeypatch.setattr(prepare_data, "urlopen", deny)
    with pytest.raises(RuntimeError, match="creditcardfraud.zip"):
        prepare_data._raw_frame("credit_card_fraud", tmp_path, tmp_path)
    assert calls == ["https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"]
    assert not list(tmp_path.iterdir())


def test_transfer_retries_a_short_read_without_appending_partial_bytes(tmp_path, monkeypatch):
    url = "https://archive.ics.uci.edu/static/public/54/data.csv"
    responses = iter([b"abc", b"abcdef"])

    def open_sample(request, timeout):
        assert request.full_url == url
        response = BytesIO(next(responses))
        response.geturl = lambda: url
        response.headers = Message()
        response.headers["Content-Length"] = "6"
        return response

    monkeypatch.setattr(prepare_data, "urlopen", open_sample)
    monkeypatch.setattr(prepare_data, "sleep", lambda _: None)
    dest = tmp_path / "example.csv"
    prepare_data._download(url, dest)
    assert dest.read_bytes() == b"abcdef"


def test_prepare_data_matches_statsmodels_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_data, "RAW_SIX", ())
    prepare_data.prepare_data(tmp_path)
    for name, (_, expected) in prepare_data.STATSMODELS_FOUR.items():
        data = tmp_path / "data/statsmodels/datasets" / name / f"{name}.csv"
        assert sha256(data.read_bytes()).hexdigest() == expected


def test_quota_preserves_all_pair_ties():
    pairs = sorted((1 << i) | (1 << j) for i, j in combinations(range(8), 2))
    choices = _quota_choices([0.5] * 256, [0.5] * 256)
    assert len(choices) == 6
    assert all(selected == pairs for selected in choices.values())


def test_supplementary_rejects_modified_lock(tmp_path):
    (tmp_path / "lock.json").write_bytes(b"{}")
    (tmp_path / "lock.sha256").write_text(sha256(b"other").hexdigest())
    with pytest.raises(ValueError, match="checksum"):
        list(iter_locked_panels(tmp_path, tmp_path))


def test_cross_reference_reuses_the_paired_simulation():
    references = []
    for seed in (900000, 900001):
        per_seed = []
        main = run_sim_a_seed(seed, (0.95,), reference_rows=per_seed)
        costs = {row["metric"]: row["all"] for row in main}
        for row in per_seed:
            if row["target"] == "G":
                assert row["G_all"] == pytest.approx(costs[row["metric"]], abs=1e-12)
        references.extend(per_seed)
    summary = summarize_references(references)
    assert len(summary) == 6
    for row in summary:
        assert row["wins"] + row["ties"] + row["losses"] == row["n"] == 2
        assert row["H_minus_G"] == pytest.approx(row["H_all"] - row["G_all"])


def test_verify_results_handles_whitespace_and_flags_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULT_DIR", tmp_path)
    reference = {"example.tex": sha256(b"All & 8.62").hexdigest()}
    monkeypatch.setattr(run, "TABLE_SHA256", reference)
    path = tmp_path / "experiment_results.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("summary/example.tex", "  All   & 8.62\r\n")
    run.verify_results()
    with ZipFile(path, "w") as archive:
        archive.writestr("summary/example.tex", "All & 9.27\n")
    with pytest.raises(SystemExit, match="example.tex differs"):
        run.verify_results()


@pytest.mark.parametrize("field,other,reason", [
    ("folds_sha256", "another split", "fold assignments"),
    ("group_names", [["y"], ["x"]], "feature groups"),
    ("fit_median", 0.8, "cohort cutoff"),
])
def test_external_rejects_an_incompatible_panel(field, other, reason):
    meta = dict(folds_sha256="original", group_names=[["x"], ["y"]], fit_median=0.5)
    panel = SimpleNamespace(task_id="example", fold_id=0, **meta)
    check_panel_alignment(panel, meta)
    with pytest.raises(ValueError, match=reason):
        check_panel_alignment(panel, {**meta, field: other})


def test_verify_results_requires_archive_and_all_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULT_DIR", tmp_path)
    with pytest.raises(SystemExit, match="experiment_results.zip"):
        run.verify_results()
    with ZipFile(tmp_path / "experiment_results.zip", "w") as archive:
        archive.writestr("diagnostics/example.txt", "unrelated")
    with pytest.raises(SystemExit, match="Missing summary/external-baselines.tex"):
        run.verify_results()
