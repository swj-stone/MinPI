"""Check output isolation, packaging and cache reuse without fitting models."""

from hashlib import sha256
import json
import zipfile

from experiment import paths, run
from experiment.fit_subsets import _is_cached


def test_output_directories_are_isolated():
    assert paths.RESULT_DIR == paths.ROOT / "result"
    assert all(folder.parent == paths.RESULT_DIR for folder in run.RESULT_FOLDERS)
    assert paths.SMOKE_DIR.parent == paths.RESULT_DIR
    assert paths.SMOKE_DIR not in run.RESULT_FOLDERS
    assert paths.SUMMARY_DIR in run.RESULT_FOLDERS
    assert paths.SUPPLEMENTARY_DIR in run.RESULT_FOLDERS
    assert paths.RESULT_DIR / "ablation" in run.RESULT_FOLDERS
    assert paths.RESULT_DIR / "bounds" in run.RESULT_FOLDERS


def test_report_runs_analyses_before_building_tables(monkeypatch):
    calls = []
    monkeypatch.setattr(run, "run_module", calls.append)
    monkeypatch.setattr(run.sys, "argv", ["experiment", "report"])
    run.main()
    assert calls == [
        "reports.ablation", "reports.transfer_bounds", "reports.proxy_strength", "reports.summary"
    ]
    assert {"ablation.tex", "transfer.tex", "strength.tex"} <= run.TABLE_SHA256.keys()
    assert len(run.TABLE_SHA256) == 14


def test_package_excludes_datasets_smoke_tests_and_previous_archive(tmp_path, monkeypatch):
    root = tmp_path / "result"
    folders = tuple(root / folder.name for folder in run.RESULT_FOLDERS)
    monkeypatch.setattr(run, "RESULT_DIR", root)
    monkeypatch.setattr(run, "RESULT_FOLDERS", folders)
    for folder in (*folders, root / "smoke", tmp_path / "data/raw", tmp_path / "data/downloads"):
        folder.mkdir(parents=True)
        (folder / "example.csv").write_bytes(b"test")
    (folders[0] / "unfinished.tmp").write_bytes(b"partial")
    run.package_results()
    with zipfile.ZipFile(run.package_results()) as bundle:
        assert set(bundle.namelist()) == {
            f"{folder.name}/example.csv" for folder in folders
        }
        assert bundle.testzip() is None


def test_score_cache_checks_sampling_and_content(tmp_path):
    stem = "credit_card_fraud-0.json"
    validation = tmp_path / "validation" / stem
    external = tmp_path / "external" / stem
    validation.parent.mkdir()
    external.parent.mkdir()
    validation.write_text(json.dumps({"meta": {"sampling": "stratified_1_to_4"}}))
    digest = sha256(validation.read_bytes()).hexdigest()
    external.write_text(json.dumps({"validation_sha256": digest}))
    assert _is_cached(tmp_path, "credit_card_fraud", 0, 4)
    assert not _is_cached(tmp_path, "credit_card_fraud", 0, 2)
    validation.write_text("{}")
    assert not _is_cached(tmp_path, "credit_card_fraud", 0, 4)
