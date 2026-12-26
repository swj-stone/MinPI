"""Run MinPI benchmark experiments and generate reports."""

from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

# Allow both "python -m experiment" and "python experiment/run.py".
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment.paths import (
    BASELINES_DIR,
    DIAGNOSTICS_DIR,
    EVALUATION_DIR,
    SUMMARY_DIR,
    RESULT_DIR,
    ROOT,
    SCORES_DIR,
    SIMULATIONS_DIR,
    SMOKE_DIR,
    SUPPLEMENTARY_DIR,
)

COMMANDS = {
    "prepare-data": "Prepare all 14 datasets from official sources and check local inputs",
    "check": "Verify Python dependencies and the 14 datasets",
    "smoke": "Run three small tasks and six seeds in result/smoke",
    "audit": "Fit just the empty and full models to check task suitability",
    "fit": "Fit and cache subset scores",
    "evaluate": "Lock validation decisions and evaluate deletion and nomination rules",
    "supplementary": "Compute threshold sensitivity and alternative withdrawal references",
    "simulate": "Run the paired simulations",
    "diagnostics": "Render diagnostic plots and tables",
    "external": "Compare SBE, PFI and ShapG with the proposed rules",
    "report": "Generate summary tables and figures in result/summary",
    "package": "Bundle the available results, excluding smoke tests",
    "verify": "Verify the 14 summary tables in the results archive",
    "all": "Run the full pipeline including external baselines and reports",
}
STAGE_ALIASES = {
    "stage1": "fit",
    "stage2": "evaluate",
    "stage3": "simulate",
    "stage4": "diagnostics",
}
CORE_IMPORTS = (
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "lightgbm",
    "matplotlib",
    "yaml",
    "joblib",
    "threadpoolctl",
)
BASELINE_IMPORTS = ("networkx", "loguru", "shapG")
RESULT_FOLDERS = (
    SCORES_DIR,
    EVALUATION_DIR,
    SIMULATIONS_DIR,
    SUPPLEMENTARY_DIR,
    BASELINES_DIR,
    DIAGNOSTICS_DIR,
    SUMMARY_DIR,
    RESULT_DIR / "ablation",
    RESULT_DIR / "bounds",
)
# Reference checksums for the 11-task run with matching folds for all baselines.
# Hash UTF-8 table tokens with one space between them to ignore layout differences.
TABLE_SHA256 = {
    "ablation.tex": "854d813d206819fa902a037181c9b463c70ac5a2be52310a40f0bfe985d45f73",
    "compare-ref.tex": "8eb60c7caacbbece6d045722c5aee9555029ac105e3d587c23e4dd6cc8cb08b5",
    "detail-joint.tex": "964b1d289011aff96f0893200fc03836c60edc01250d431aa06083ac7afaec72",
    "detail-nomination.tex": "bb21714bb01261e1fcf389e1c7edbd4132ed226cfd07efc60dbe0d425ee19da0",
    "external-baselines.tex": "ac6708489b985616c5f9dda4f028fae9a9cf6d76ee84c0595a7f0eadb68df2c2",
    "parts.tex": "73ca85a731764acf35d467bf6290c4e163611f36f199c32b35deceea11792dbe",
    "quotas.tex": "21fd61ead275f9a8a457e542e41e060e26f7c091d52a41328fd7d9dc2758c199",
    "rows-joint.tex": "8f618d6f58ab9728a7f26adb22ae5d094bd516d9f5738b09630cf2d79df468af",
    "rows-nomination.tex": "7be9c06c3ba0846c3780444f5f0000efb70addcde358ab2af4d195a9c2c657ef",
    "simulation.tex": "447e86dc9986bc9b7285a98911df98682eaa4fc7b433530f6eb9e9c06039bf0a",
    "strength.tex": "085d6863fba4fd0a6c8f17cb1a3418afdb14862be1cc99c6ae155e587e1bab99",
    "tasks.tex": "9d446049768f3aec3c3ce2cb84d8c249e3b3be0bfe08562ff1a35594490f61f4",
    "transfer.tex": "830c74419fe9b35ed33e5c8196080832f53d1ed2dc20a61c60be4e7fa8ff4086",
    "triple.tex": "e1524e72214dbbff78a921825e76408c1d132fc2ec56d36224b429feec27ee27"
}


def run_module(name: str, *args: str | Path) -> None:
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        "-m",
        f"experiment.{name}",
        *map(str, args),
    ]
    print(">", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def check_imports(names: tuple[str, ...], *, required: bool = True) -> None:
    errors = []
    for name in names:
        try:
            importlib.import_module(name)
        except (ImportError, OSError) as exc:
            errors.append(f"{name} ({exc})")
    if errors:
        message = (
            ", ".join(errors)
            + "\nInstall dependencies with python -m pip install -r requirements.txt"
        )
        if required:
            raise SystemExit("Missing experiment dependencies: " + message)
        print("External baselines are unavailable: " + message, file=sys.stderr)


def check_environment(fraud_ratio: int) -> None:
    check_imports(CORE_IMPORTS)
    from experiment.benchmarks.protocol import ALL_TASKS, load_unified_task

    for task in ALL_TASKS:
        x, y, _, info = load_unified_task(task, fraud_neg_ratio=fraud_ratio)
        print(
            f"  {task:<18} rows={len(y):>6} columns={x.shape[1]:>4} ({info['sampling']})"
        )
    print(f"Verified {len(ALL_TASKS)} datasets.", flush=True)


def package_results() -> Path:
    files = [
        path
        for folder in RESULT_FOLDERS
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp")
    ]
    if not files:
        raise SystemExit("No results found. Run an experiment before packaging.")
    archive = RESULT_DIR / "experiment_results.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(RESULT_DIR).as_posix())
    temporary.replace(archive)
    print(f"Packaged {len(files)} files in {archive}")
    return archive


def verify_results() -> None:
    """Check the generated tables against the reference run without external files."""
    archive = RESULT_DIR / "experiment_results.zip"
    if not archive.is_file():
        raise SystemExit(f"Missing {archive}. Run python -m experiment all first.")
    errors = []
    with zipfile.ZipFile(archive) as bundle:
        entries = set(bundle.namelist())
        for filename, expected in TABLE_SHA256.items():
            key = f"{SUMMARY_DIR.name}/{filename}"
            if key not in entries:
                errors.append(f"Missing {key} in the archive")
                continue
            normalized = b" ".join(bundle.read(key).split())
            if sha256(normalized).hexdigest() != expected:
                errors.append(f"{key} differs from the reference run")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Verified {len(TABLE_SHA256)} tables in {archive}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m experiment",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(
            f"  {name:<14} {help_text}" for name, help_text in COMMANDS.items()
        ),
    )
    parser.add_argument(
        "command",
        type=lambda s: STAGE_ALIASES.get(s, s),
        choices=tuple(COMMANDS),
        metavar="COMMAND",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 4) - 1),
        help="Number of parallel worker processes",
    )
    parser.add_argument(
        "--fraud-neg-ratio",
        type=int,
        default=4,
        help="Fraud task negative-to-positive ratio",
    )
    parser.add_argument(
        "--min-n", type=int, default=350, help="Minimum size for the main task pool"
    )
    parser.add_argument(
        "--min-delta-u", type=float, default=0.02, help="Minimum mean validation gain over the intercept in at least one family"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute cached subset scores"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    start = perf_counter()
    command = args.command
    workers = ("--workers", str(args.workers))
    fraud = ("--fraud-neg-ratio", str(args.fraud_neg_ratio))
    cutoffs = ("--min-n", str(args.min_n), "--min-delta-u", str(args.min_delta_u))

    if command == "prepare-data":
        run_module("benchmarks.prepare_data")
    if command in {"external", "all", "check"}:
        check_imports(BASELINE_IMPORTS, required=command != "check")
    if command in {"check", "all"}:
        check_environment(args.fraud_neg_ratio)
    if command == "audit":
        run_module("fit_subsets", "--audit-only", *workers, *fraud)
    if command == "smoke":
        scores = SMOKE_DIR / SCORES_DIR.name
        evaluation = SMOKE_DIR / EVALUATION_DIR.name
        simulations = SMOKE_DIR / SIMULATIONS_DIR.name
        run_module(
            "fit_subsets",
            "--tasks",
            "breast_cancer",
            "diabetes",
            "wine",
            "--folds",
            "0",
            "--overwrite",
            "--out",
            scores,
            *workers,
        )
        run_module("evaluate_rules", "--scores", scores, "--out", evaluation, *cutoffs)
        run_module("simulations", "--n-seeds", "6", "--out", simulations, *workers)
        run_module(
            "reports.diagnostics",
            "--evaluation",
            evaluation,
            "--simulations",
            simulations,
            "--out",
            SMOKE_DIR / DIAGNOSTICS_DIR.name,
        )
        print(f"Smoke test passed. See {SMOKE_DIR}")
    if command in {"fit", "all"}:
        extra = ["--overwrite"] if args.overwrite else []
        run_module("fit_subsets", *workers, *fraud, *extra)
    if command in {"evaluate", "all"}:
        run_module("evaluate_rules", *cutoffs)
    if command in {"supplementary", "all"}:
        run_module("reports.supplementary")
    if command in {"simulate", "all"}:
        run_module("simulations", *workers)
    if command in {"diagnostics", "all"}:
        run_module("reports.diagnostics")
    if command in {"external", "all"}:
        run_module("baselines.compare_methods", *workers, *fraud)
    if command in {"report", "all"}:
        run_module("reports.ablation")
        run_module("reports.transfer_bounds")
        run_module("reports.proxy_strength")
        run_module("reports.summary")
    if command in {"package", "all"}:
        package_results()
    if command == "verify":
        verify_results()
    print(f"{command} finished in {perf_counter() - start:.2f}s.")


if __name__ == "__main__":
    main()
