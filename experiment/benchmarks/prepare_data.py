"""Prepare MinPI datasets locally from the official sources listed by --list."""

from __future__ import annotations

import argparse
from hashlib import file_digest
from http.client import IncompleteRead
from importlib.resources import files
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, is_zipfile

import numpy as np
import pandas as pd
import yaml

from experiment.benchmarks.protocol import (
    ALL_TASKS,
    RAW_SIX,
    SKLEARN_FOUR,
    STATSMODELS_FOUR,
    load_unified_task,
)
from experiment.paths import ROOT

UCI_IDS = {"abalone": 1, "isolet": 54, "spambase": 94, "gisette": 170, "madelon": 171}
UCI = "https://archive.ics.uci.edu"
FRAUD_PAGE = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
FRAUD_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/mlg-ulb/creditcardfraud"


def source_page(name: str) -> str:
    if name in UCI_IDS:
        return f"{UCI}/dataset/{UCI_IDS[name]}/{name}"
    if name == "credit_card_fraud":
        return FRAUD_PAGE
    if name in SKLEARN_FOUR:
        return f"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_{name}.html"
    if name in STATSMODELS_FOUR:
        return f"https://www.statsmodels.org/stable/datasets/generated/{name}.html"
    raise ValueError(f"Unknown dataset: {name}")


def _download(url: str, dest: Path) -> None:
    """Stream a public file without credentials or automatic acceptance of terms."""
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "MinPI dataset downloader/1.0"})
            with urlopen(request, timeout=240) as response, dest.open("wb") as output:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Expected a secure dataset URL")
                if response.headers.get_content_type() == "text/html":
                    raise BadZipFile("The provider returned an access page")
                length = int(response.headers.get("Content-Length", 0))
                mib = 1024 * 1024
                total = f" of {length / mib:.1f} MiB" if length else ""
                next_update = 10 * mib
                while chunk := response.read(mib):
                    output.write(chunk)
                    if output.tell() >= next_update:
                        print(f"  Received {output.tell() // mib} MiB{total}", flush=True)
                        next_update += 10 * mib
                if length and output.tell() < length:
                    raise IncompleteRead(b"", length - output.tell())
            if dest.suffix == ".zip" and not is_zipfile(dest):
                raise BadZipFile("The provider did not return a ZIP archive")
            return
        except HTTPError as exc:
            if exc.code not in (408, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, TimeoutError, IncompleteRead, ConnectionError):
            if attempt == 2:
                raise
        print(f"  Transfer interrupted. Retrying ({attempt + 2}/3).", flush=True)
        sleep(2**attempt)


def _raw_frame(name: str, root: Path, work: Path) -> pd.DataFrame:
    """Use a local provider file or download it directly to scratch space."""
    if name == "credit_card_fraud":
        url, filename = FRAUD_DOWNLOAD, "creditcardfraud.zip"
    elif name == "isolet":
        url, filename = f"{UCI}/static/public/{UCI_IDS[name]}/data.csv", "isolet.csv"
    else:
        filename = f"{name}.zip"
        url = f"{UCI}/static/public/{UCI_IDS[name]}/{filename}"

    local = root / "data" / "downloads" / filename
    source = local if local.is_file() else work / f"source-{filename}"
    try:
        if source != local:
            print(f"  Downloading from {source_page(name)}", flush=True)
            _download(url, source)
        if name == "isolet":
            df = pd.read_csv(source)
            df.columns = [f"f{i}" for i in range(1, 618)] + ["letter"]
            # The benchmark uses lexicographic class order (1, 10, 11, ...).
            labels = sorted(range(1, 27), key=str)
            df["letter"] = df["letter"].map({value: i for i, value in enumerate(labels)})
            return df
        with ZipFile(source) as archive:
            return _convert(name, archive)
    except (HTTPError, URLError, IncompleteRead, TimeoutError, ConnectionError, BadZipFile, KeyError) as exc:
        raise RuntimeError(
            f"Could not read the official {name} download ({exc}). "
            f"Review the provider's access terms at {source_page(name)}. "
            f"If permitted, place the original file at {local} and rerun."
        ) from exc
    finally:
        if source != local:
            source.unlink(missing_ok=True)


def _challenge_data(archive: ZipFile, name: str, dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the two labelled splits in the UCI feature selection challenge archives."""
    prefix = f"{name.upper()}/{name}"

    def read(member: str) -> np.ndarray:
        with archive.open(member) as stream:
            return np.loadtxt(stream, dtype=dtype)

    train = read(f"{prefix}_train.data")
    valid = read(f"{prefix}_valid.data")
    labels = np.concatenate([read(f"{prefix}_train.labels"), read(f"{name}_valid.labels")])
    return train, valid, labels


def _gisette_frame(archive: ZipFile) -> pd.DataFrame:
    """Recreate the registered scaled, shuffled rows from UCI's two labelled splits."""
    train, valid, labels = _challenge_data(archive, "gisette", np.int16)

    # Scale by the training maxima. Columns absent in training stay zero there
    # and use their own validation maximum if they appear in that split.
    train_max = train.max(axis=0)
    valid_max = np.where(train_max > 0, train_max, valid.max(axis=0))
    # The snapshot uses LIBSVM's six significant digits, then six decimal
    # places rounded half away from zero. Tabulate once per distinct maximum.
    scale = np.zeros((1000, 1000))
    for maximum in np.unique(valid_max[valid_max > 0]):
        values = 2 * np.arange(1000) / maximum - 1
        rounded = np.array([float(f"{value:.6g}") for value in values])
        scale[maximum] = np.sign(rounded) * np.floor(np.abs(rounded) * 1e6 + 0.5) / 1e6

    order = np.random.default_rng(42).permutation(len(labels))
    limits = np.where(order[:, None] < len(train), train_max, valid_max)
    values = scale[limits, np.vstack([train, valid])[order]]
    df = pd.DataFrame(values, columns=[f"f{i}" for i in range(1, values.shape[1] + 1)])
    df["label"] = (labels[order] > 0).astype(int)
    return df


def _convert(name: str, archive: ZipFile) -> pd.DataFrame:
    """Read only named files, preserving the column and class order used by MinPI."""
    if name == "abalone":
        columns = [
            "Sex", "Length", "Diameter", "Height", "Whole weight",
            "Shucked weight", "Viscera weight", "Shell weight", "Rings",
        ]
        with archive.open("abalone.data") as stream:
            df = pd.read_csv(stream, names=columns)
        df["Sex"] = df["Sex"].map({"F": 0, "I": 1, "M": 2}).astype(int)
        return df
    if name == "gisette":
        return _gisette_frame(archive)
    if name == "madelon":
        train, valid, labels = _challenge_data(archive, "madelon", float)
        df = pd.DataFrame(np.vstack([train, valid]), columns=[f"f{i}" for i in range(1, 501)])
        df["label"] = (labels == -1).astype(int)
        return df
    if name == "credit_card_fraud":
        with archive.open("creditcard.csv") as stream:
            return pd.read_csv(stream).drop(columns=["Time"])
    if name == "spambase":
        words = (
            "make address all 3d our over remove internet order mail receive will "
            "people report addresses free business email you credit your font 000 "
            "money hp hpl george 650 lab labs telnet 857 data 415 85 technology "
            "1999 parts pm direct cs meeting original project re edu table conference"
        )
        with archive.open("spambase.data") as stream:
            df = pd.read_csv(stream, header=None)
        df.columns = (
            [f"word_freq_{word}" for word in words.split()]
            + [f"char_freq_{char}" for char in ";([!$#"]
            + [f"capital_run_length_{stat}" for stat in ("average", "longest", "total")]
            + ["is_spam"]
        )
        return df

    raise ValueError(f"Unknown raw dataset: {name}")


def _verify(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular CSV at {path}")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")


def _publish(source: Path, destination: Path) -> None:
    """Copy across filesystems without overwriting an existing snapshot."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream:
        output = destination.open("xb")
        try:
            with output:
                copyfileobj(stream, output)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise


def prepare_data(root: Path = ROOT, *, only: set[str] | None = None) -> None:
    """Check all existing files, then publish each new CSV once its digest matches."""
    snapshots = {}
    for name in RAW_SIX:
        if only is not None and name not in only:
            continue
        config = root / "configs" / f"{name}.yaml"
        spec = yaml.safe_load(config.read_text(encoding="utf-8"))["dataset"]
        path = Path(spec["raw_path"])
        if path != Path("data/raw") / f"{name}.csv":
            raise ValueError(f"Unexpected CSV path in {config}: {path}")
        snapshots[name] = (root / path, spec["raw_sha256"])
    for name, (_, digest) in STATSMODELS_FOUR.items():
        if only is not None and name not in only:
            continue
        path = root / "data/statsmodels/datasets" / name / f"{name}.csv"
        snapshots[name] = (path, digest)

    missing = {}
    for name, (path, digest) in snapshots.items():
        if path.exists() or path.is_symlink():
            _verify(path, digest)
        else:
            missing[name] = (path, digest)

    if missing:
        (root / "tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=root / "tmp") as work:
            for name, (path, digest) in missing.items():
                print(f"Preparing {name}", flush=True)
                staged = Path(work) / path.name
                if name in RAW_SIX:
                    _raw_frame(name, root, Path(work)).to_csv(staged, index=False, lineterminator="\r\n")
                else:
                    raw = files("statsmodels").joinpath("datasets", name, path.name).read_bytes()
                    staged.write_bytes(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
                _verify(staged, digest)
                _publish(staged, path)
                staged.unlink()
    if snapshots:
        print(f"Verified {len(snapshots)} CSVs ({len(missing)} created).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Show source and access pages without downloading")
    mode.add_argument("--only", nargs="+", choices=ALL_TASKS, metavar="NAME", help="Prepare selected datasets")
    args = parser.parse_args()
    if args.list:
        for name in ALL_TASKS:
            print(f"{name:18} {source_page(name)}")
        return
    selected = set(args.only or ALL_TASKS)
    try:
        prepare_data(only=selected)
        for name in SKLEARN_FOUR:
            if name in selected:
                load_unified_task(name)
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Datasets ready: {len(selected)}. Data stays on this machine.")


if __name__ == "__main__":
    main()
