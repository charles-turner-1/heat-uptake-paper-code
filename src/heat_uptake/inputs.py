"""Input data: download and verify GLODAP, read the GO-SHIP list and cruise dates."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from heat_uptake import config


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch for {path}: expected {expected}, got {actual}")


def download_glodap(dest_dir: Path | None = None, url: str = config.GLODAP_URL) -> Path:
    """Download and unzip the GLODAPv2.2023 merged master file; verify its checksum.

    Does nothing if a verified copy already exists.
    """
    dest_dir = dest_dir or config.raw_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / config.GLODAP_CSV
    if target.exists():
        verify(target, config.GLODAP_SHA256)
        return target
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "glodap.zip"
        with urllib.request.urlopen(url) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive) as zf:
            member = next(n for n in zf.namelist() if n.endswith(config.GLODAP_CSV))
            with zf.open(member) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
    verify(target, config.GLODAP_SHA256)
    return target


def goship_expocodes(path: Path | None = None) -> set[str]:
    """Expocodes of the GO-SHIP cruises (the paper's dataset)."""
    path = path or config.data_dir() / "goship_expocodes.csv"
    verify(path, config.GOSHIP_EXPOCODES_SHA256)
    return set(pd.read_csv(path).iloc[:, 0].astype(str))


def cruise_dates(glodap_csv: Path | None = None) -> pd.Series:
    """Mean decimal year of every GLODAP cruise, indexed by expocode.

    decimal year = year + (month - 1) / 12 + (day - 1) / 365.25, averaged over all of the cruise's
    bottles. Each occupation's trend time is its cruise's mean date.
    """
    glodap_csv = glodap_csv or config.raw_dir() / config.GLODAP_CSV
    df = pd.read_csv(glodap_csv, usecols=["G2expocode", "G2year", "G2month", "G2day"])
    decimal = df["G2year"] + (df["G2month"] - 1) / 12 + (df["G2day"] - 1) / 365.25
    return decimal.groupby(df["G2expocode"].astype(str)).mean().rename("decimal_year")
