"""Acquisition, verification and loading of the two study datasets.

Downloads are stored under ``data/raw`` and verified against the SHA-256 sums
recorded in ``data/raw/SHA256SUMS``. Loading is stateless: nothing is fitted
or imputed here.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

from ceng463 import config

CHECKSUM_FILE: Path = config.DATA_RAW / "SHA256SUMS"


def sha256_of(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_checksums() -> dict[str, str]:
    """Return the recorded ``file name -> SHA-256`` mapping (empty if none yet)."""
    if not CHECKSUM_FILE.exists():
        return {}
    sums: dict[str, str] = {}
    for line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().lstrip("*")] = digest
    return sums


def _write_checksums(sums: dict[str, str]) -> None:
    lines = [f"{digest}  {name}" for name, digest in sorted(sums.items())]
    CHECKSUM_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_file(url: str, name: str) -> Path:
    """Download ``url`` to ``data/raw/<name>`` if absent and verify its checksum.

    The first download records the digest; later calls compare against it, so a
    silently changed upstream file is detected instead of analysed.

    Raises
    ------
    ValueError
        If a recorded checksum does not match the file on disk.

    """
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    destination = config.DATA_RAW / name
    if not destination.exists():
        urllib.request.urlretrieve(url, destination)  # noqa: S310 - fixed https URLs
    digest = sha256_of(destination)
    sums = read_checksums()
    if name in sums and sums[name] != digest:
        msg = f"{name}: checksum {digest} differs from the recorded {sums[name]}"
        raise ValueError(msg)
    if name not in sums:
        sums[name] = digest
        _write_checksums(sums)
    return destination


def _require(condition: bool, message: str) -> None:
    """Raise ``ValueError`` when a documented dataset property does not hold."""
    if not condition:
        raise ValueError(message)


def load_support2(path: Path | None = None) -> pd.DataFrame:
    """Load the raw SUPPORT2 file and verify its documented structure."""
    path = path or ensure_file(config.SUPPORT2_URL, config.SUPPORT2_FILE)
    frame = pd.read_csv(path)
    _require(frame.shape == (9105, 48), f"unexpected SUPPORT2 shape {frame.shape}")
    _require(int(frame["hospdead"].sum()) == 2360, "unexpected number of in-hospital deaths")
    _require(not frame.duplicated().any(), "SUPPORT2 contains duplicated rows")
    return frame


def load_ames(path: Path | None = None) -> pd.DataFrame:
    """Load ``AmesHousing.txt`` keeping structural ``NA`` labels distinct from missing cells.

    The file uses the literal string ``NA`` for categories such as "no garage".
    Pandas would read these as missing values, so only empty cells are treated
    as missing.
    """
    path = path or ensure_file(config.AMES_URL, config.AMES_FILE)
    frame = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""])
    _require(frame.shape == (2930, 82), f"unexpected Ames shape {frame.shape}")
    return frame
