"""Read daily ZIP archives and stream internal CSV rows in chunks."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import IO

import pandas as pd


def enumerate_zip_paths(root: Path, glob_pattern: str = "**/*.zip") -> list[Path]:
    """
    List all ZIP files under root matching glob_pattern.

    Uses recursive ``rglob("*.zip")`` when pattern is the default ``**/*.zip``.
    Sorted for deterministic runs.
    """
    if not root.exists():
        return []
    if glob_pattern in ("**/*.zip", "**\\*.zip"):
        paths = sorted(root.rglob("*.zip"))
    else:
        paths = sorted(root.glob(glob_pattern))
    return [p for p in paths if p.is_file() and p.suffix.lower() == ".zip"]


def iter_csv_names_in_zip(zip_path: Path) -> list[str]:
    """
    Return member names ending in .csv inside the archive (posix-style names).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        return sorted(
            n for n in zf.namelist() if n.lower().endswith(".csv") and not n.endswith("/")
        )


def _open_csv_member(zf: zipfile.ZipFile, csv_name: str) -> IO[bytes]:
    """Open a CSV member; raise FileNotFoundError if missing."""
    try:
        return zf.open(csv_name, "r")
    except KeyError as e:
        raise FileNotFoundError(f"CSV member not in zip: {csv_name}") from e


def read_zip_csv_chunks(
    zip_path: Path,
    csv_name: str | None = None,
    usecols: list[str] | None = None,
    chunksize: int = 100_000,
    **read_csv_kw: object,
) -> Iterator[pd.DataFrame]:
    """
    Yield DataFrame chunks from the first (or named) CSV inside zip_path.

    Parameters
    ----------
    zip_path:
        Path to a .zip file.
    csv_name:
        Member path inside the ZIP; if None, uses the first .csv lexicographically.
    usecols:
        Passed to pandas.read_csv.
    chunksize:
        Number of rows per chunk. Offline pipeline should pass ``read.chunk_rows``
        from config; the default here is only a library fallback.
    **read_csv_kw:
        Extra arguments to pandas.read_csv (e.g. sep, dtype).
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = sorted(
            n for n in zf.namelist() if n.lower().endswith(".csv") and not n.endswith("/")
        )
        if not names:
            return
        chosen = csv_name if csv_name else names[0]
        if chosen not in zf.namelist():
            raise FileNotFoundError(f"No such CSV in {zip_path}: {chosen}")
        fp = _open_csv_member(zf, chosen)
        try:
            reader = pd.read_csv(
                fp,
                chunksize=chunksize,
                usecols=usecols,
                **read_csv_kw,  # type: ignore[arg-type]
            )
            for chunk in reader:
                yield chunk
        finally:
            fp.close()


def first_csv_name(zip_path: Path) -> str | None:
    """Return first CSV member name or None."""
    names = iter_csv_names_in_zip(zip_path)
    return names[0] if names else None
