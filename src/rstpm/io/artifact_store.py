"""Read/write Parquet and JSON artifacts under a versioned folder layout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rstpm.domain.enums import ArtifactKind
from rstpm.utils.io_utils import ensure_dir


@dataclass
class ArtifactStore:
    """
    Resolve paths and persist tabular artifacts (Parquet) and small JSON sidecars.

    Layout matches ``data_contracts/artifact_spec.md``.
    """

    artifacts_root: Path

    def partition_dir(self, kind: ArtifactKind, region_id: str, date_partition: str) -> Path:
        """Directory for one (kind, region, date) partition."""
        return self.artifacts_root / kind.value / region_id / date_partition

    def parquet_path(self, kind: ArtifactKind, region_id: str, date_partition: str, filename: str) -> Path:
        """Full path to a parquet file inside a partition."""
        return self.partition_dir(kind, region_id, date_partition) / filename

    def write_parquet(
        self,
        df: pd.DataFrame,
        kind: ArtifactKind,
        region_id: str,
        date_partition: str,
        filename: str = "part.parquet",
        **to_parquet_kw: Any,
    ) -> Path:
        """Write DataFrame to Parquet; create parent dirs."""
        path = self.parquet_path(kind, region_id, date_partition, filename)
        ensure_dir(path.parent)
        df.to_parquet(path, index=False, **to_parquet_kw)
        return path

    def read_parquet(
        self,
        kind: ArtifactKind,
        region_id: str,
        date_partition: str,
        filename: str = "part.parquet",
        **read_parquet_kw: Any,
    ) -> pd.DataFrame:
        """Load Parquet from a partition."""
        path = self.parquet_path(kind, region_id, date_partition, filename)
        return pd.read_parquet(path, **read_parquet_kw)

    def write_json(
        self,
        obj: Any,
        kind: ArtifactKind,
        region_id: str,
        date_partition: str,
        filename: str = "manifest.json",
    ) -> Path:
        """Write JSON-serializable object (utf-8)."""
        path = self.partition_dir(kind, region_id, date_partition) / filename
        ensure_dir(path.parent)
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        return path

    def read_json(
        self,
        kind: ArtifactKind,
        region_id: str,
        date_partition: str,
        filename: str = "manifest.json",
    ) -> Any:
        """Load JSON object."""
        path = self.partition_dir(kind, region_id, date_partition) / filename
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def region_level_path(self, kind: ArtifactKind, region_id: str, filename: str) -> Path:
        """Path under ``{artifacts_root}/{kind}/{region_id}/{filename}`` (no date partition)."""
        return self.artifacts_root / kind.value / region_id / filename

    def write_region_level_parquet(
        self,
        df: pd.DataFrame,
        kind: ArtifactKind,
        region_id: str,
        filename: str,
        **to_parquet_kw: Any,
    ) -> Path:
        """Write Parquet directly under region (跨日合并产物，正式方案 §5.3)."""
        path = self.region_level_path(kind, region_id, filename)
        ensure_dir(path.parent)
        df.to_parquet(path, index=False, **to_parquet_kw)
        return path

    def read_region_level_parquet(
        self,
        kind: ArtifactKind,
        region_id: str,
        filename: str,
        **read_parquet_kw: Any,
    ) -> pd.DataFrame:
        """Load Parquet from region-level path."""
        path = self.region_level_path(kind, region_id, filename)
        return pd.read_parquet(path, **read_parquet_kw)

    def write_region_level_json(
        self,
        obj: Any,
        kind: ArtifactKind,
        region_id: str,
        filename: str,
    ) -> Path:
        path = self.region_level_path(kind, region_id, filename)
        ensure_dir(path.parent)
        with path.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        return path
