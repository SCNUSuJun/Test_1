"""Per-MMSI rolling window of canonical state for online inference."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque

import numpy as np
import numpy.typing as npt
import pandas as pd

from rstpm.domain import constants as C


@dataclass
class BufferRow:
    """One AIS sample in buffer (canonical columns + timestamp)."""

    timestamp: pd.Timestamp
    state: npt.NDArray[np.float64]  # shape (4,) LON,LAT,SOG,COG


def _row_state_from_series(row: pd.Series) -> npt.NDArray[np.float64]:
    return np.array(
        [float(row[C.COL_LON]), float(row[C.COL_LAT]), float(row[C.COL_SOG]), float(row[C.COL_COG])],
        dtype=np.float64,
    )


class OnlineBuffer:
    """
    Maintain time-ordered deque per MMSI, max length ``maxlen``.

    Inserts preserve monotonic order by timestamp; out-of-order records are appended
    then the deque is sorted lazily on window extraction (small maxlen).
    """

    def __init__(self, maxlen: int) -> None:
        self.maxlen = int(maxlen)
        self._buffers: dict[Any, Deque[BufferRow]] = defaultdict(lambda: deque(maxlen=self.maxlen))

    def clear_mmsi(self, mmsi: Any) -> None:
        if mmsi in self._buffers:
            del self._buffers[mmsi]

    def push_row(self, row: pd.Series) -> None:
        """Append one normalized-row-like record (must include MMSI, TIMESTAMP, LON..COG)."""
        mmsi = row[C.COL_MMSI]
        ts = pd.Timestamp(row[C.COL_TIMESTAMP])
        st = _row_state_from_series(row)
        buf = self._buffers[mmsi]
        buf.append(BufferRow(timestamp=ts, state=st))
        while len(buf) > self.maxlen:
            buf.popleft()

    def window_array(self, mmsi: Any) -> tuple[npt.NDArray[np.float64] | None, list[pd.Timestamp]]:
        """
        Return ``(T, 4)`` raw states oldest->newest and parallel timestamps.

        If fewer than ``maxlen`` points, returns ``None`` (caller should not predict yet).
        """
        buf = self._buffers.get(mmsi)
        if not buf or len(buf) < self.maxlen:
            return None, []
        rows = sorted(buf, key=lambda r: r.timestamp)
        arr = np.stack([r.state for r in rows], axis=0)
        ts = [r.timestamp for r in rows]
        return arr.astype(np.float64), ts

    def ready(self, mmsi: Any) -> bool:
        buf = self._buffers.get(mmsi)
        return buf is not None and len(buf) >= self.maxlen
