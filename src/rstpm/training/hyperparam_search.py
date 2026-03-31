"""Grid search over batch size, hidden units, and optional window length (must match npz)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from rstpm.training.trainer import TrainResult, train_one_cluster


@dataclass
class SearchTrial:
    batch_size: int
    hidden_size: int
    window_length: int | None
    result: TrainResult | None
    error: str | None = None


def basic_grid_search(
    project_root: Path,
    cfg: dict[str, Any],
    store: Any,
    region_id: str,
    partition: str,
    cluster_id: int,
    model_type: str,
    batch_sizes: list[int],
    hidden_sizes: list[int],
    window_lengths: list[int] | None = None,
    train_fn: Callable[..., TrainResult] | None = None,
) -> list[SearchTrial]:
    """
    For each (batch_size, hidden_size) train one cluster.

    If ``window_lengths`` is non-empty, each value must equal the second dimension of
    ``cluster_{id}_train.npz`` or a ``ValueError`` is recorded for that trial.
    """
    train_fn = train_fn or train_one_cluster
    from rstpm.domain.enums import ArtifactKind

    ds_path = store.partition_dir(ArtifactKind.DATASETS, region_id, partition)
    train_p = ds_path / f"cluster_{cluster_id}_train.npz"
    if not train_p.is_file():
        return [SearchTrial(-1, -1, None, None, error=f"missing {train_p}")]
    X = np.load(train_p)["X"]
    w_npz = int(X.shape[1])

    trials: list[SearchTrial] = []
    w_list = window_lengths if window_lengths else [None]
    for wl in w_list:
        if wl is not None and int(wl) != w_npz:
            trials.append(
                SearchTrial(
                    batch_size=-1,
                    hidden_size=-1,
                    window_length=int(wl),
                    result=None,
                    error=f"window_length {wl} != npz window {w_npz}; rebuild datasets",
                )
            )
            continue
        for bs in batch_sizes:
            for hs in hidden_sizes:
                try:
                    r = train_fn(
                        project_root,
                        cfg,
                        store,
                        region_id,
                        partition,
                        cluster_id,
                        model_type,  # type: ignore[arg-type]
                        hidden_size=int(hs),
                        batch_size=int(bs),
                    )
                    trials.append(SearchTrial(bs, hs, wl, r, None))
                except Exception as e:  # noqa: BLE001
                    trials.append(SearchTrial(bs, hs, wl, None, error=str(e)))
    return trials
