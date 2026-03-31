"""Sinuosity-based priors for hidden size and window length; default batch 128."""

from __future__ import annotations

from typing import Any, Mapping

from rstpm.features.sinuosity import suggest_window_and_hidden

DEFAULT_BATCH_SIZE = 128


def suggest_training_hyperparams(
    sinuosity_value: float | None,
    merged_cfg: Mapping[str, Any],
) -> dict[str, int]:
    """
    Return suggested ``window_length``, ``hidden_size``, and ``batch_size``.

    Batch size defaults to ``training.batch_size`` or canonical 128.
    """
    tcfg = dict(merged_cfg.get("training") or {})
    batch = int(tcfg.get("batch_size", DEFAULT_BATCH_SIZE))
    if sinuosity_value is None:
        ds = dict(merged_cfg.get("dataset") or {})
        rst = dict(merged_cfg.get("rstpm") or {})
        wh = {
            "window_length": int(ds.get("default_window_length", 12)),
            "hidden_size": int(rst.get("hidden_size") or ds.get("default_hidden_size", 64)),
        }
    else:
        wh = suggest_window_and_hidden(float(sinuosity_value), merged_cfg)
    return {"window_length": wh["window_length"], "hidden_size": wh["hidden_size"], "batch_size": batch}
