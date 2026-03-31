"""Channel / centerline geometry (Round 3 multifork); optional loader only."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import json


def load_channel_graph_from_config(features_cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    """
    If ``channel_graph_path`` points to a JSON file, load it; else return ``None``.

    Does **not** implement online multifork geometry; Round 3 will extend this.
    """
    path = features_cfg.get("channel_graph_path")
    if not path:
        return None
    p = Path(str(path))
    if not p.is_file():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)
