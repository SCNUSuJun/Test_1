"""Optional static plots for evaluation (no web UI)."""

from __future__ import annotations

from pathlib import Path
import numpy as np


def save_error_bar_chart(
    labels: list[str],
    values: list[float],
    out_path: Path,
    title: str = "Metric comparison",
) -> bool:
    """
    Save a simple bar chart if matplotlib is installed.

    Returns whether a file was written.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def save_pred_vs_true_lonlat(
    true_ll: np.ndarray,
    pred_ll: np.ndarray,
    out_path: Path,
) -> bool:
    """Scatter true vs predicted LON/LAT (first 500 points) if matplotlib available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = min(500, len(true_ll))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true_ll[:n, 0], true_ll[:n, 1], s=4, alpha=0.5, label="true")
    ax.scatter(pred_ll[:n, 0], pred_ll[:n, 1], s=4, alpha=0.5, label="pred")
    ax.set_xlabel("LON")
    ax.set_ylabel("LAT")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True
