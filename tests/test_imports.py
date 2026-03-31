"""Smoke import tests for Round 1 package surface."""

from __future__ import annotations


def test_import_rstpm() -> None:
    import rstpm  # noqa: F401


def test_import_submodules() -> None:
    from rstpm.domain import enums as de  # noqa: F401
    from rstpm import clustering as cl  # noqa: F401
    from rstpm import datasets as ds  # noqa: F401
    from rstpm import features as ft  # noqa: F401
    from rstpm import io as rio  # noqa: F401
    from rstpm import preprocess as pp  # noqa: F401
    from rstpm import trajectory as tr  # noqa: F401
    from rstpm import pipelines as pl  # noqa: F401
    from rstpm import utils as u  # noqa: F401

    assert de.ArtifactKind.REGION_SLICES.value == "region_slices"
    assert de.ArtifactKind.CLUSTERS.value == "clusters"
