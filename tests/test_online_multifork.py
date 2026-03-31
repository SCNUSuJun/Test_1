"""Channel graph fork context for online multifork."""

from __future__ import annotations

from rstpm.routing.branch_candidates import candidates_from_channel_graph


def test_channel_graph_exposes_branch_cluster_ids() -> None:
    graph = {
        "forks": [
            {
                "fork_id": "f1",
                "position": [-118.18, 33.72],
                "branches": [
                    {
                        "branch_id": "channel_A",
                        "cluster_id": 3,
                        "polyline": [[-118.18, 33.72], [-118.17, 33.73]],
                    },
                    {
                        "branch_id": "channel_B",
                        "cluster_id": 7,
                        "polyline": [[-118.18, 33.72], [-118.19, 33.71]],
                    },
                ],
            }
        ]
    }
    ctx = candidates_from_channel_graph(graph, (-118.18, 33.72))
    assert ctx.fork_id == "f1"
    ids = {c.branch_id: c.cluster_id for c in ctx.candidates}
    assert ids["channel_A"] == 3
    assert ids["channel_B"] == 7


def test_near_fork_small_offset_still_resolves_same_fork() -> None:
    graph = {
        "forks": [
            {
                "fork_id": "only",
                "position": [-118.0, 33.7],
                "branches": [
                    {
                        "branch_id": "x",
                        "cluster_id": 0,
                        "polyline": [[-118.0, 33.7], [-118.01, 33.71]],
                    },
                    {
                        "branch_id": "y",
                        "cluster_id": 1,
                        "polyline": [[-118.0, 33.7], [-117.99, 33.69]],
                    },
                ],
            }
        ]
    }
    ctx = candidates_from_channel_graph(graph, (-118.0001, 33.7001))
    assert len(ctx.candidates) == 2
