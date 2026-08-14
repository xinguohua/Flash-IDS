"""Independent, closed-world attestations for benign camouflage sources."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple

from .external_events import StrictJsonlEventSource
from .graph import GraphBuildConfig
from .pipeline import build_external_grounded_graph
from .scenario_evaluation import GroundTruthArtifact


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_benign_ground_truth(
    path: Path,
    *,
    events_path: Path,
    graph_build_config: GraphBuildConfig,
) -> Tuple[GroundTruthArtifact, Tuple[str, ...]]:
    """Verify a complete all-negative event/node domain against exact bytes."""

    if not isinstance(graph_build_config, GraphBuildConfig):
        raise TypeError("graph_build_config must be a GraphBuildConfig")
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("benign ground truth must be a regular file")
    truth = GroundTruthArtifact.from_json(source.read_text(encoding="utf-8"))
    events_sha256 = file_sha256(events_path)
    if truth.dataset_sha256 != events_sha256:
        raise ValueError("benign ground truth binds a different event file")
    if truth.attack_node_ids:
        raise ValueError("benign ground truth must have no attack nodes")
    if truth.graph_pair_labels is not None:
        raise ValueError("benign ground truth cannot declare graph-pair labels")
    if truth.edge_labels is None or any(truth.edge_labels.values()):
        raise ValueError("benign ground truth event labels must all be false")

    event_ids = tuple(
        sorted(event.event_id for event in StrictJsonlEventSource(events_path))
    )
    if set(event_ids) != set(truth.edge_labels):
        raise ValueError(
            "benign ground truth must explicitly and exactly cover every source event"
        )
    evidence = build_external_grounded_graph(
        StrictJsonlEventSource(events_path), graph_build_config
    )
    try:
        node_ids = {node.id for node in evidence.graph.nodes}
    finally:
        if evidence.external_store is not None:
            evidence.external_store.close()
    if node_ids != set(truth.all_node_ids):
        raise ValueError(
            "benign ground truth node domain differs from the source event graph"
        )
    return truth, event_ids


__all__ = ["file_sha256", "load_benign_ground_truth"]
