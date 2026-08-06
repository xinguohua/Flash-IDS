import json

from attackweaver.graph import CanonicalGraph, CanonicalNode, EntityType
from attackweaver.ground_truth import (
    build_annotation_catalog,
    load_annotation_jsonl,
    materialize_ground_truth,
    write_annotation_catalog,
)


def test_catalog_and_materialize_ground_truth(tmp_path) -> None:
    source = tmp_path / "annotations" / "dataset-a"
    source.mkdir(parents=True)
    annotation_file = source / "scenario.csv"
    annotation_file.write_text(
        "raw-attack,{'subject': 'worker'},1\n", encoding="utf-8"
    )
    marker = source / "marker.csv"
    marker.write_text("", encoding="utf-8")

    catalog = build_annotation_catalog(tmp_path / "annotations")
    assert len(catalog.annotations) == 2
    assert catalog.to_dict()["evaluation_ready_count"] == 1
    jsonl, manifest = write_annotation_catalog(catalog, tmp_path / "catalog")
    assert len(load_annotation_jsonl(jsonl)) == 2
    manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert manifest_payload["catalog_sha256"] == catalog.catalog_sha256

    annotation = next(row for row in catalog.annotations if row.evaluation_ready)
    graph = CanonicalGraph(
        (
            CanonicalNode("scenario:PROCESS:raw-attack", EntityType.PROCESS, "raw-attack", "scenario"),
            CanonicalNode("scenario:FILE:raw-benign", EntityType.FILE, "raw-benign", "scenario"),
        ),
        (),
    )
    artifact = materialize_ground_truth(
        annotation,
        graph,
        dataset_sha256="d" * 64,
    )
    assert artifact.attack_node_ids == ("scenario:PROCESS:raw-attack",)
    assert artifact.all_node_ids == (
        "scenario:FILE:raw-benign",
        "scenario:PROCESS:raw-attack",
    )
    assert artifact.source_sha256["annotation"] == annotation.source_sha256
