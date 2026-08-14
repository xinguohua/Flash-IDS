from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from attackweaver.explainer_batch import (
    EdgeLabelRecord,
    ExplainerBatchError,
    ExplanationBatchManifest,
    ExplanationEdgeLabelArtifact,
    build_explanation_edge_labels,
    load_explanation_batch,
    run_explainer_batch,
    write_explanation_batch,
    write_explanation_edge_labels,
)
from attackweaver.edge_label_truth import (
    IndependentEdgeReviewRecord,
    build_reviewed_edge_annotation,
    edge_label_protocol_sha256,
    load_edge_label_source,
    write_independent_edge_review,
    write_reviewed_edge_annotation,
)
from attackweaver.edge_observations import pair_scoped_edge_observation_id
from attackweaver.explainers import (
    AttackWeaverExplainerConfig,
    CGIBExplainerConfig,
    ExplanationArtifact,
    GNNExplainerConfig,
    PGExplainerConfig,
)
from attackweaver.perturbations import canonical_edge_identifier
from attackweaver.pair_training import build_pair_split_manifest, load_graph_pair_jsonl
from attackweaver.pairs import (
    GraphPairArtifact,
    GraphPairManifest,
    ReportContainmentConfig,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    canonical_json_sha256,
    compute_review_consensus_sha256,
)


def _edge_labels(prepared):
    test_hashes = set(prepared["split"].test_pair_sha256)
    labels = {}
    for pair in prepared["pairs"]:
        if pair.pair_sha256 not in test_hashes:
            continue
        edge_ids = tuple(
            canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
        )
        labels[pair.manifest.pair_id] = {
            edge_id: index == 0 for index, edge_id in enumerate(edge_ids)
        }
    return labels


def _reviewed_source(
    pair,
    root,
    *,
    canonical_edge_ids=None,
    labels=None,
    dissenting_reviewer=None,
):
    root.mkdir(parents=True, exist_ok=True)
    edge_ids = tuple(canonical_edge_ids) if canonical_edge_ids is not None else tuple(
        canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
    )
    verdicts = tuple(labels) if labels is not None else tuple(
        index == 0 for index, _ in enumerate(edge_ids)
    )
    review_paths = []
    for index in range(3):
        reviewer_labels = verdicts
        if dissenting_reviewer == index:
            reviewer_labels = tuple(not value for value in verdicts)
        review = IndependentEdgeReviewRecord(
            annotation_id=f"edge-annotation:{pair.manifest.pair_id}",
            pair_id=pair.manifest.pair_id,
            pair_sha256=pair.pair_sha256,
            candidate_graph_sha256=pair.manifest.candidate_graph_sha256,
            reviewer_id=f"edge-reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            protocol_sha256=edge_label_protocol_sha256("reviewed_edge_annotation"),
            canonical_edge_ids=edge_ids,
            labels=reviewer_labels,
        )
        path = root / f"{pair.manifest.pair_id}-review-{index}.json"
        write_independent_edge_review(review, path)
        review_paths.append(path)
    artifact = build_reviewed_edge_annotation(review_paths)
    path = root / f"{pair.manifest.pair_id}-reviewed.json"
    write_reviewed_edge_annotation(artifact, path)
    return path


def _annotation_sources(prepared, root):
    test_hashes = set(prepared["split"].test_pair_sha256)
    return {
        pair.manifest.pair_id: _reviewed_source(pair, root)
        for pair in prepared["dataset"].pairs
        if pair.pair_sha256 in test_hashes
    }


def _query_source_for_candidate(pair, path):
    graph = pair.candidate_graph
    report_sha256 = hashlib.sha256(b"rq2-report-source").hexdigest()
    audit_sha256 = hashlib.sha256(b"rq2-audit-source").hexdigest()
    extracted_sha256 = hashlib.sha256(b"rq2-extracted-query").hexdigest()
    attack_nodes = tuple(node.id for node in graph.nodes)
    attack_edges = tuple(edge.triple for edge in graph.edges)
    graph_sha256 = canonical_graph_sha256(graph)
    consensus_sha256 = compute_review_consensus_sha256(
        approved=True,
        report_source_id="rq2-report-source",
        report_sha256=report_sha256,
        audit_source_id="rq2-audit-source",
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=graph_sha256,
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"rq2-query-reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=hashlib.sha256(
                f"rq2-query-independent-{index}".encode("utf-8")
            ).hexdigest(),
            report_source_id="rq2-report-source",
            report_sha256=report_sha256,
            audit_source_id="rq2-audit-source",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=graph_sha256,
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus_sha256,
        )
        for index in range(3)
    )
    query = QueryGraphArtifact(
        artifact_id="query:rq2-fixture",
        report_source_id="rq2-report-source",
        report_sha256=report_sha256,
        audit_source_id="rq2-audit-source",
        audit_sha256=audit_sha256,
        extractor_name="rq2-fixture-extractor",
        extractor_version="1.0",
        extractor_config_sha256=hashlib.sha256(b"rq2-extractor-config").hexdigest(),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )
    path.write_text(query.to_json(), encoding="utf-8")
    return query


def _configs():
    return {
        "attackweaver": AttackWeaverExplainerConfig(threshold=0.5),
        "gnnexplainer": GNNExplainerConfig(
            seed=3,
            steps=1,
            learning_rate=0.01,
            sparsity_weight=0.01,
            entropy_weight=0.01,
            threshold=0.5,
        ),
        "pgexplainer": PGExplainerConfig(
            seed=5,
            epochs=1,
            learning_rate=0.01,
            hidden_dim=8,
            temperature=0.7,
            sparsity_weight=0.01,
            entropy_weight=0.01,
            threshold=0.5,
        ),
        "cgib": CGIBExplainerConfig(
            seed=7,
            epochs=1,
            learning_rate=0.01,
            hidden_dim=8,
            temperature=0.7,
            compression_weight=0.01,
            prior_probability=0.2,
            threshold=0.5,
        ),
    }


def test_all_four_explainers_execute_every_bound_test_pair_and_publish_manifest(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    labels = build_explanation_edge_labels(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        dataset_family="fixture-family",
        annotation_source_paths_by_pair_id=_annotation_sources(prepared, tmp_path),
    )
    assert labels.test_pair_sha256 == prepared["split"].test_pair_sha256
    assert len(labels.observation_labels) == sum(
        len(record.labels) for record in labels.records
    )
    assert all(
        edge_id.startswith("pair-edge-sha256:")
        for edge_id in labels.observation_labels
    )
    assert ExplanationEdgeLabelArtifact.from_dict(labels.to_dict()) == labels
    edge_label_path = tmp_path / "edge-labels.json"
    write_explanation_edge_labels(labels, edge_label_path)

    result = run_explainer_batch(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        matcher_checkpoint_path=prepared["matcher_path"],
        matcher_training_manifest_path=prepared["matcher_manifest_path"],
        edge_labels_path=edge_label_path,
        configurations=_configs(),
        device="cpu",
    )

    assert result.manifest.methods == (
        "attackweaver",
        "gnnexplainer",
        "pgexplainer",
        "cgib",
    )
    assert len(result.artifacts) == 4 * len(prepared["split"].test_pair_sha256)
    assert len(result.manifest.records) == len(result.artifacts)
    assert result.manifest.execution_seed is None
    assert result.manifest.matcher_training_seed == 47
    assert result.manifest.seed_semantics == {
        "attackweaver": "deterministic_from_seeded_matcher",
        "cgib": "configuration_seeded_stochastic",
        "gnnexplainer": "configuration_seeded_stochastic",
        "pgexplainer": "configuration_seeded_stochastic",
    }
    assert result.manifest.training_pair_sha256 == prepared["split"].train_pair_sha256
    assert result.manifest.test_pair_sha256 == prepared["split"].test_pair_sha256
    assert ExplanationBatchManifest.from_dict(result.manifest.to_dict()) == result.manifest

    seeded = run_explainer_batch(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        matcher_checkpoint_path=prepared["matcher_path"],
        matcher_training_manifest_path=prepared["matcher_manifest_path"],
        edge_labels_path=edge_label_path,
        configurations={"attackweaver": _configs()["attackweaver"]},
        methods=("attackweaver",),
        device="cpu",
        seed=47,
    )
    assert seeded.manifest.execution_seed == 47
    assert seeded.manifest.matcher_training_seed == 47
    assert seeded.manifest.seed_semantics == {
        "attackweaver": "deterministic_from_seeded_matcher"
    }
    for record, artifact in zip(result.manifest.records, result.artifacts):
        assert isinstance(artifact, ExplanationArtifact)
        assert artifact.method == record.method
        assert artifact.pair_sha256 == record.pair_sha256
        assert artifact.edge_ids == labels.by_pair_sha256[record.pair_sha256].edge_ids
        assert artifact.edge_ids == labels.by_pair_sha256[
            record.pair_sha256
        ].observation_edge_ids
        assert all(0 <= score <= 1 for score in artifact.edge_scores)

    output = tmp_path / "rq2-batch"
    manifest_path = write_explanation_batch(result, output)
    assert manifest_path == output / "manifest.json"
    loaded = load_explanation_batch(output, edge_labels_path=edge_label_path)
    assert loaded == result

    # The byte hash in the batch manifest detects edits independently of each
    # ExplanationArtifact's internal artifact_sha256.
    first_file = output / result.manifest.records[0].artifact_relative_path
    payload = json.loads(first_file.read_text(encoding="utf-8"))
    payload["edge_scores"][0] = 0.123
    first_file.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ExplainerBatchError, match="file hash mismatch"):
        load_explanation_batch(output, edge_labels_path=edge_label_path)


def test_edge_labels_fail_closed_on_partial_pair_or_edge_membership(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    complete = _annotation_sources(prepared, tmp_path)
    partial_pairs = dict(complete)
    partial_pairs.pop(next(iter(partial_pairs)))
    with pytest.raises(ValueError, match="pair membership"):
        build_explanation_edge_labels(
            pair_jsonl_path=prepared["pair_path"],
            split_manifest_path=prepared["split_path"],
            dataset_family="fixture-family",
            annotation_source_paths_by_pair_id=partial_pairs,
        )

    test_pairs = [
        pair
        for pair in prepared["dataset"].pairs
        if pair.pair_sha256 in set(prepared["split"].test_pair_sha256)
    ]
    partial_edges = dict(complete)
    first = test_pairs[0]
    full_ids = tuple(
        canonical_edge_identifier(edge) for edge in first.candidate_graph.edges
    )
    partial_edges[first.manifest.pair_id] = _reviewed_source(
        first,
        tmp_path / "partial",
        canonical_edge_ids=full_ids[:-1],
        labels=(True,),
    )
    with pytest.raises(ValueError, match="cover candidate edges exactly"):
        build_explanation_edge_labels(
            pair_jsonl_path=prepared["pair_path"],
            split_manifest_path=prepared["split_path"],
            dataset_family="fixture-family",
            annotation_source_paths_by_pair_id=partial_edges,
        )

    with pytest.raises(ValueError, match="exact consensus"):
        _reviewed_source(
            first,
            tmp_path / "dissent",
            dissenting_reviewer=2,
        )


def test_edge_label_artifact_rejects_self_resealed_boolean_tampering(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    artifact = build_explanation_edge_labels(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        dataset_family="fixture-family",
        annotation_source_paths_by_pair_id=_annotation_sources(prepared, tmp_path),
    )
    payload = artifact.to_dict()
    record = payload["records"][0]
    record["labels"][0] = not record["labels"][0]
    record_content = dict(record)
    record_content.pop("record_sha256")
    record["record_sha256"] = canonical_json_sha256(record_content)
    artifact_content = dict(payload)
    artifact_content.pop("artifact_sha256")
    payload["artifact_sha256"] = canonical_json_sha256(artifact_content)

    with pytest.raises(ValueError, match="do not replay"):
        ExplanationEdgeLabelArtifact.from_dict(payload)


@pytest.mark.parametrize(
    "binding_field",
    (
        "source_file_sha256",
        "source_semantic_sha256",
        "consensus_sha256",
        "protocol_sha256",
    ),
)
def test_edge_label_artifact_rejects_resealed_source_binding_tampering(
    bound_matcher_runtime_fixture, tmp_path, binding_field
) -> None:
    prepared = bound_matcher_runtime_fixture
    artifact = build_explanation_edge_labels(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        dataset_family="fixture-family",
        annotation_source_paths_by_pair_id=_annotation_sources(prepared, tmp_path),
    )
    payload = artifact.to_dict()
    record = payload["records"][0]
    record["annotation_source"][binding_field] = "f" * 64
    record_content = dict(record)
    record_content.pop("record_sha256")
    record["record_sha256"] = canonical_json_sha256(record_content)
    artifact_content = dict(payload)
    artifact_content.pop("artifact_sha256")
    payload["artifact_sha256"] = canonical_json_sha256(artifact_content)

    with pytest.raises(ValueError, match="binding|file hash"):
        ExplanationEdgeLabelArtifact.from_dict(payload)


def test_query_graph_source_is_replayed_and_bound_to_report_pair(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    original = prepared["dataset"].pairs
    query_path = tmp_path / "reviewed-query.json"
    query = _query_source_for_candidate(original[2], query_path)
    review = query.reviews[0]
    annotation_sha256 = canonical_json_sha256(
        {
            "attack_edges": [
                {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
                for edge in review.attack_edges
            ],
            "attack_node_ids": list(review.attack_node_ids),
            "audit_sha256": query.audit_sha256,
            "audit_source_id": query.audit_source_id,
            "consensus_sha256": query.consensus_sha256,
            "format_version": "attackweaver-report-annotation-v1",
        }
    )
    report_config = ReportContainmentConfig(
        containment_rule="all_annotated_nodes_and_edges",
        require_review_source_match=True,
    )
    report_manifest = GraphPairManifest(
        pair_id="rq2-report-pair",
        pair_kind="report_derived",
        label=True,
        query_source_id=query.report_source_id,
        query_source_sha256=query.report_sha256,
        candidate_source_id=query.audit_source_id,
        candidate_source_sha256=query.audit_sha256,
        query_parent_graph_sha256=query.graph_sha256,
        candidate_parent_graph_sha256=original[2].manifest.candidate_parent_graph_sha256,
        query_graph_sha256=query.graph_sha256,
        candidate_graph_sha256=original[2].manifest.candidate_graph_sha256,
        query_config_sha256=query.extractor_config_sha256,
        candidate_config_sha256=original[2].manifest.candidate_config_sha256,
        labeling_config_sha256=report_config.config_sha256,
        query_artifact_sha256=query.artifact_sha256,
        review_consensus_sha256=query.consensus_sha256,
        annotation_sha256=annotation_sha256,
    )
    report_pair = GraphPairArtifact(
        query_graph=query.graph,
        candidate_graph=original[2].candidate_graph,
        manifest=report_manifest,
    )
    pairs_path = tmp_path / "query-source-pairs.jsonl"
    pairs_path.write_text(
        "".join(
            json.dumps(
                pair.to_dict(), sort_keys=True, separators=(",", ":")
            )
            + "\n"
            for pair in (original[0], original[1], report_pair, original[3])
        ),
        encoding="utf-8",
    )
    dataset = load_graph_pair_jsonl(pairs_path)
    split = build_pair_split_manifest(
        dataset,
        train_pair_sha256=dataset.manifest.pair_sha256[:2],
        test_pair_sha256=dataset.manifest.pair_sha256[2:],
    )
    split_path = tmp_path / "query-source-split.json"
    split_path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    test_pairs = tuple(dataset.by_hash[value] for value in split.test_pair_sha256)
    benign_pair = next(
        pair for pair in test_pairs if pair.manifest.pair_kind == "benign_derived"
    )
    sources = {
        "rq2-report-pair": query_path,
        benign_pair.manifest.pair_id: _reviewed_source(
            benign_pair, tmp_path / "benign-review"
        ),
    }
    labels = build_explanation_edge_labels(
        pair_jsonl_path=pairs_path,
        split_manifest_path=split_path,
        dataset_family="fixture-family",
        annotation_source_paths_by_pair_id=sources,
    )
    report_record = next(
        record for record in labels.records if record.pair_id == "rq2-report-pair"
    )
    assert report_record.annotation_source.source_kind == "query_graph_artifact"
    assert all(report_record.labels)


def test_pair_scoped_observation_ids_distinguish_same_canonical_edge(tmp_path) -> None:
    pair_hashes = (
        hashlib.sha256(b"pair-a").hexdigest(),
        hashlib.sha256(b"pair-b").hexdigest(),
    )
    canonical_edge_id = "triple-sha256:" + hashlib.sha256(
        b"shared-canonical-edge"
    ).hexdigest()
    records = []
    for index, pair_sha256 in enumerate(pair_hashes):
        pair_id = f"pair-{index}"
        fake_pair = SimpleNamespace(
            pair_sha256=pair_sha256,
            manifest=SimpleNamespace(
                pair_id=pair_id,
                candidate_graph_sha256=hashlib.sha256(
                    f"candidate-{index}".encode("utf-8")
                ).hexdigest(),
            ),
        )
        source_path = _reviewed_source(
            fake_pair,
            tmp_path / f"source-{index}",
            canonical_edge_ids=(canonical_edge_id,),
            labels=(index == 0,),
        )
        records.append(EdgeLabelRecord(
            pair_id=f"pair-{index}",
            pair_sha256=pair_sha256,
            canonical_edge_ids=(canonical_edge_id,),
            observation_edge_ids=(
                pair_scoped_edge_observation_id(
                    f"pair-{index}", pair_sha256, canonical_edge_id
                ),
            ),
            labels=(index == 0,),
            annotation_source=load_edge_label_source(source_path),
        ))
    records = tuple(records)
    artifact = ExplanationEdgeLabelArtifact(
        dataset_family="shared-edge-family",
        pair_dataset_manifest_sha256=hashlib.sha256(b"manifest").hexdigest(),
        pair_dataset_file_sha256=hashlib.sha256(b"dataset").hexdigest(),
        pair_split_manifest_sha256=hashlib.sha256(b"split").hexdigest(),
        test_pair_sha256=pair_hashes,
        records=records,
    )

    assert records[0].canonical_edge_ids == records[1].canonical_edge_ids
    assert records[0].observation_edge_ids != records[1].observation_edge_ids
    assert len(artifact.observation_labels) == 2
    for observation in artifact.observations:
        binding = artifact.observation_bindings[observation.observation_edge_id]
        assert binding["pair_id"] == observation.pair_id
        assert binding["canonical_edge_id"] == canonical_edge_id
