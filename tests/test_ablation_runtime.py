from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import pytest
import torch

from attackweaver.ablation_runtime import (
    AblationAssets,
    AblationIntegrityError,
    AblationRuntimeError,
    AblationRuntimeManifest,
    BackendAsset,
    DeterministicWord2Vec,
    PROCESS_ROOTED_CANDIDATE_CONFIG,
    PROCESS_ROOTED_PROTOCOL_ID,
    ReasoningBudget,
    Word2VecConfig,
    build_ablation_runtime,
)
from attackweaver.ablations import (
    AblationConfig,
    EmbeddingVariant,
    EvidenceCompressionVariant,
    PartitionVariant,
    ReasoningVariant,
    one_factor_ablation_matrix,
)
from attackweaver.config import MatchingConfig, PartitionConfig
from attackweaver.cli import _load_rq3_ablation
from attackweaver.graph import AuditEvent, build_canonical_graph
from attackweaver.matching import AttackWeaverMatcher, GraphTensor
from attackweaver.partition import weighted_projection
from attackweaver.pipeline import GroundedReasoningInputs
from attackweaver.reasoning import AnchorEntity, CoverageDecision, ObservedTriple


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class _RecordingBackend:
    def __init__(self) -> None:
        self.selection_scores = []
        self.coverage_scores = []

    def select_candidates(self, report, paths, candidates, limit):
        del report, paths
        self.selection_scores.append(
            tuple(candidate.traversal.triple.score for candidate in candidates)
        )
        return tuple(
            dict.fromkeys(candidate.edge_id for candidate in candidates)
        )[:limit]

    def assess_coverage(self, report, paths, observed):
        del report, paths
        self.coverage_scores.append(
            tuple(triple.score for triple in observed.values())
        )
        return CoverageDecision(False)


def _canonical_graph():
    return build_canonical_graph(
        (
            AuditEvent("p0", "PROCESS", "p1", "PROCESS", "fork", 1),
            AuditEvent("p1", "PROCESS", "p2", "PROCESS", "fork", 2),
            AuditEvent("p0", "PROCESS", "f", "FILE", "write", 3),
            AuditEvent("p2", "PROCESS", "f", "FILE", "read", 4),
            AuditEvent("p3", "PROCESS", "f", "FILE", "write", 5),
            AuditEvent("p0", "PROCESS", "other", "FILE", "write", 6),
            AuditEvent("p2", "PROCESS", "other", "FILE", "read", 7),
        )
    )


def _graph_tensors():
    query = GraphTensor(
        node_features=torch.tensor(((0.2, 0.5, 0.8), (0.7, 0.1, 0.4))),
        edge_index=torch.tensor(((0,), (1,)), dtype=torch.long),
        edge_features=torch.tensor(((0.3, 0.9, 0.1),)),
        node_types=torch.tensor((0, 1), dtype=torch.long),
        batch=torch.zeros(2, dtype=torch.long),
    )
    provenance = GraphTensor(
        node_features=torch.tensor(
            ((0.1, 0.6, 0.2), (0.8, 0.2, 0.5), (0.4, 0.7, 0.3))
        ),
        edge_index=torch.tensor(((0, 1), (1, 2)), dtype=torch.long),
        edge_features=torch.tensor(((0.3, 0.9, 0.1), (0.8, 0.1, 0.4))),
        node_types=torch.tensor((0, 1, 0), dtype=torch.long),
        batch=torch.zeros(3, dtype=torch.long),
    )
    return query, provenance


def _binding(
    backend,
    *,
    backend_id: str,
    provider: str,
    model_id: str,
    tuning: str,
):
    return BackendAsset(
        backend=backend,
        backend_id=backend_id,
        provider=provider,
        model_id=model_id,
        model_revision_sha256=_sha(model_id + "-revision"),
        tuning=tuning,
        adapter_sha256=_sha(model_id + "-adapter") if tuning == "lora" else None,
        backend_config_sha256=_sha(backend_id + "-config"),
        budget=ReasoningBudget(
            top_k=2,
            max_depth=2,
            max_backend_calls=8,
            max_output_tokens=1024,
        ),
    )


def _assets():
    graph = _canonical_graph()
    query, provenance = _graph_tensors()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        matcher = AttackWeaverMatcher(
            3, 3, MatchingConfig(gumbel_temperature=0.7)
        )
    reasoning_inputs = GroundedReasoningInputs(
        observed_triples=(
            ObservedTriple(
                "e1",
                "p0",
                "WRITE",
                "f",
                1.0,
                relation_importance_score=0.9,
                source_entity_importance_score=0.8,
                target_entity_importance_score=0.7,
            ),
            ObservedTriple(
                "e2",
                "f",
                "READ",
                "p2",
                2.0,
                relation_importance_score=0.6,
                source_entity_importance_score=0.7,
                target_entity_importance_score=0.5,
            ),
        ),
        anchors=(AnchorEntity("p0", 0.8),),
        match_probability=0.9,
        canonical_edge_scores=(0.9, 0.6),
    )
    lora = _RecordingBackend()
    qwen = _RecordingBackend()
    gpt = _RecordingBackend()
    return AblationAssets(
        seed=2026,
        canonical_graph=graph,
        embedding_graphs=(graph,),
        word2vec_config=Word2VecConfig(
            seed=9,
            embedding_dim=3,
            window_size=1,
            epochs=2,
            learning_rate=0.03,
            negatives_per_positive=1,
        ),
        partition_config=PartitionConfig(seed=7, gamma=1.0),
        matcher=matcher,
        query=query,
        provenance=provenance,
        reasoning_inputs=reasoning_inputs,
        score_lora_backend=_binding(
            lora,
            backend_id="local-qwen-lora",
            provider="local",
            model_id="Qwen/Qwen2.5-14B",
            tuning="lora",
        ),
        zero_shot_qwen_backend=_binding(
            qwen,
            backend_id="local-qwen-base",
            provider="local",
            model_id="Qwen/Qwen2.5-14B",
            tuning="base",
        ),
        zero_shot_gpt4o_backend=_binding(
            gpt,
            backend_id="openai-gpt4o",
            provider="openai",
            model_id="gpt-4o-2024-11-20",
            tuning="base",
        ),
    )


def _config(**changes):
    return replace(AblationConfig(), **changes)


def test_word2vec_replacement_fits_tensorizes_hashes_and_rejects_oov() -> None:
    assets = _assets()
    config = _config(embedding=EmbeddingVariant.WORD2VEC)
    first = build_ablation_runtime(config, assets).execute()
    second = build_ablation_runtime(config, assets).execute()

    assert isinstance(first.embedder, DeterministicWord2Vec)
    assert first.state_sha256 == second.state_sha256
    assert first.corpus_sha256 == second.corpus_sha256
    assert torch.equal(first.tensors[0].node_features, second.tensors[0].node_features)
    assert first.tensors[0].node_feature_dim == assets.matcher.node_feature_dim
    assert first.tensors[0].edge_feature_dim == assets.matcher.edge_feature_dim
    with pytest.raises(KeyError, match="OOV"):
        first.embedder.vectors(("node::not-in-training",))


def test_three_partition_variants_execute_distinct_projections_and_scopes() -> None:
    assets = _assets()
    baseline_projection = weighted_projection(
        assets.canonical_graph, assets.partition_config
    )
    no_process = build_ablation_runtime(
        _config(partition=PartitionVariant.WITHOUT_PROCESS_RELATION_WEIGHT), assets
    ).execute()
    no_resource = build_ablation_runtime(
        _config(partition=PartitionVariant.WITHOUT_RESOURCE_ACCESS_WEIGHT), assets
    ).execute()
    process_level = build_ablation_runtime(
        _config(partition=PartitionVariant.PROCESS_LEVEL), assets
    ).execute()

    assert no_process.result.weighted_edges != baseline_projection
    assert no_resource.result.weighted_edges != baseline_projection
    assert no_process.result.weighted_edges != no_resource.result.weighted_edges
    process_ids = {
        node.id for node in assets.canonical_graph.nodes if node.type.value == "process"
    }
    assert set(process_level.node_scope) == process_ids
    assert process_level.algorithm == PROCESS_ROOTED_PROTOCOL_ID
    assert len(process_level.result.communities) == len(process_ids)
    for root_id, candidate in zip(
        sorted(process_ids), process_level.result.communities
    ):
        assert root_id in candidate
    assert any(
        node_id.startswith("file:")
        for candidate in process_level.result.communities
        for node_id in candidate
    )
    assert any(
        left.intersection(right)
        for index, left in enumerate(process_level.result.communities)
        for right in process_level.result.communities[index + 1 :]
    )
    assert len(process_level.node_scope) < len(assets.canonical_graph.nodes)


def test_two_matching_variants_run_real_paths_on_one_common_checkpoint() -> None:
    assets = _assets()
    assets.matcher.eval()
    with torch.no_grad():
        baseline = assets.matcher(assets.query, assets.provenance)
    no_cross = build_ablation_runtime(
        _config(
            evidence_compression=EvidenceCompressionVariant.NO_CROSS_GRAPH_PROPAGATION
        ),
        assets,
    ).execute()
    full = build_ablation_runtime(
        _config(
            evidence_compression=EvidenceCompressionVariant.NO_EVIDENCE_COMPRESSION
        ),
        assets,
    ).execute()

    assert no_cross.cross_graph_propagation is False
    assert no_cross.evidence_selector_executed is True
    assert full.cross_graph_propagation is True
    assert full.evidence_selector_executed is False
    assert full.full_community_used is True
    assert torch.equal(full.output.edge_probabilities, torch.ones(2))
    assert no_cross.checkpoint_sha256 == full.checkpoint_sha256
    assert not torch.equal(no_cross.output.logits, baseline.logits)
    assert not torch.equal(full.output.logits, baseline.logits)


def test_four_reasoning_variants_execute_backend_and_score_paths() -> None:
    assets = _assets()
    no_reasoning = build_ablation_runtime(
        _config(reasoning=ReasoningVariant.NO_REASONING), assets
    ).execute()
    assert no_reasoning.pipeline_executed is False
    assert no_reasoning.result is None
    assert no_reasoning.backend_calls == 0
    assert no_reasoning.evidence == assets.reasoning_inputs.observed_triples

    no_scores = build_ablation_runtime(
        _config(reasoning=ReasoningVariant.NO_IMPORTANCE_SCORES), assets
    ).execute(report="Observed write then read sequence")
    assert no_scores.pipeline_executed is True
    assert no_scores.score_conditioned is False
    assert no_scores.topology_sha256 == no_reasoning.topology_sha256
    assert all(triple.score == 0 for triple in no_scores.evidence)
    assert all(anchor_score == 0 for anchor_score in (
        triple.source_entity_importance_score for triple in no_scores.evidence
    ))
    assert assets.score_lora_backend.backend.coverage_scores
    assert all(
        score == 0
        for call in assets.score_lora_backend.backend.coverage_scores
        for score in call
    )

    qwen = build_ablation_runtime(
        _config(reasoning=ReasoningVariant.ZERO_SHOT_QWEN), assets
    ).execute(report="Observed write then read sequence")
    gpt = build_ablation_runtime(
        _config(reasoning=ReasoningVariant.ZERO_SHOT_GPT4O), assets
    ).execute(report="Observed write then read sequence")
    assert qwen.backend_id == "local-qwen-base"
    assert gpt.backend_id == "openai-gpt4o"
    assert qwen.pipeline_executed and gpt.pipeline_executed
    assert qwen.backend_calls > 0 and gpt.backend_calls > 0


def test_all_ten_build_manifest_and_tamper_or_invalid_combinations_fail() -> None:
    assets = _assets()
    variants = one_factor_ablation_matrix()[1:]
    assert len(variants) == 10
    runtimes = tuple(build_ablation_runtime(config, assets) for config in variants)
    assert len({runtime.manifest.manifest_sha256 for runtime in runtimes}) == 10
    for runtime in runtimes:
        assert AblationRuntimeManifest.from_dict(runtime.manifest.to_dict()) == runtime.manifest

    tampered = runtimes[0].manifest.to_dict()
    tampered["changed_axis"] = "partition"
    with pytest.raises(ValueError, match="changed_axis|manifest_sha256"):
        AblationRuntimeManifest.from_dict(tampered)

    with pytest.raises(AblationRuntimeError, match="exactly one axis"):
        build_ablation_runtime(AblationConfig(), assets)
    with pytest.raises(AblationRuntimeError, match="exactly one axis"):
        build_ablation_runtime(
            _config(
                embedding=EmbeddingVariant.WORD2VEC,
                partition=PartitionVariant.PROCESS_LEVEL,
            ),
            assets,
        )
    wrong_qwen = replace(
        assets.zero_shot_qwen_backend,
        provider="openai",
    )
    with pytest.raises(AblationRuntimeError, match="local Qwen"):
        build_ablation_runtime(
            _config(reasoning=ReasoningVariant.ZERO_SHOT_QWEN),
            replace(assets, zero_shot_qwen_backend=wrong_qwen),
        )


def test_runtime_detects_mutated_tensor_asset_before_execution() -> None:
    assets = _assets()
    runtime = build_ablation_runtime(
        _config(
            evidence_compression=EvidenceCompressionVariant.NO_EVIDENCE_COMPRESSION
        ),
        assets,
    )
    assets.provenance.node_features[0, 0] += 1.0
    with pytest.raises(AblationIntegrityError, match="assets changed"):
        runtime.execute()


def test_ablation_config_file_enumerates_exactly_ten_single_factor_variants() -> None:
    with open("configs/ablations.json", "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["schema_version"] == "attackweaver.rq3-ablations.v1"
    assert payload["runtime"]["process_rooted_candidate"] == dict(
        PROCESS_ROOTED_CANDIDATE_CONFIG
    )
    assert len(payload["variants"]) == 10
    assert len({item["experiment_id"] for item in payload["variants"]}) == 10
    expected = {config.experiment_id for config in one_factor_ablation_matrix()[1:]}
    assert {item["experiment_id"] for item in payload["variants"]} == expected


def test_cli_rejects_process_root_registry_that_differs_from_provider(
    tmp_path,
) -> None:
    with open("configs/ablations.json", "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    process_id = next(
        row["experiment_id"]
        for row in payload["variants"]
        if row["partition"] == "process_level"
    )
    valid_path = tmp_path / "valid-ablations.json"
    valid_path.write_text(json.dumps(payload), encoding="utf-8")
    config, runtime = _load_rq3_ablation(valid_path, process_id)
    assert config.partition is PartitionVariant.PROCESS_LEVEL
    assert runtime["process_rooted_candidate"] == dict(
        PROCESS_ROOTED_CANDIDATE_CONFIG
    )

    payload["runtime"]["process_rooted_candidate"]["radius"] = 1
    invalid_path = tmp_path / "invalid-ablations.json"
    invalid_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the executable provider"):
        _load_rq3_ablation(invalid_path, process_id)
