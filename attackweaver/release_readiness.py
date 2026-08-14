"""Fail-closed validation for the paper's released review and pair artifacts.

This module does not construct missing paper data.  It verifies that a caller-
supplied release contains the graph-pair corpus, its chronological split, and
the complete query-review bundle, and that the artifacts agree with each other
and with the checked-in paper registry and labeling configurations.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from typing import ClassVar, Mapping, Union

from .json_protocol import parse_strict_json_object
from .pair_training import (
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    validate_pair_split,
)
from .pairs import (
    ReportContainmentConfig,
    VF2LabelConfig,
    vf2_subgraph_label,
)
from .query import QueryGraphArtifact, canonical_json_sha256
from .query_bundle import verify_query_review_bundle
from .scenario_evaluation import GroundTruthArtifact
from .scenario_registry import load_scenario_registry
from .paper_suite_runner import (
    CANONICAL_EVALUATOR_ID,
    PaperSuiteLedger,
    canonical_paper_suite_evaluator_sha256,
    load_verified_paper_suite_plan,
)
from .reproduction_workflow import (
    SourceTreeBinding,
    build_repository_source_tree_binding,
)


PathLike = Union[str, Path]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ReleaseReadinessError(RuntimeError):
    """Raised when required paper-release evidence is absent or inconsistent."""


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ReleaseReadinessError(
            f"{name} must be a lowercase hexadecimal SHA-256 digest"
        )
    return value


def _inside(root: Path, value: PathLike, name: str) -> Path:
    supplied = Path(value)
    path = supplied if supplied.is_absolute() else root / supplied
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ReleaseReadinessError(f"{name} must stay inside {root}") from error
    cursor = path
    while cursor != root:
        if cursor.is_symlink():
            raise ReleaseReadinessError(f"{name} must not traverse symbolic links")
        cursor = cursor.parent
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ReleaseReadinessError(f"{name} must stay inside {root}") from error
    return path


def _json_object(path: Path, name: str) -> Mapping[str, object]:
    try:
        payload = parse_strict_json_object(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ReleaseReadinessError(f"cannot read {name} at {path}: {error}") from error
    return payload


def _bound_request_asset(
    *,
    artifacts: Path,
    request: Mapping[str, object],
    asset_name: str,
) -> tuple[Path, str]:
    raw_assets = request.get("assets")
    if not isinstance(raw_assets, Mapping) or asset_name not in raw_assets:
        raise ReleaseReadinessError(
            f"first-party request lacks required asset {asset_name!r}"
        )
    binding = raw_assets[asset_name]
    if not isinstance(binding, Mapping) or set(binding) != {
        "bytes",
        "path",
        "sha256",
    }:
        raise ReleaseReadinessError(
            f"first-party request asset {asset_name!r} has an invalid binding"
        )
    byte_count = binding["bytes"]
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
        raise ReleaseReadinessError(
            f"first-party request asset {asset_name!r} has an invalid byte count"
        )
    path = _inside(
        artifacts,
        Path(str(binding["path"])),
        f"first-party request asset {asset_name!r}",
    )
    if path.is_symlink() or not path.is_file():
        raise ReleaseReadinessError(
            f"first-party request asset {asset_name!r} is absent or linked"
        )
    digest = _sha256(binding["sha256"], f"request asset {asset_name!r} SHA-256")
    content = path.read_bytes()
    if len(content) != byte_count or hashlib.sha256(content).hexdigest() != digest:
        raise ReleaseReadinessError(
            f"first-party request asset {asset_name!r} differs from its binding"
        )
    return path, digest


def _validate_first_party_execution_identity(
    *,
    repository: Path,
    artifacts: Path,
    ledger: PaperSuiteLedger,
) -> Mapping[str, str]:
    """Prove every ledger cell used the repository dispatcher and source tree."""

    expected_source_tree = build_repository_source_tree_binding(repository)
    expected_evaluator_sha256 = canonical_paper_suite_evaluator_sha256(repository)
    if ledger.evaluator_id != CANONICAL_EVALUATOR_ID:
        raise ReleaseReadinessError(
            "paper-suite ledger was not produced by the canonical first-party evaluator"
        )
    if ledger.evaluator_sha256 != expected_evaluator_sha256:
        raise ReleaseReadinessError(
            "paper-suite evaluator identity differs from the current first-party "
            "source tree"
        )

    verified_tree_assets: set[str] = set()
    for artifact in ledger.artifacts:
        measurement_path = _inside(
            artifacts,
            Path(artifact.output_artifact_path),
            "paper-suite measurement",
        )
        measurement = _json_object(
            measurement_path, f"measurement {artifact.run_id!r}"
        )
        if measurement_path.parent.name != "measurements":
            raise ReleaseReadinessError(
                "first-party measurements must reside in workspace/measurements"
            )
        workspace = measurement_path.parent.parent
        raw_request_path = measurement.get("request_path")
        if not isinstance(raw_request_path, str):
            raise ReleaseReadinessError("measurement request_path must be text")
        request_relative = Path(raw_request_path)
        if (
            request_relative.is_absolute()
            or ".." in request_relative.parts
            or request_relative.as_posix() != raw_request_path
        ):
            raise ReleaseReadinessError(
                "measurement request_path must be normalized and workspace-relative"
            )
        request_path = _inside(
            workspace, request_relative, f"request {artifact.run_id!r}"
        )
        request = _json_object(request_path, f"request {artifact.run_id!r}")
        command = request.get("command")
        if (
            not isinstance(command, list)
            or len(command) != 6
            or command[1:5]
            != ["-m", "attackweaver.cli", "execute-paper-point", "--recipe-asset"]
            or not isinstance(command[0], str)
            or not isinstance(command[5], str)
            or not command[5]
        ):
            raise ReleaseReadinessError(
                "paper-suite request does not invoke the first-party paper-point "
                "dispatcher"
            )
        recipe_asset = command[5]
        if request.get("route_id") != f"first-party-{artifact.run_id}":
            raise ReleaseReadinessError(
                "paper-suite request does not use its canonical first-party route"
            )
        if request.get("cwd") != str(repository):
            raise ReleaseReadinessError(
                "paper-suite request was not executed from the canonical repository"
            )
        command_files = request.get("command_files")
        if not isinstance(command_files, Mapping) or set(command_files) != {"0"}:
            raise ReleaseReadinessError(
                "first-party request must bind exactly its interpreter executable"
            )
        executable_binding = command_files["0"]
        if (
            not isinstance(executable_binding, Mapping)
            or executable_binding.get("path") != command[0]
        ):
            raise ReleaseReadinessError(
                "first-party request executable binding differs from its command"
            )

        recipe_path, _ = _bound_request_asset(
            artifacts=artifacts,
            request=request,
            asset_name=recipe_asset,
        )
        recipe = _json_object(recipe_path, f"recipe {artifact.run_id!r}")
        if (
            recipe.get("format_version")
            != "attackweaver.paper-point-execution.v1"
            or recipe.get("spec_sha256") != artifact.spec_sha256
        ):
            raise ReleaseReadinessError(
                "first-party paper-point recipe differs from its ledger specification"
            )
        supplied_recipe_sha256 = _sha256(
            recipe.get("recipe_sha256"), "paper-point recipe_sha256"
        )
        recipe_content = dict(recipe)
        recipe_content.pop("recipe_sha256", None)
        if canonical_json_sha256(recipe_content) != supplied_recipe_sha256:
            raise ReleaseReadinessError("paper-point recipe SHA-256 seal mismatch")
        source_tree_reference = recipe.get("source_tree")
        if (
            not isinstance(source_tree_reference, Mapping)
            or set(source_tree_reference) != {"request_asset"}
            or not isinstance(source_tree_reference["request_asset"], str)
        ):
            raise ReleaseReadinessError(
                "paper-point recipe lacks a source-tree request asset"
            )
        source_tree_asset = source_tree_reference["request_asset"]
        source_tree_path, source_tree_file_sha256 = _bound_request_asset(
            artifacts=artifacts,
            request=request,
            asset_name=source_tree_asset,
        )
        if source_tree_file_sha256 in verified_tree_assets:
            continue
        try:
            source_tree = SourceTreeBinding.from_dict(
                _json_object(source_tree_path, "repository source-tree binding")
            )
        except (TypeError, ValueError) as error:
            raise ReleaseReadinessError(
                f"invalid repository source-tree binding: {error}"
            ) from error
        if source_tree.to_dict() != expected_source_tree.to_dict():
            raise ReleaseReadinessError(
                "paper-point source-tree asset differs from the canonical repository"
            )
        verified_tree_assets.add(source_tree_file_sha256)

    if not verified_tree_assets:
        raise ReleaseReadinessError(
            "complete paper-suite ledger contains no first-party source-tree identity"
        )
    return {
        "evaluator_id": ledger.evaluator_id,
        "evaluator_sha256": ledger.evaluator_sha256,
        "source_tree_sha256": expected_source_tree.source_tree_sha256,
    }


def _validate_paper_suite_closure(
    *,
    repository: Path,
    artifacts: Path,
    plan_path: Path,
    ledger_path: Path,
) -> Mapping[str, object]:
    try:
        plan = load_verified_paper_suite_plan(plan_path, repository)
        ledger = PaperSuiteLedger.load(ledger_path, plan)
    except (OSError, TypeError, ValueError) as error:
        raise ReleaseReadinessError(
            f"paper-suite plan/ledger verification failed: {error}"
        ) from error
    if not ledger.completed:
        raise ReleaseReadinessError(
            "paper-suite ledger is incomplete; every canonical RQ cell and seed "
            "must have verified execution evidence"
        )
    for artifact in ledger.artifacts:
        measurement = Path(artifact.output_artifact_path)
        try:
            anchored_measurement = _inside(
                artifacts, measurement, "paper-suite measurement"
            )
        except ReleaseReadinessError as error:
            raise ReleaseReadinessError(
                "paper-suite measurements must stay inside artifact_root"
            ) from error
        if anchored_measurement.is_symlink() or not anchored_measurement.is_file():
            raise ReleaseReadinessError(
                "paper-suite ledger refers to an absent or linked measurement"
            )
    identity = _validate_first_party_execution_identity(
        repository=repository,
        artifacts=artifacts,
        ledger=ledger,
    )
    return {
        "completed_points": len(ledger.artifacts),
        **identity,
        "ledger_sha256": ledger.ledger_sha256,
        "plan_sha256": plan.plan_sha256,
    }


def _verify_anchored_bundle(
    *,
    repository: Path,
    bundle_path: Path,
    expected_bundle_sha256: str,
    expected_plan_sha256: str,
    expected_ledger_sha256: str,
) -> Mapping[str, object]:
    verifier = repository / "scripts/aggregate_paper_suite.py"
    if verifier.is_symlink() or not verifier.is_file():
        raise ReleaseReadinessError(
            "canonical evidence-bundle verifier is absent or linked"
        )
    completed = subprocess.run(
        [
            sys.executable,
            str(verifier),
            "verify",
            "--bundle",
            str(bundle_path),
            "--expected-bundle-sha256",
            expected_bundle_sha256,
        ],
        cwd=str(repository),
        capture_output=True,
        text=True,
        check=False,
        timeout=3600,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ReleaseReadinessError(
            f"externally anchored evidence bundle failed verification: {detail}"
        )
    try:
        verification = parse_strict_json_object(completed.stdout)
    except ValueError as error:
        raise ReleaseReadinessError(
            "evidence-bundle verifier returned invalid JSON"
        ) from error
    required = {
        "aggregate_count",
        "bundle_sha256",
        "dependency_files",
        "evidence_files",
        "environment_snapshot_bindings",
        "format_version",
        "measurement_files",
        "plan_sha256",
        "request_files",
        "trust_anchor_sha256",
        "verification_scope",
        "verified_runs",
    }
    if set(verification) != required:
        raise ReleaseReadinessError(
            "evidence-bundle verifier returned an incomplete receipt"
        )
    if (
        verification["bundle_sha256"] != expected_bundle_sha256
        or verification["trust_anchor_sha256"] != expected_bundle_sha256
        or verification["verification_scope"] != "external_sha256_anchor"
    ):
        raise ReleaseReadinessError(
            "evidence-bundle receipt is not bound to the external trust anchor"
        )
    if verification["plan_sha256"] != expected_plan_sha256:
        raise ReleaseReadinessError(
            "evidence bundle uses a different paper-suite plan"
        )
    manifest = _json_object(bundle_path / "manifest.json", "evidence bundle manifest")
    if manifest.get("plan_sha256") != expected_plan_sha256:
        raise ReleaseReadinessError(
            "evidence bundle manifest uses a different canonical plan"
        )
    if manifest.get("source_ledger_sha256") != expected_ledger_sha256:
        raise ReleaseReadinessError(
            "evidence bundle is not derived from the supplied complete ledger"
        )
    verified_runs = verification["verified_runs"]
    measurement_files = verification["measurement_files"]
    environment_snapshot_bindings = verification[
        "environment_snapshot_bindings"
    ]
    if (
        isinstance(verified_runs, bool)
        or not isinstance(verified_runs, int)
        or verified_runs <= 0
        or isinstance(measurement_files, bool)
        or not isinstance(measurement_files, int)
        or measurement_files != verified_runs
        or isinstance(environment_snapshot_bindings, bool)
        or not isinstance(environment_snapshot_bindings, int)
        or environment_snapshot_bindings != verified_runs
    ):
        raise ReleaseReadinessError(
            "evidence bundle does not contain one measurement and one environment "
            "snapshot binding per verified run"
        )
    return verification


def _reviewed_annotation_sha256(query: QueryGraphArtifact) -> str:
    review = query.reviews[0]
    return canonical_json_sha256(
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


def _load_replay_query_artifacts(
    *, artifacts: Path, query_verification: object
) -> Mapping[tuple[str, str], QueryGraphArtifact]:
    entries = getattr(query_verification, "entries", None)
    if not isinstance(entries, tuple):
        raise ReleaseReadinessError("query-review verification entries are invalid")
    loaded: dict[tuple[str, str], QueryGraphArtifact] = {}
    for entry in entries:
        raw_path = getattr(entry, "query_artifact_path", None)
        if not isinstance(raw_path, str):
            raise ReleaseReadinessError(
                "verified query entry lacks its query-artifact path"
            )
        path = _inside(artifacts, raw_path, "verified query artifact")
        try:
            raw = path.read_bytes()
            payload = parse_strict_json_object(raw.decode("utf-8"))
            query = QueryGraphArtifact.from_dict(payload)
        except (OSError, UnicodeError, TypeError, ValueError) as error:
            raise ReleaseReadinessError(
                f"cannot replay verified query artifact {path}: {error}"
            ) from error
        expected_file_sha256 = getattr(entry, "query_artifact_file_sha256", None)
        identity = (
            query.artifact_sha256,
            query.consensus_sha256,
            query.graph_sha256,
        )
        expected_identity = (
            getattr(entry, "query_artifact_sha256", None),
            getattr(entry, "consensus_sha256", None),
            getattr(entry, "graph_sha256", None),
        )
        if (
            hashlib.sha256(raw).hexdigest() != expected_file_sha256
            or identity != expected_identity
        ):
            raise ReleaseReadinessError(
                "query artifact replay differs from query-review bundle verification"
            )
        key = (query.artifact_sha256, query.consensus_sha256)
        if key in loaded:
            raise ReleaseReadinessError("query replay identities must be unique")
        loaded[key] = query
    return loaded


def _validate_replayed_test_pair_labels(
    *,
    dataset: object,
    split: object,
    query_verification: object,
    artifacts: Path,
    vf2_config: VF2LabelConfig,
    report_config: ReportContainmentConfig,
) -> Mapping[str, bool]:
    """Independently replay every test label from graphs and reviewed sources."""

    by_hash = getattr(dataset, "by_hash", None)
    test_hashes = getattr(split, "test_pair_sha256", None)
    if not isinstance(by_hash, Mapping) or not isinstance(test_hashes, tuple):
        raise ReleaseReadinessError("pair dataset/split cannot support label replay")
    queries = _load_replay_query_artifacts(
        artifacts=artifacts, query_verification=query_verification
    )
    replayed: dict[str, bool] = {}
    for pair_sha256 in test_hashes:
        pair = by_hash.get(pair_sha256)
        if pair is None:
            raise ReleaseReadinessError("test split refers to an absent graph pair")
        manifest = pair.manifest
        if manifest.pair_id in replayed:
            raise ReleaseReadinessError("test graph-pair IDs must be unique")
        if manifest.pair_kind == "benign_derived":
            if manifest.labeling_config_sha256 != vf2_config.config_sha256:
                raise ReleaseReadinessError(
                    f"benign test pair {manifest.pair_id!r} uses a foreign VF2 config"
                )
            expected = vf2_subgraph_label(
                pair.query_graph, pair.candidate_graph, vf2_config
            )
        elif manifest.pair_kind == "report_derived":
            if manifest.labeling_config_sha256 != report_config.config_sha256:
                raise ReleaseReadinessError(
                    f"report test pair {manifest.pair_id!r} uses a foreign containment config"
                )
            key = (
                manifest.query_artifact_sha256,
                manifest.review_consensus_sha256,
            )
            query = queries.get(key)
            if query is None:
                raise ReleaseReadinessError(
                    f"report test pair {manifest.pair_id!r} lacks its verified query source"
                )
            review = query.reviews[0]
            query_nodes = {node.id for node in query.graph.nodes}
            query_edges = {edge.triple for edge in query.graph.edges}
            if not set(review.attack_node_ids).issubset(query_nodes) or not set(
                review.attack_edges
            ).issubset(query_edges):
                raise ReleaseReadinessError(
                    f"reviewed annotation for {manifest.pair_id!r} is outside its query graph"
                )
            lineage = {
                "annotation_sha256": _reviewed_annotation_sha256(query),
                "candidate_source_id": query.audit_source_id,
                "candidate_source_sha256": query.audit_sha256,
                "query_artifact_sha256": query.artifact_sha256,
                "query_config_sha256": query.extractor_config_sha256,
                "query_graph_sha256": query.graph_sha256,
                "query_parent_graph_sha256": query.graph_sha256,
                "query_source_id": query.report_source_id,
                "query_source_sha256": query.report_sha256,
                "review_consensus_sha256": query.consensus_sha256,
            }
            mismatches = [
                name
                for name, expected_value in lineage.items()
                if getattr(manifest, name) != expected_value
            ]
            if mismatches:
                raise ReleaseReadinessError(
                    f"report test pair {manifest.pair_id!r} differs from reviewed "
                    "lineage: " + ", ".join(sorted(mismatches))
                )
            candidate_nodes = {node.id for node in pair.candidate_graph.nodes}
            candidate_edges = {edge.triple for edge in pair.candidate_graph.edges}
            expected = set(review.attack_node_ids).issubset(candidate_nodes) and set(
                review.attack_edges
            ).issubset(candidate_edges)
        else:  # GraphPairManifest already rejects this; retain a fail-closed gate.
            raise ReleaseReadinessError("test pair uses an unsupported pair kind")
        if manifest.label is not expected:
            raise ReleaseReadinessError(
                f"test graph-pair label does not replay for {manifest.pair_id!r}"
            )
        replayed[manifest.pair_id] = expected
    if not replayed:
        raise ReleaseReadinessError("released test split has no labels to replay")
    return replayed


def _validate_replayed_truth_closure(
    *, evidence_bundle: Path, expected_labels: Mapping[str, bool]
) -> None:
    """Compare replayed labels with independent GT and domain copies in the bundle."""

    manifest = _json_object(
        evidence_bundle / "manifest.json", "evidence bundle manifest"
    )
    rows = manifest.get("artifacts")
    if not isinstance(rows, list):
        raise ReleaseReadinessError("evidence bundle lacks its artifact catalog")
    dependencies: dict[str, Path] = {}
    evidence_paths = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ReleaseReadinessError("evidence bundle catalog row is invalid")
        relative = row.get("path")
        role = row.get("role")
        digest = row.get("sha256")
        if not isinstance(relative, str) or not isinstance(role, str):
            raise ReleaseReadinessError("evidence bundle catalog binding is invalid")
        path = _inside(evidence_bundle, relative, f"bundle catalog row {index}")
        if role == "dependency":
            dependencies[_sha256(digest, "bundle dependency SHA-256")] = path
        elif role == "evidence":
            evidence_paths.append(path)

    expected_ids = set(expected_labels)
    ground_truth_seen: set[str] = set()
    domain_seen: set[str] = set()
    parsed_truth: dict[str, GroundTruthArtifact] = {}
    for evidence_path in evidence_paths:
        evidence = _json_object(evidence_path, "paper-cell evidence")
        domain = evidence.get("evaluation_domain")
        if not isinstance(domain, Mapping):
            raise ReleaseReadinessError("paper-cell evidence lacks an observation domain")
        graph_rows = domain.get("graph_labels")
        if graph_rows is not None:
            if not isinstance(graph_rows, list):
                raise ReleaseReadinessError("observation-domain graph_labels are invalid")
            for row in graph_rows:
                if not isinstance(row, Mapping):
                    raise ReleaseReadinessError("observation-domain graph label is invalid")
                pair_id = row.get("example_id")
                if pair_id not in expected_ids:
                    continue
                label = row.get("label")
                if not isinstance(label, bool) or label is not expected_labels[pair_id]:
                    raise ReleaseReadinessError(
                        f"observation-domain graph label differs from replay for {pair_id!r}"
                    )
                domain_seen.add(pair_id)
        provenance = evidence.get("producer_provenance")
        if not isinstance(provenance, Mapping):
            raise ReleaseReadinessError("paper-cell evidence lacks producer provenance")
        sources = provenance.get("sources")
        if not isinstance(sources, list):
            raise ReleaseReadinessError("paper-cell producer sources are invalid")
        for source in sources:
            if not isinstance(source, Mapping) or not str(source.get("role", "")).startswith(
                "ground_truth:"
            ):
                continue
            digest = _sha256(source.get("file_sha256"), "ground-truth source SHA-256")
            path = dependencies.get(digest)
            if path is None:
                raise ReleaseReadinessError(
                    "ground-truth source is absent from the bundle dependency catalog"
                )
            truth = parsed_truth.get(digest)
            if truth is None:
                try:
                    truth = GroundTruthArtifact.from_dict(
                        _json_object(path, "ground-truth dependency")
                    )
                except (TypeError, ValueError) as error:
                    raise ReleaseReadinessError(
                        f"invalid ground-truth dependency: {error}"
                    ) from error
                parsed_truth[digest] = truth
            labels = truth.graph_pair_labels
            if labels is None:
                continue
            for pair_id in expected_ids.intersection(labels):
                if labels[pair_id] is not expected_labels[pair_id]:
                    raise ReleaseReadinessError(
                        f"GroundTruth graph label differs from replay for {pair_id!r}"
                    )
                ground_truth_seen.add(pair_id)
    if ground_truth_seen != expected_ids:
        raise ReleaseReadinessError(
            "GroundTruth artifacts do not cover the replayed test-pair domain; missing="
            + str(sorted(expected_ids - ground_truth_seen))
        )
    if domain_seen != expected_ids:
        raise ReleaseReadinessError(
            "observation domains do not cover the replayed test-pair domain; missing="
            + str(sorted(expected_ids - domain_seen))
        )


@dataclass(frozen=True)
class ReleaseReadinessReport:
    """Canonical summary emitted only after every release gate passes."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-release-readiness-v3"

    scenario_registry_sha256: str
    graph_pair_file_sha256: str
    graph_pair_count: int
    benign_pair_count: int
    report_pair_count: int
    positive_pair_count: int
    negative_pair_count: int
    pair_split_sha256: str
    train_pair_count: int
    validation_pair_count: int
    test_pair_count: int
    query_bundle_sha256: str
    query_artifact_count: int
    review_record_count: int
    paper_suite_plan_sha256: str
    paper_suite_ledger_sha256: str
    paper_suite_completed_points: int
    paper_suite_evaluator_id: str
    paper_suite_evaluator_sha256: str
    repository_source_tree_sha256: str
    evidence_bundle_sha256: str
    evidence_bundle_verified_runs: int
    evidence_bundle_measurement_files: int

    def _content_dict(self) -> dict[str, object]:
        return {
            "benign_pair_count": self.benign_pair_count,
            "format_version": self.FORMAT_VERSION,
            "graph_pair_count": self.graph_pair_count,
            "graph_pair_file_sha256": self.graph_pair_file_sha256,
            "negative_pair_count": self.negative_pair_count,
            "pair_split_sha256": self.pair_split_sha256,
            "paper_suite_completed_points": self.paper_suite_completed_points,
            "paper_suite_evaluator_id": self.paper_suite_evaluator_id,
            "paper_suite_evaluator_sha256": self.paper_suite_evaluator_sha256,
            "paper_suite_ledger_sha256": self.paper_suite_ledger_sha256,
            "paper_suite_plan_sha256": self.paper_suite_plan_sha256,
            "positive_pair_count": self.positive_pair_count,
            "query_artifact_count": self.query_artifact_count,
            "query_bundle_sha256": self.query_bundle_sha256,
            "report_pair_count": self.report_pair_count,
            "review_record_count": self.review_record_count,
            "repository_source_tree_sha256": self.repository_source_tree_sha256,
            "scenario_registry_sha256": self.scenario_registry_sha256,
            "evidence_bundle_measurement_files": self.evidence_bundle_measurement_files,
            "evidence_bundle_sha256": self.evidence_bundle_sha256,
            "evidence_bundle_verified_runs": self.evidence_bundle_verified_runs,
            "test_pair_count": self.test_pair_count,
            "train_pair_count": self.train_pair_count,
            "validation_pair_count": self.validation_pair_count,
        }

    @property
    def readiness_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["readiness_sha256"] = self.readiness_sha256
        return payload


def validate_release_readiness(
    *,
    repository_root: PathLike,
    artifact_root: PathLike,
    graph_pairs_path: PathLike,
    pair_split_path: PathLike,
    query_bundle_path: PathLike,
    paper_suite_plan_path: PathLike,
    paper_suite_ledger_path: PathLike,
    evidence_bundle_path: PathLike,
    expected_bundle_sha256: str,
) -> ReleaseReadinessReport:
    """Validate a complete, real paper artifact release without filling gaps.

    All artifact paths are resolved inside ``artifact_root``.  The function
    checks absence before parsing so a source-only checkout produces one clear
    inventory of missing release evidence.
    """

    repository = Path(repository_root).resolve()
    artifacts = Path(artifact_root).resolve()
    if not repository.is_dir():
        raise ReleaseReadinessError(f"repository root is not a directory: {repository}")
    if not artifacts.is_dir():
        raise ReleaseReadinessError(f"artifact root is not a directory: {artifacts}")

    expected_bundle_sha256 = _sha256(
        expected_bundle_sha256, "expected_bundle_sha256"
    )
    required = {
        "graph-pair corpus": _inside(artifacts, graph_pairs_path, "graph_pairs_path"),
        "pair split": _inside(artifacts, pair_split_path, "pair_split_path"),
        "paper-suite ledger": _inside(
            artifacts, paper_suite_ledger_path, "paper_suite_ledger_path"
        ),
        "paper-suite plan": _inside(
            artifacts, paper_suite_plan_path, "paper_suite_plan_path"
        ),
        "query-review bundle": _inside(
            artifacts, query_bundle_path, "query_bundle_path"
        ),
    }
    evidence_bundle = _inside(
        artifacts, evidence_bundle_path, "evidence_bundle_path"
    )
    missing = [
        f"{name}: {path}" for name, path in required.items() if not path.is_file()
    ]
    if not evidence_bundle.is_dir():
        missing.append(f"evidence bundle: {evidence_bundle}")
    if missing:
        raise ReleaseReadinessError(
            "release is incomplete; missing required artifacts: " + "; ".join(missing)
        )

    suite = _validate_paper_suite_closure(
        repository=repository,
        artifacts=artifacts,
        plan_path=required["paper-suite plan"],
        ledger_path=required["paper-suite ledger"],
    )
    bundle = _verify_anchored_bundle(
        repository=repository,
        bundle_path=evidence_bundle,
        expected_bundle_sha256=expected_bundle_sha256,
        expected_plan_sha256=str(suite["plan_sha256"]),
        expected_ledger_sha256=str(suite["ledger_sha256"]),
    )
    if bundle["verified_runs"] != suite["completed_points"]:
        raise ReleaseReadinessError(
            "complete ledger and evidence bundle cover different RQ run sets"
        )

    registry = load_scenario_registry(
        repository / "configs/paper_scenarios.json",
        repository_root=repository,
    )
    dataset = load_graph_pair_jsonl(required["graph-pair corpus"])
    split = load_pair_split_manifest(required["pair split"])
    validate_pair_split(dataset, split)
    if split.temporal_evidence is None:
        raise ReleaseReadinessError(
            "released pair split must contain derived chronological evidence"
        )
    if not split.validation_pair_sha256 or not split.test_pair_sha256:
        raise ReleaseReadinessError(
            "released chronological split must have non-empty validation and test sets"
        )

    query_verification = verify_query_review_bundle(
        required["query-review bundle"],
        repository_root=repository,
        artifact_root=artifacts,
    )
    reviewed_queries = {
        (entry.query_artifact_sha256, entry.consensus_sha256): entry
        for entry in query_verification.entries
    }

    vf2_config = VF2LabelConfig.from_dict(
        _json_object(repository / "configs/vf2_label.json", "VF2 label config")
    )
    report_config = ReportContainmentConfig.from_dict(
        _json_object(
            repository / "configs/report_pair_label.json",
            "report-pair label config",
        )
    )
    replayed_test_labels = _validate_replayed_test_pair_labels(
        dataset=dataset,
        split=split,
        query_verification=query_verification,
        artifacts=artifacts,
        vf2_config=vf2_config,
        report_config=report_config,
    )
    _validate_replayed_truth_closure(
        evidence_bundle=evidence_bundle,
        expected_labels=replayed_test_labels,
    )
    benign_pairs = [
        pair for pair in dataset.pairs if pair.manifest.pair_kind == "benign_derived"
    ]
    report_pairs = [
        pair for pair in dataset.pairs if pair.manifest.pair_kind == "report_derived"
    ]
    if not benign_pairs or not report_pairs:
        raise ReleaseReadinessError(
            "released graph-pair corpus must contain benign- and report-derived pairs"
        )
    if dataset.manifest.positive_count == 0 or dataset.manifest.negative_count == 0:
        raise ReleaseReadinessError(
            "released graph-pair corpus must contain positive and negative labels"
        )
    if any(
        pair.manifest.labeling_config_sha256 != vf2_config.config_sha256
        for pair in benign_pairs
    ):
        raise ReleaseReadinessError(
            "a benign-derived pair does not use configs/vf2_label.json"
        )
    if any(
        pair.manifest.labeling_config_sha256 != report_config.config_sha256
        for pair in report_pairs
    ):
        raise ReleaseReadinessError(
            "a report-derived pair does not use configs/report_pair_label.json"
        )
    unbound = [
        pair.manifest.pair_id
        for pair in report_pairs
        if (
            pair.manifest.query_artifact_sha256,
            pair.manifest.review_consensus_sha256,
        )
        not in reviewed_queries
    ]
    if unbound:
        raise ReleaseReadinessError(
            "report-derived pairs are not bound to the released query-review bundle: "
            + ", ".join(sorted(unbound))
        )
    graph_mismatches = [
        pair.manifest.pair_id
        for pair in report_pairs
        if pair.manifest.query_graph_sha256
        != reviewed_queries[
            (
                pair.manifest.query_artifact_sha256,
                pair.manifest.review_consensus_sha256,
            )
        ].graph_sha256
    ]
    if graph_mismatches:
        raise ReleaseReadinessError(
            "report-derived pair query graphs do not match their reviewed query "
            "artifacts: " + ", ".join(sorted(graph_mismatches))
        )
    report_bindings = {
        (
            pair.manifest.query_artifact_sha256,
            pair.manifest.review_consensus_sha256,
        )
        for pair in report_pairs
    }
    missing_report_pairs = [
        entry.scenario_id
        for binding, entry in reviewed_queries.items()
        if binding not in report_bindings
    ]
    if missing_report_pairs:
        raise ReleaseReadinessError(
            "reviewed queries have no report-derived graph pair: "
            + ", ".join(sorted(missing_report_pairs))
        )

    return ReleaseReadinessReport(
        scenario_registry_sha256=registry.registry_sha256,
        graph_pair_file_sha256=dataset.manifest.file_sha256,
        graph_pair_count=dataset.manifest.record_count,
        benign_pair_count=len(benign_pairs),
        report_pair_count=len(report_pairs),
        positive_pair_count=dataset.manifest.positive_count,
        negative_pair_count=dataset.manifest.negative_count,
        pair_split_sha256=split.manifest_sha256,
        train_pair_count=len(split.train_pair_sha256),
        validation_pair_count=len(split.validation_pair_sha256),
        test_pair_count=len(split.test_pair_sha256),
        query_bundle_sha256=query_verification.bundle_sha256,
        query_artifact_count=len(query_verification.entries),
        review_record_count=sum(
            len(entry.review_record_sha256) for entry in query_verification.entries
        ),
        paper_suite_plan_sha256=str(suite["plan_sha256"]),
        paper_suite_ledger_sha256=str(suite["ledger_sha256"]),
        paper_suite_completed_points=int(suite["completed_points"]),
        paper_suite_evaluator_id=str(suite["evaluator_id"]),
        paper_suite_evaluator_sha256=str(suite["evaluator_sha256"]),
        repository_source_tree_sha256=str(suite["source_tree_sha256"]),
        evidence_bundle_sha256=str(bundle["bundle_sha256"]),
        evidence_bundle_verified_runs=int(bundle["verified_runs"]),
        evidence_bundle_measurement_files=int(bundle["measurement_files"]),
    )


__all__ = [
    "ReleaseReadinessError",
    "ReleaseReadinessReport",
    "validate_release_readiness",
]
