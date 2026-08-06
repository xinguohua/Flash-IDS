"""Canonical registry for the 26 paper evaluation scenarios.

The paper table is the authority for scenario names and order.  A registry row
either binds one evaluation-ready annotation CSV or declares a reviewed
subscenario projection.  Projection rows define the evidence and consensus
contract for caller-supplied, independently reviewed materialization artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, ClassVar, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .graph import CanonicalGraph, CanonicalTriple
from .ground_truth import AttackNodeAnnotation, build_annotation_catalog
from .query import QueryGraphArtifact, canonical_graph_sha256
from .scenario_evaluation import GroundTruthArtifact


PathLike = Union[str, Path]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")

REGISTRY_FORMAT_VERSION = "attackweaver-paper-scenario-registry-v2"
PAPER_TABLE_ID = "tab:method_comparison"
DIRECT_CSV = "direct_csv"
REVIEWED_SUBSCENARIO_PROJECTION = "reviewed_subscenario_projection"
DATA_FAMILIES = ("darpa_e3", "atlas", "darpa_e5", "optc")

ANNOTATION_MANIFEST_PATH = "data/ground_truth/catalog/annotation_manifest.json"
ANNOTATION_SOURCE_ROOT_PATH = "data/ground_truth/orthrus"
ANNOTATION_CATALOG_SHA256 = (
    "d25f0a2b1fdb3229e2ef1d6c0f8ec1b461b92a5b506d92a154b43d1d78e29ab1"
)

QUERY_GRAPH_REQUIRED_PROVENANCE_FIELDS = (
    "artifact_sha256",
    "audit_sha256",
    "consensus_sha256",
    "graph_sha256",
    "report_sha256",
    "reviews",
)
MATERIALIZE_GROUND_TRUTH_INPUTS = {
    "annotation": "parent_source_annotation_or_none",
    "candidate_domain": "evidence_bound_candidate_slice",
    "dataset_sha256": "bound_dataset_sha256",
    "edge_labels": "reviewed_edge_labels",
    "graph": "canonical_scenario_graph",
    "graph_pair_labels": "reviewed_graph_pair_labels",
    "query_graph_artifact": "three_review_query_graph_artifact",
    "registry": "verified_scenario_registry",
    "scenario_id": "paper_scenario_id",
}


# (order, stable scenario ID, paper scenario name, paper data source, family)
PAPER_SCENARIO_SPECS: Tuple[Tuple[int, str, str, str, str], ...] = (
    (1, "paper-001-e3-theia-firefox-backdoor-exploit", "Firefox Backdoor Exploit", "E3-Theia", "darpa_e3"),
    (2, "paper-002-e3-theia-browser-extension-dropper", "Browser Extension Dropper", "E3-Theia", "darpa_e3"),
    (3, "paper-003-e3-theia-phishing-link-attack", "Phishing Link Attack", "E3-Theia", "darpa_e3"),
    (4, "paper-004-e3-trace-firefox-backdoor-exploit", "Firefox Backdoor Exploit", "E3-Trace", "darpa_e3"),
    (5, "paper-005-e3-trace-browser-extension-dropper", "Browser Extension Dropper", "E3-Trace", "darpa_e3"),
    (6, "paper-006-e3-cadets-nginx-backdoor-exploit", "Nginx Backdoor Exploit", "E3-Cadets", "darpa_e3"),
    (7, "paper-007-e3-cadets-nginx-backdoor-scan", "Nginx Backdoor Scan", "E3-Cadets", "darpa_e3"),
    (8, "paper-008-e3-cadets-nginx-backdoor-injection", "Nginx Backdoor Injection", "E3-Cadets", "darpa_e3"),
    (9, "paper-009-e3-clearscope-firefox-exploit-injection", "Firefox Exploit Injection", "E3-ClearScope", "darpa_e3"),
    (10, "paper-010-e3-clearscope-phishing-link-theft", "Phishing Link Theft", "E3-ClearScope", "darpa_e3"),
    (11, "paper-011-atlas-web-flash-exploit", "Web Flash Exploit", "ATLAS", "atlas"),
    (12, "paper-012-atlas-malvertising-flash-exploit", "Malvertising Flash Exploit", "ATLAS", "atlas"),
    (13, "paper-013-atlas-office-exploit-spam", "Office Exploit Spam", "ATLAS", "atlas"),
    (14, "paper-014-atlas-word-hta-malware", "Word HTA Malware", "ATLAS", "atlas"),
    (15, "paper-015-atlas-sogu-backdoor-attack", "SOGU Backdoor Attack", "ATLAS", "atlas"),
    (16, "paper-016-atlas-adobe-spoofing-attack", "Adobe Spoofing Attack", "ATLAS", "atlas"),
    (17, "paper-017-atlas-windows-journal-exploit", "Windows Journal Exploit", "ATLAS", "atlas"),
    (18, "paper-018-atlas-vbscript-memory-exploit", "VBScript Memory Exploit", "ATLAS", "atlas"),
    (19, "paper-019-atlas-rtf-delivery-attack", "RTF Delivery Attack", "ATLAS", "atlas"),
    (20, "paper-020-atlas-equation-editor-exploit", "Equation Editor Exploit", "ATLAS", "atlas"),
    (21, "paper-021-e5-theia-firefox-drakon-apt", "Firefox Drakon APT", "E5-Theia", "darpa_e5"),
    (22, "paper-022-e5-theia-binfmt-elevate-setup", "BinFmt Elevate Setup", "E5-Theia", "darpa_e5"),
    (23, "paper-023-e5-theia-firefox-drakon-apt-binfmt", "Firefox Drakon APT BinFmt", "E5-Theia", "darpa_e5"),
    (24, "paper-024-e5-cadets-nginx-drakon-apt-1", "Nginx Drakon APT 1", "E5-Cadets", "darpa_e5"),
    (25, "paper-025-e5-cadets-nginx-drakon-apt-2", "Nginx Drakon APT 2", "E5-Cadets", "darpa_e5"),
    (26, "paper-026-optc-plain-powershell-empire", "Plain PowerShell Empire", "OpTC", "optc"),
)

_EXPECTED_DIRECT_PATHS = {
    "paper-001-e3-theia-firefox-backdoor-exploit": "E3-THEIA/node_Firefox_Backdoor_Drakon_In_Memory.csv",
    "paper-002-e3-theia-browser-extension-dropper": "E3-THEIA/node_Browser_Extension_Drakon_Dropper.csv",
    "paper-004-e3-trace-firefox-backdoor-exploit": "E3-TRACE/node_trace_e3_firefox_0410.csv",
    "paper-006-e3-cadets-nginx-backdoor-exploit": "E3-CADETS/node_Nginx_Backdoor_06.csv",
    "paper-007-e3-cadets-nginx-backdoor-scan": "E3-CADETS/node_Nginx_Backdoor_12.csv",
    "paper-008-e3-cadets-nginx-backdoor-injection": "E3-CADETS/node_Nginx_Backdoor_13.csv",
    "paper-009-e3-clearscope-firefox-exploit-injection": "E3-CLEARSCOPE/node_clearscope_e3_firefox_0411.csv",
    "paper-011-atlas-web-flash-exploit": "atlasv2_h1/node_h1_s1.csv",
    "paper-012-atlas-malvertising-flash-exploit": "atlasv2_h1/node_h1_s2.csv",
    "paper-013-atlas-office-exploit-spam": "atlasv2_h1/node_h1_s3.csv",
    "paper-014-atlas-word-hta-malware": "atlasv2_h1/node_h1_s4.csv",
    "paper-015-atlas-sogu-backdoor-attack": "atlasv2_h1/node_h1_m1.csv",
    "paper-016-atlas-adobe-spoofing-attack": "atlasv2_h1/node_h1_m2.csv",
    "paper-017-atlas-windows-journal-exploit": "atlasv2_h1/node_h1_m3.csv",
    "paper-018-atlas-vbscript-memory-exploit": "atlasv2_h1/node_h1_m4.csv",
    "paper-019-atlas-rtf-delivery-attack": "atlasv2_h1/node_h1_m5.csv",
    "paper-020-atlas-equation-editor-exploit": "atlasv2_h1/node_h1_m6.csv",
    "paper-023-e5-theia-firefox-drakon-apt-binfmt": "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv",
    "paper-024-e5-cadets-nginx-drakon-apt-1": "E5-CADETS/node_Nginx_Drakon_APT.csv",
    "paper-025-e5-cadets-nginx-drakon-apt-2": "E5-CADETS/node_Nginx_Drakon_APT_17.csv",
    "paper-026-optc-plain-powershell-empire": "h201/node_h201_0923.csv",
}
_EXPECTED_PROJECTIONS = {
    "paper-003-e3-theia-phishing-link-attack": (
        "E3-THEIA",
        "E3-THEIA/node_Phishing_E_mail_Link.csv",
    ),
    "paper-005-e3-trace-browser-extension-dropper": (
        "E3-TRACE",
        "E3-TRACE/node_trace_e3_pine_0413.csv",
    ),
    "paper-010-e3-clearscope-phishing-link-theft": (
        "E3-CLEARSCOPE",
        None,
    ),
    "paper-021-e5-theia-firefox-drakon-apt": (
        "E5-THEIA",
        "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv",
    ),
    "paper-022-e5-theia-binfmt-elevate-setup": (
        "E5-THEIA",
        "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv",
    ),
}
_EXPECTED_PROJECTION_EVIDENCE_SHA256 = {
    "paper-003-e3-theia-phishing-link-attack": "cd6a93b8557ff5e9de713d3febecf7183ec459aaaf18e866035dbc45e366ddfe",
    "paper-005-e3-trace-browser-extension-dropper": "8ba0d7d60c247694a98ed9e90de7337e66e648932cab5c3ff0a0680802a0566b",
    "paper-010-e3-clearscope-phishing-link-theft": "8c37837a95a02d1f0dc06ba98b742c9d5875d68a06408618e27edc9c4b2f0bdb",
    "paper-021-e5-theia-firefox-drakon-apt": "7074ad58ed67f1b9276c21c22e523f74f1b1ab8f53a1173be78db4f53abc99c4",
    "paper-022-e5-theia-binfmt-elevate-setup": "d66c1299a6d168f27cb47029ed5fc1081d7022959da0cca4b7eddfaf1041d330",
}


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("registry content must be strict JSON") from error


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _strict_json_loads(text: str) -> Any:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=reject_duplicates)


def _exact_keys(payload: Mapping[str, Any], expected: Iterable[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    if value != value.strip():
        raise ValueError(f"{name} cannot contain surrounding whitespace")
    return value


def _digest(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _relative_path(name: str, value: object) -> str:
    text = _text(name, value)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"{name} must be a normalized repository-relative path")
    return text


def _git_commit(name: str, value: object) -> str:
    if not isinstance(value, str) or _GIT_COMMIT.fullmatch(value) is None:
        raise ValueError(f"{name} must be a full lowercase Git commit")
    return value


def _https_url(name: str, value: object) -> str:
    url = _text(name, value)
    if not url.startswith("https://"):
        raise ValueError(f"{name} must use https")
    return url


def _rfc3339(name: str, value: object) -> str:
    timestamp = _text(name, value)
    parsed = timestamp[:-1] + "+00:00" if timestamp.endswith("Z") else timestamp
    try:
        instant = datetime.fromisoformat(parsed)
    except ValueError as error:
        raise ValueError(f"{name} must be an RFC 3339 timestamp") from error
    if instant.tzinfo is None:
        raise ValueError(f"{name} must include an explicit UTC offset")
    return timestamp


@dataclass(frozen=True)
class AnnotationCatalogReference:
    manifest_path: str
    source_root_path: str
    catalog_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "manifest_path", _relative_path("manifest_path", self.manifest_path))
        object.__setattr__(self, "source_root_path", _relative_path("source_root_path", self.source_root_path))
        object.__setattr__(self, "catalog_sha256", _digest("catalog_sha256", self.catalog_sha256))

    def to_dict(self) -> Dict[str, str]:
        return {
            "catalog_sha256": self.catalog_sha256,
            "manifest_path": self.manifest_path,
            "source_root_path": self.source_root_path,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AnnotationCatalogReference":
        _exact_keys(payload, ("catalog_sha256", "manifest_path", "source_root_path"), "annotation catalog reference")
        return cls(
            manifest_path=payload["manifest_path"],
            source_root_path=payload["source_root_path"],
            catalog_sha256=payload["catalog_sha256"],
        )


@dataclass(frozen=True)
class SourceCsvBinding:
    annotation_scenario_id: str
    relative_path: str
    source_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "annotation_scenario_id", _text("annotation_scenario_id", self.annotation_scenario_id))
        relative = _relative_path("relative_path", self.relative_path)
        if Path(relative).suffix.lower() != ".csv":
            raise ValueError("relative_path must identify a CSV annotation")
        expected_id = str(Path(relative).with_suffix("")).replace("\\", "/")
        if self.annotation_scenario_id != expected_id:
            raise ValueError("annotation_scenario_id must be derived from relative_path")
        object.__setattr__(self, "relative_path", relative)
        object.__setattr__(self, "source_sha256", _digest("source_sha256", self.source_sha256))

    def to_dict(self) -> Dict[str, str]:
        return {
            "annotation_scenario_id": self.annotation_scenario_id,
            "relative_path": self.relative_path,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SourceCsvBinding":
        _exact_keys(payload, ("annotation_scenario_id", "relative_path", "source_sha256"), "source CSV binding")
        return cls(
            annotation_scenario_id=payload["annotation_scenario_id"],
            relative_path=payload["relative_path"],
            source_sha256=payload["source_sha256"],
        )


@dataclass(frozen=True)
class EvidenceSourceBinding:
    """Immutable provenance for one report or raw-window evidence object."""

    source_id: str
    source_kind: str
    repository_url: str
    git_commit: str
    repository_path: str
    local_path: Optional[str]
    sha256: str

    SOURCE_KINDS: ClassVar[Tuple[str, ...]] = (
        "historical_event_csv",
        "historical_node_csv",
        "official_report",
        "raw_window_registry",
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _text("source_id", self.source_id))
        kind = _text("source_kind", self.source_kind)
        if kind not in self.SOURCE_KINDS:
            raise ValueError(f"source_kind must be one of {self.SOURCE_KINDS}")
        object.__setattr__(self, "source_kind", kind)
        object.__setattr__(
            self, "repository_url", _https_url("repository_url", self.repository_url)
        )
        object.__setattr__(self, "git_commit", _git_commit("git_commit", self.git_commit))
        object.__setattr__(
            self,
            "repository_path",
            _relative_path("repository_path", self.repository_path),
        )
        if self.local_path is not None:
            object.__setattr__(
                self, "local_path", _relative_path("local_path", self.local_path)
            )
        object.__setattr__(self, "sha256", _digest("sha256", self.sha256))

    def to_dict(self) -> Dict[str, object]:
        return {
            "git_commit": self.git_commit,
            "local_path": self.local_path,
            "repository_path": self.repository_path,
            "repository_url": self.repository_url,
            "sha256": self.sha256,
            "source_id": self.source_id,
            "source_kind": self.source_kind,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceSourceBinding":
        _exact_keys(
            payload,
            (
                "git_commit",
                "local_path",
                "repository_path",
                "repository_url",
                "sha256",
                "source_id",
                "source_kind",
            ),
            "evidence source binding",
        )
        local_path = payload["local_path"]
        if local_path is not None and not isinstance(local_path, str):
            raise TypeError("local_path must be text or null")
        return cls(
            source_id=payload["source_id"],
            source_kind=payload["source_kind"],
            repository_url=payload["repository_url"],
            git_commit=payload["git_commit"],
            repository_path=payload["repository_path"],
            local_path=local_path,
            sha256=payload["sha256"],
        )


@dataclass(frozen=True)
class EvidenceWindow:
    start: str
    end: str
    basis: str

    def __post_init__(self) -> None:
        start = _rfc3339("window.start", self.start)
        end = _rfc3339("window.end", self.end)
        start_value = datetime.fromisoformat(
            start[:-1] + "+00:00" if start.endswith("Z") else start
        )
        end_value = datetime.fromisoformat(
            end[:-1] + "+00:00" if end.endswith("Z") else end
        )
        if end_value < start_value:
            raise ValueError("window.end must not precede window.start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "basis", _text("window.basis", self.basis))

    def to_dict(self) -> Dict[str, str]:
        return {"basis": self.basis, "end": self.end, "start": self.start}

    @property
    def window_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EvidenceWindow":
        _exact_keys(payload, ("basis", "end", "start"), "evidence window")
        return cls(start=payload["start"], end=payload["end"], basis=payload["basis"])


@dataclass(frozen=True)
class ProjectionEvidenceBinding:
    """Hashed report, section, window, target, IOC, and slice evidence."""

    official_report: EvidenceSourceBinding
    report_section: str
    report_section_sha256: str
    raw_window_sources: Tuple[EvidenceSourceBinding, ...]
    window: EvidenceWindow
    window_sha256: str
    targets: Tuple[str, ...]
    targets_sha256: str
    iocs: Tuple[str, ...]
    iocs_sha256: str
    candidate_slice_rule: str
    candidate_slice_rule_sha256: str
    evidence_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.official_report, EvidenceSourceBinding):
            raise TypeError("official_report must be an EvidenceSourceBinding")
        if self.official_report.source_kind != "official_report":
            raise ValueError("official_report must use source_kind=official_report")
        section = _text("report_section", self.report_section)
        object.__setattr__(self, "report_section", section)
        raw_sources = tuple(self.raw_window_sources)
        if not raw_sources or not all(
            isinstance(source, EvidenceSourceBinding) for source in raw_sources
        ):
            raise ValueError("raw_window_sources must contain evidence bindings")
        if any(source.source_kind == "official_report" for source in raw_sources):
            raise ValueError("raw_window_sources cannot contain an official report")
        if tuple(source.source_id for source in raw_sources) != tuple(
            sorted(source.source_id for source in raw_sources)
        ) or len({source.source_id for source in raw_sources}) != len(raw_sources):
            raise ValueError("raw_window_sources must be unique and sorted by source_id")
        object.__setattr__(self, "raw_window_sources", raw_sources)
        if not isinstance(self.window, EvidenceWindow):
            raise TypeError("window must be an EvidenceWindow")
        for name in ("targets", "iocs"):
            values = tuple(_text(name[:-1], value) for value in getattr(self, name))
            if not values or values != tuple(sorted(values)) or len(values) != len(set(values)):
                raise ValueError(f"{name} must be non-empty, unique, and sorted")
            object.__setattr__(self, name, values)
        rule = _text("candidate_slice_rule", self.candidate_slice_rule)
        object.__setattr__(self, "candidate_slice_rule", rule)

        expected_hashes = {
            "report_section_sha256": _canonical_sha256(section),
            "window_sha256": self.window.window_sha256,
            "targets_sha256": _canonical_sha256(list(self.targets)),
            "iocs_sha256": _canonical_sha256(list(self.iocs)),
            "candidate_slice_rule_sha256": _canonical_sha256(rule),
        }
        for name, expected in expected_hashes.items():
            supplied = _digest(name, getattr(self, name))
            if supplied != expected:
                raise ValueError(f"{name} does not match canonical evidence content")
        supplied_evidence = _digest("evidence_sha256", self.evidence_sha256)
        if supplied_evidence != _canonical_sha256(self._content_dict()):
            raise ValueError("evidence_sha256 does not match canonical evidence content")

    def _content_dict(self) -> Dict[str, object]:
        return {
            "candidate_slice_rule": self.candidate_slice_rule,
            "candidate_slice_rule_sha256": self.candidate_slice_rule_sha256,
            "iocs": list(self.iocs),
            "iocs_sha256": self.iocs_sha256,
            "official_report": self.official_report.to_dict(),
            "raw_window_sources": [source.to_dict() for source in self.raw_window_sources],
            "report_section": self.report_section,
            "report_section_sha256": self.report_section_sha256,
            "targets": list(self.targets),
            "targets_sha256": self.targets_sha256,
            "window": self.window.to_dict(),
            "window_sha256": self.window_sha256,
        }

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["evidence_sha256"] = self.evidence_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProjectionEvidenceBinding":
        expected = (
            "candidate_slice_rule",
            "candidate_slice_rule_sha256",
            "evidence_sha256",
            "iocs",
            "iocs_sha256",
            "official_report",
            "raw_window_sources",
            "report_section",
            "report_section_sha256",
            "targets",
            "targets_sha256",
            "window",
            "window_sha256",
        )
        _exact_keys(payload, expected, "projection evidence binding")
        report = payload["official_report"]
        raw_sources = payload["raw_window_sources"]
        window = payload["window"]
        targets = payload["targets"]
        iocs = payload["iocs"]
        if not isinstance(report, Mapping) or not isinstance(window, Mapping):
            raise TypeError("official_report and window must be JSON objects")
        if not isinstance(raw_sources, list) or not all(
            isinstance(source, Mapping) for source in raw_sources
        ):
            raise TypeError("raw_window_sources must be a JSON object array")
        if not isinstance(targets, list) or not isinstance(iocs, list):
            raise TypeError("targets and iocs must be JSON arrays")
        return cls(
            official_report=EvidenceSourceBinding.from_dict(report),
            report_section=payload["report_section"],
            report_section_sha256=payload["report_section_sha256"],
            raw_window_sources=tuple(
                EvidenceSourceBinding.from_dict(source) for source in raw_sources
            ),
            window=EvidenceWindow.from_dict(window),
            window_sha256=payload["window_sha256"],
            targets=tuple(targets),
            targets_sha256=payload["targets_sha256"],
            iocs=tuple(iocs),
            iocs_sha256=payload["iocs_sha256"],
            candidate_slice_rule=payload["candidate_slice_rule"],
            candidate_slice_rule_sha256=payload["candidate_slice_rule_sha256"],
            evidence_sha256=payload["evidence_sha256"],
        )


@dataclass(frozen=True)
class QueryGraphArtifactContract:
    """Positive contract for the already-implemented QueryGraphArtifact type."""

    query_graph_format_version: str
    expert_review_format_version: str
    required_reviewer_count: int
    required_reviewer_role: str
    reviewer_identity_rule: str
    independent_review_sha256_rule: str
    consensus_rule: str
    required_provenance_fields: Tuple[str, ...]

    EXPECTED: ClassVar[Mapping[str, object]] = {
        "consensus_rule": "unanimous_approval_on_one_consensus_sha256",
        "expert_review_format_version": "attackweaver-expert-review-v1",
        "independent_review_sha256_rule": "three_distinct_caller_supplied_digests",
        "query_graph_format_version": "attackweaver-query-graph-v1",
        "required_provenance_fields": list(QUERY_GRAPH_REQUIRED_PROVENANCE_FIELDS),
        "required_reviewer_count": 3,
        "required_reviewer_role": "doctoral_researcher_in_system_security",
        "reviewer_identity_rule": "three_distinct_caller_supplied_identities",
    }

    def __post_init__(self) -> None:
        for name in (
            "query_graph_format_version",
            "expert_review_format_version",
            "required_reviewer_role",
            "reviewer_identity_rule",
            "independent_review_sha256_rule",
            "consensus_rule",
        ):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        _positive_int("required_reviewer_count", self.required_reviewer_count)
        fields = tuple(_text("required_provenance_field", value) for value in self.required_provenance_fields)
        if len(fields) != len(set(fields)):
            raise ValueError("required_provenance_fields must be unique")
        object.__setattr__(self, "required_provenance_fields", fields)
        if self.to_dict() != dict(self.EXPECTED):
            raise ValueError("query graph artifact contract must match the three-review protocol")

    def to_dict(self) -> Dict[str, object]:
        return {
            "consensus_rule": self.consensus_rule,
            "expert_review_format_version": self.expert_review_format_version,
            "independent_review_sha256_rule": self.independent_review_sha256_rule,
            "query_graph_format_version": self.query_graph_format_version,
            "required_provenance_fields": list(self.required_provenance_fields),
            "required_reviewer_count": self.required_reviewer_count,
            "required_reviewer_role": self.required_reviewer_role,
            "reviewer_identity_rule": self.reviewer_identity_rule,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QueryGraphArtifactContract":
        _exact_keys(payload, cls.EXPECTED, "query graph artifact contract")
        fields = payload["required_provenance_fields"]
        if not isinstance(fields, list):
            raise TypeError("required_provenance_fields must be a JSON array")
        return cls(
            query_graph_format_version=payload["query_graph_format_version"],
            expert_review_format_version=payload["expert_review_format_version"],
            required_reviewer_count=payload["required_reviewer_count"],
            required_reviewer_role=payload["required_reviewer_role"],
            reviewer_identity_rule=payload["reviewer_identity_rule"],
            independent_review_sha256_rule=payload["independent_review_sha256_rule"],
            consensus_rule=payload["consensus_rule"],
            required_provenance_fields=tuple(fields),
        )


@dataclass(frozen=True)
class ReviewedSubscenarioProjection:
    parent_source_family: str
    parent_source_csv: Optional[SourceCsvBinding]
    evidence: ProjectionEvidenceBinding
    query_graph_artifact_contract: QueryGraphArtifactContract
    materialize_ground_truth_inputs: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parent_source_family", _text("parent_source_family", self.parent_source_family))
        if self.parent_source_csv is not None and not isinstance(self.parent_source_csv, SourceCsvBinding):
            raise TypeError("parent_source_csv must be a SourceCsvBinding or None")
        if not isinstance(self.evidence, ProjectionEvidenceBinding):
            raise TypeError("evidence must be a ProjectionEvidenceBinding")
        if not isinstance(self.query_graph_artifact_contract, QueryGraphArtifactContract):
            raise TypeError("query_graph_artifact_contract must be a QueryGraphArtifactContract")
        if not isinstance(self.materialize_ground_truth_inputs, Mapping):
            raise TypeError("materialize_ground_truth_inputs must be a JSON object")
        inputs = {
            _text("materialize input name", key): _text("materialize input binding", value)
            for key, value in self.materialize_ground_truth_inputs.items()
        }
        if inputs != MATERIALIZE_GROUND_TRUTH_INPUTS:
            raise ValueError("materialize_ground_truth_inputs must match the reviewed projection contract")
        object.__setattr__(self, "materialize_ground_truth_inputs", dict(sorted(inputs.items())))

    def to_dict(self) -> Dict[str, object]:
        return {
            "evidence": self.evidence.to_dict(),
            "materialize_ground_truth_inputs": dict(self.materialize_ground_truth_inputs),
            "parent_source_csv": None if self.parent_source_csv is None else self.parent_source_csv.to_dict(),
            "parent_source_family": self.parent_source_family,
            "query_graph_artifact_contract": self.query_graph_artifact_contract.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReviewedSubscenarioProjection":
        _exact_keys(
            payload,
            (
                "evidence",
                "materialize_ground_truth_inputs",
                "parent_source_csv",
                "parent_source_family",
                "query_graph_artifact_contract",
            ),
            "reviewed subscenario projection",
        )
        parent = payload["parent_source_csv"]
        if parent is not None and not isinstance(parent, Mapping):
            raise TypeError("parent_source_csv must be a JSON object or null")
        contract = payload["query_graph_artifact_contract"]
        evidence = payload["evidence"]
        inputs = payload["materialize_ground_truth_inputs"]
        if (
            not isinstance(contract, Mapping)
            or not isinstance(evidence, Mapping)
            or not isinstance(inputs, Mapping)
        ):
            raise TypeError("projection contracts must be JSON objects")
        return cls(
            parent_source_family=payload["parent_source_family"],
            parent_source_csv=None if parent is None else SourceCsvBinding.from_dict(parent),
            evidence=ProjectionEvidenceBinding.from_dict(evidence),
            query_graph_artifact_contract=QueryGraphArtifactContract.from_dict(contract),
            materialize_ground_truth_inputs=inputs,
        )


@dataclass(frozen=True)
class PaperScenario:
    order: int
    scenario_id: str
    scenario_name: str
    data_source: str
    data_family: str
    materialization_mode: str
    direct_csv: Optional[SourceCsvBinding]
    reviewed_subscenario_projection: Optional[ReviewedSubscenarioProjection]

    def __post_init__(self) -> None:
        _positive_int("order", self.order)
        for name in ("scenario_id", "scenario_name", "data_source", "data_family", "materialization_mode"):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        if self.data_family not in DATA_FAMILIES:
            raise ValueError(f"data_family must be one of {DATA_FAMILIES}")
        if self.materialization_mode == DIRECT_CSV:
            if not isinstance(self.direct_csv, SourceCsvBinding) or self.reviewed_subscenario_projection is not None:
                raise ValueError("direct_csv mode requires exactly one direct CSV binding")
        elif self.materialization_mode == REVIEWED_SUBSCENARIO_PROJECTION:
            if self.direct_csv is not None or not isinstance(self.reviewed_subscenario_projection, ReviewedSubscenarioProjection):
                raise ValueError("reviewed_subscenario_projection mode requires exactly one projection contract")
        else:
            raise ValueError("unsupported materialization_mode")

    def to_dict(self) -> Dict[str, object]:
        return {
            "data_family": self.data_family,
            "data_source": self.data_source,
            "direct_csv": None if self.direct_csv is None else self.direct_csv.to_dict(),
            "materialization_mode": self.materialization_mode,
            "order": self.order,
            "reviewed_subscenario_projection": (
                None
                if self.reviewed_subscenario_projection is None
                else self.reviewed_subscenario_projection.to_dict()
            ),
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
        }

    @property
    def entry_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperScenario":
        _exact_keys(
            payload,
            (
                "data_family",
                "data_source",
                "direct_csv",
                "materialization_mode",
                "order",
                "reviewed_subscenario_projection",
                "scenario_id",
                "scenario_name",
            ),
            "paper scenario",
        )
        direct = payload["direct_csv"]
        projection = payload["reviewed_subscenario_projection"]
        if direct is not None and not isinstance(direct, Mapping):
            raise TypeError("direct_csv must be a JSON object or null")
        if projection is not None and not isinstance(projection, Mapping):
            raise TypeError("reviewed_subscenario_projection must be a JSON object or null")
        return cls(
            order=payload["order"],
            scenario_id=payload["scenario_id"],
            scenario_name=payload["scenario_name"],
            data_source=payload["data_source"],
            data_family=payload["data_family"],
            materialization_mode=payload["materialization_mode"],
            direct_csv=None if direct is None else SourceCsvBinding.from_dict(direct),
            reviewed_subscenario_projection=(
                None if projection is None else ReviewedSubscenarioProjection.from_dict(projection)
            ),
        )


@dataclass(frozen=True)
class ScenarioRegistry:
    FORMAT_VERSION: ClassVar[str] = REGISTRY_FORMAT_VERSION

    paper_table: str
    annotation_catalog: AnnotationCatalogReference
    scenarios: Tuple[PaperScenario, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "paper_table", _text("paper_table", self.paper_table))
        if self.paper_table != PAPER_TABLE_ID:
            raise ValueError(f"paper_table must be {PAPER_TABLE_ID!r}")
        if not isinstance(self.annotation_catalog, AnnotationCatalogReference):
            raise TypeError("annotation_catalog must be an AnnotationCatalogReference")
        if self.annotation_catalog.to_dict() != {
            "catalog_sha256": ANNOTATION_CATALOG_SHA256,
            "manifest_path": ANNOTATION_MANIFEST_PATH,
            "source_root_path": ANNOTATION_SOURCE_ROOT_PATH,
        }:
            raise ValueError("annotation_catalog must bind the released annotation catalog")
        scenarios = tuple(self.scenarios)
        if len(scenarios) != 26 or not all(isinstance(row, PaperScenario) for row in scenarios):
            raise ValueError("registry must contain exactly 26 paper scenarios")
        actual_specs = tuple(
            (row.order, row.scenario_id, row.scenario_name, row.data_source, row.data_family)
            for row in scenarios
        )
        if actual_specs != PAPER_SCENARIO_SPECS:
            raise ValueError("scenario names, data sources, IDs, families, and order must match the paper table")
        if len({row.scenario_id for row in scenarios}) != 26:
            raise ValueError("scenario IDs must be unique")
        if {row.data_family for row in scenarios} != set(DATA_FAMILIES):
            raise ValueError("registry must contain all four data families")
        direct_paths = []
        for row in scenarios:
            expected_direct = _EXPECTED_DIRECT_PATHS.get(row.scenario_id)
            expected_projection = _EXPECTED_PROJECTIONS.get(row.scenario_id)
            if expected_direct is not None:
                if row.materialization_mode != DIRECT_CSV or row.direct_csv is None:
                    raise ValueError(f"{row.scenario_id} must use its direct CSV binding")
                if row.direct_csv.relative_path != expected_direct:
                    raise ValueError(f"{row.scenario_id} direct CSV does not match the paper scenario")
                direct_paths.append(row.direct_csv.relative_path)
            elif expected_projection is not None:
                if row.materialization_mode != REVIEWED_SUBSCENARIO_PROJECTION:
                    raise ValueError(f"{row.scenario_id} must use a reviewed subscenario projection")
                projection = row.reviewed_subscenario_projection
                if projection is None:
                    raise ValueError(f"{row.scenario_id} projection contract is required")
                expected_family, expected_parent_path = expected_projection
                parent_path = None if projection.parent_source_csv is None else projection.parent_source_csv.relative_path
                if (projection.parent_source_family, parent_path) != (expected_family, expected_parent_path):
                    raise ValueError(f"{row.scenario_id} projection parent binding does not match the paper scenario")
                if (
                    projection.evidence.evidence_sha256
                    != _EXPECTED_PROJECTION_EVIDENCE_SHA256[row.scenario_id]
                ):
                    raise ValueError(
                        f"{row.scenario_id} projection evidence does not match the released evidence contract"
                    )
            else:  # pragma: no cover - constants are kept exhaustive
                raise ValueError(f"no binding rule for {row.scenario_id}")
        if len(direct_paths) != len(set(direct_paths)):
            raise ValueError("direct CSV bindings must be unique")
        object.__setattr__(self, "scenarios", scenarios)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "annotation_catalog": self.annotation_catalog.to_dict(),
            "format_version": self.FORMAT_VERSION,
            "paper_table": self.paper_table,
            "scenario_count": len(self.scenarios),
            "scenarios": [row.to_dict() for row in self.scenarios],
        }

    @property
    def registry_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["registry_sha256"] = self.registry_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScenarioRegistry":
        _exact_keys(
            payload,
            (
                "annotation_catalog",
                "format_version",
                "paper_table",
                "registry_sha256",
                "scenario_count",
                "scenarios",
            ),
            "scenario registry",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported scenario registry format_version")
        count = _positive_int("scenario_count", payload["scenario_count"])
        raw_scenarios = payload["scenarios"]
        catalog = payload["annotation_catalog"]
        if not isinstance(raw_scenarios, list) or not isinstance(catalog, Mapping):
            raise TypeError("scenario registry arrays and objects use invalid JSON types")
        if count != len(raw_scenarios):
            raise ValueError("scenario_count must equal the scenarios array length")
        registry = cls(
            paper_table=payload["paper_table"],
            annotation_catalog=AnnotationCatalogReference.from_dict(catalog),
            scenarios=tuple(PaperScenario.from_dict(row) for row in raw_scenarios),
        )
        supplied_hash = _digest("registry_sha256", payload["registry_sha256"])
        if supplied_hash != registry.registry_sha256:
            raise ValueError("registry_sha256 does not match canonical registry content")
        return registry


@dataclass(frozen=True)
class ScenarioEvaluationPlanPoint:
    order: int
    scenario_id: str
    scenario_name: str
    data_source: str
    data_family: str
    materialization_mode: str
    scenario_entry_sha256: str
    registry_sha256: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "data_family": self.data_family,
            "data_source": self.data_source,
            "materialization_mode": self.materialization_mode,
            "order": self.order,
            "registry_sha256": self.registry_sha256,
            "scenario_entry_sha256": self.scenario_entry_sha256,
            "scenario_id": self.scenario_id,
            "scenario_name": self.scenario_name,
        }


@dataclass(frozen=True)
class CandidateDomainArtifact:
    """Exact candidate graph domain reviewed for one projection scenario."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-candidate-domain-v1"

    scenario_id: str
    scenario_entry_sha256: str
    evidence_sha256: str
    dataset_sha256: str
    graph_sha256: str
    node_ids: Tuple[str, ...]
    edges: Tuple[CanonicalTriple, ...]
    candidate_slice_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _text("scenario_id", self.scenario_id))
        for name in (
            "scenario_entry_sha256",
            "evidence_sha256",
            "dataset_sha256",
            "graph_sha256",
            "candidate_slice_sha256",
        ):
            object.__setattr__(self, name, _digest(name, getattr(self, name)))
        nodes = tuple(_text("candidate node ID", value) for value in self.node_ids)
        if not nodes or nodes != tuple(sorted(nodes)) or len(nodes) != len(set(nodes)):
            raise ValueError("candidate node IDs must be non-empty, unique, and sorted")
        triples = tuple(self.edges)
        if not all(isinstance(edge, CanonicalTriple) for edge in triples):
            raise TypeError("candidate edges must be CanonicalTriple values")
        if triples != tuple(sorted(triples)) or len(triples) != len(set(triples)):
            raise ValueError("candidate edges must be unique and sorted")
        if any(edge.head not in nodes or edge.tail not in nodes for edge in triples):
            raise ValueError("every candidate edge endpoint must be a candidate node")
        object.__setattr__(self, "node_ids", nodes)
        object.__setattr__(self, "edges", triples)
        if self.candidate_slice_sha256 != _canonical_sha256(self._content_dict()):
            raise ValueError("candidate_slice_sha256 does not match candidate content")

    def _content_dict(self) -> Dict[str, object]:
        return {
            "dataset_sha256": self.dataset_sha256,
            "edges": [
                {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
                for edge in self.edges
            ],
            "evidence_sha256": self.evidence_sha256,
            "format_version": self.FORMAT_VERSION,
            "graph_sha256": self.graph_sha256,
            "node_ids": list(self.node_ids),
            "scenario_entry_sha256": self.scenario_entry_sha256,
            "scenario_id": self.scenario_id,
        }

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["candidate_slice_sha256"] = self.candidate_slice_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CandidateDomainArtifact":
        _exact_keys(
            payload,
            (
                "candidate_slice_sha256",
                "dataset_sha256",
                "edges",
                "evidence_sha256",
                "format_version",
                "graph_sha256",
                "node_ids",
                "scenario_entry_sha256",
                "scenario_id",
            ),
            "candidate domain artifact",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported candidate domain format_version")
        raw_nodes = payload["node_ids"]
        raw_edges = payload["edges"]
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise TypeError("candidate node_ids and edges must be JSON arrays")
        triples = []
        for raw in raw_edges:
            _exact_keys(raw, ("head", "relation", "tail"), "candidate edge")
            triples.append(
                CanonicalTriple(
                    _text("candidate edge head", raw["head"]),
                    _text("candidate edge relation", raw["relation"]),
                    _text("candidate edge tail", raw["tail"]),
                )
            )
        return cls(
            scenario_id=payload["scenario_id"],
            scenario_entry_sha256=payload["scenario_entry_sha256"],
            evidence_sha256=payload["evidence_sha256"],
            dataset_sha256=payload["dataset_sha256"],
            graph_sha256=payload["graph_sha256"],
            node_ids=tuple(raw_nodes),
            edges=tuple(triples),
            candidate_slice_sha256=payload["candidate_slice_sha256"],
        )


def _resolve_inside(root: Path, relative: str, name: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"{name} must resolve inside repository_root") from error
    return candidate


def _load_strict_json(path: Path, name: str) -> Mapping[str, Any]:
    try:
        payload = _strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid {name} at {path}: {error}") from error
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return payload


def _load_strict_annotations(path: Path) -> Tuple[AttackNodeAnnotation, ...]:
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"cannot read annotation JSONL at {path}: {error}") from error
    for line_number, line in enumerate(lines, start=1):
        if not line:
            raise ValueError(f"blank annotation JSONL row at line {line_number}")
        try:
            payload = _strict_json_loads(line)
            if not isinstance(payload, Mapping):
                raise TypeError("annotation row must be a JSON object")
            rows.append(AttackNodeAnnotation.from_dict(payload))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError(f"invalid annotation JSONL row {line_number}: {error}") from error
    if not rows:
        raise ValueError("annotation JSONL must contain records")
    return tuple(rows)


def _projection_scenario(
    registry: ScenarioRegistry, scenario_id: str
) -> Tuple[PaperScenario, ReviewedSubscenarioProjection]:
    if not isinstance(registry, ScenarioRegistry):
        raise TypeError("registry must be a ScenarioRegistry")
    selected_id = _text("scenario_id", scenario_id)
    candidates = tuple(row for row in registry.scenarios if row.scenario_id == selected_id)
    if len(candidates) != 1:
        raise ValueError("scenario_id must select one registry row")
    scenario = candidates[0]
    projection = scenario.reviewed_subscenario_projection
    if scenario.materialization_mode != REVIEWED_SUBSCENARIO_PROJECTION or projection is None:
        raise ValueError("scenario_id must select a reviewed subscenario projection")
    return scenario, projection


def _validate_parent_annotation(
    projection: ReviewedSubscenarioProjection,
    annotation: Optional[AttackNodeAnnotation],
) -> None:
    parent = projection.parent_source_csv
    if parent is None:
        if annotation is not None:
            raise ValueError("annotation must be None when the projection has no parent CSV")
        return
    if not isinstance(annotation, AttackNodeAnnotation):
        raise TypeError("annotation must be the parent AttackNodeAnnotation")
    if (
        annotation.dataset_id != projection.parent_source_family
        or annotation.scenario_id != parent.annotation_scenario_id
        or annotation.relative_path != parent.relative_path
        or annotation.source_sha256 != parent.source_sha256
    ):
        raise ValueError("annotation must match the projection parent source binding")
    if not annotation.evaluation_ready:
        raise ValueError("projection parent annotation must be evaluation-ready")


def _resolve_graph_node_id(
    graph: CanonicalGraph,
    identifier: str,
    *,
    query_node: Optional[object] = None,
) -> str:
    scenario_by_id = {node.id: node for node in graph.nodes}
    exact = scenario_by_id.get(identifier)
    if exact is not None:
        return exact.id
    raw_id = identifier if query_node is None else getattr(query_node, "raw_id")
    matches = [node for node in graph.nodes if node.raw_id == raw_id]
    if query_node is not None:
        typed = [node for node in matches if node.type == getattr(query_node, "type")]
        if typed:
            matches = typed
        namespaced = [
            node
            for node in matches
            if node.namespace == getattr(query_node, "namespace")
        ]
        if namespaced:
            matches = namespaced
    if len(matches) != 1:
        raise ValueError(
            f"identifier {identifier!r} resolves to {len(matches)} canonical scenario nodes"
        )
    return matches[0].id


def build_reviewed_candidate_domain(
    registry: ScenarioRegistry,
    scenario_id: str,
    *,
    annotation: Optional[AttackNodeAnnotation],
    graph: CanonicalGraph,
    dataset_sha256: str,
    node_ids: Iterable[str],
    edges: Iterable[CanonicalTriple],
) -> CandidateDomainArtifact:
    """Build the exact graph slice within which expert labels may be projected."""

    scenario, projection = _projection_scenario(registry, scenario_id)
    _validate_parent_annotation(projection, annotation)
    if not isinstance(graph, CanonicalGraph) or not graph.nodes:
        raise ValueError("graph must be a non-empty CanonicalGraph")
    dataset_digest = _digest("dataset_sha256", dataset_sha256)
    candidates = tuple(sorted(_text("candidate node ID", value) for value in node_ids))
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("candidate node IDs must be non-empty and unique")
    graph_node_ids = {node.id for node in graph.nodes}
    outside_nodes = set(candidates) - graph_node_ids
    if outside_nodes:
        raise ValueError(f"candidate nodes are outside the canonical graph: {sorted(outside_nodes)}")
    candidate_edges = tuple(sorted(edges))
    if not all(isinstance(edge, CanonicalTriple) for edge in candidate_edges):
        raise TypeError("candidate edges must be CanonicalTriple values")
    if len(candidate_edges) != len(set(candidate_edges)):
        raise ValueError("candidate edges must be unique")
    graph_edges = set(graph.triples)
    outside_edges = set(candidate_edges) - graph_edges
    if outside_edges:
        raise ValueError("candidate edges must be exact edges in the canonical graph")
    if any(edge.head not in candidates or edge.tail not in candidates for edge in candidate_edges):
        raise ValueError("candidate edge endpoints must be candidate nodes")
    scenario_graph_sha256 = canonical_graph_sha256(graph)
    content = {
        "dataset_sha256": dataset_digest,
        "edges": [
            {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
            for edge in candidate_edges
        ],
        "evidence_sha256": projection.evidence.evidence_sha256,
        "format_version": CandidateDomainArtifact.FORMAT_VERSION,
        "graph_sha256": scenario_graph_sha256,
        "node_ids": list(candidates),
        "scenario_entry_sha256": scenario.entry_sha256,
        "scenario_id": scenario.scenario_id,
    }
    return CandidateDomainArtifact(
        scenario_id=scenario.scenario_id,
        scenario_entry_sha256=scenario.entry_sha256,
        evidence_sha256=projection.evidence.evidence_sha256,
        dataset_sha256=dataset_digest,
        graph_sha256=scenario_graph_sha256,
        node_ids=candidates,
        edges=candidate_edges,
        candidate_slice_sha256=_canonical_sha256(content),
    )


def load_scenario_registry(
    path: PathLike,
    *,
    repository_root: Optional[PathLike] = None,
) -> ScenarioRegistry:
    """Load the registry and verify every catalog, source, and binding digest."""

    registry_path = Path(path).resolve()
    payload = _load_strict_json(registry_path, "scenario registry")
    registry = ScenarioRegistry.from_dict(payload)
    root = (
        registry_path.parent.parent.resolve()
        if repository_root is None
        else Path(repository_root).resolve()
    )
    manifest_path = _resolve_inside(root, registry.annotation_catalog.manifest_path, "manifest_path")
    source_root = _resolve_inside(root, registry.annotation_catalog.source_root_path, "source_root_path")
    manifest = _load_strict_json(manifest_path, "annotation manifest")

    actual_catalog = build_annotation_catalog(source_root)
    actual_manifest = actual_catalog.to_dict()
    if manifest != actual_manifest:
        raise ValueError("annotation manifest does not match the source CSV catalog")
    if manifest.get("catalog_sha256") != registry.annotation_catalog.catalog_sha256:
        raise ValueError("annotation catalog SHA-256 does not match the registry")
    if manifest.get("source_root_name") != source_root.name:
        raise ValueError("annotation source root name does not match the manifest")

    annotations_path = manifest_path.with_name("attack_node_annotations.jsonl")
    annotations = _load_strict_annotations(annotations_path)
    if tuple(row.to_dict() for row in annotations) != tuple(
        row.to_dict() for row in actual_catalog.annotations
    ):
        raise ValueError("annotation JSONL does not match the source CSV catalog")
    annotation_by_path = {row.relative_path: row for row in annotations}

    bindings = []
    for scenario in registry.scenarios:
        if scenario.direct_csv is not None:
            bindings.append((scenario.scenario_id, scenario.direct_csv))
        projection = scenario.reviewed_subscenario_projection
        if projection is not None and projection.parent_source_csv is not None:
            bindings.append((scenario.scenario_id, projection.parent_source_csv))
    for scenario_id, binding in bindings:
        annotation = annotation_by_path.get(binding.relative_path)
        if annotation is None:
            raise ValueError(f"{scenario_id} CSV binding is outside the annotation catalog")
        if (
            annotation.scenario_id != binding.annotation_scenario_id
            or annotation.source_sha256 != binding.source_sha256
        ):
            raise ValueError(f"{scenario_id} CSV binding does not match its catalog annotation")
        if not annotation.evaluation_ready:
            raise ValueError(f"{scenario_id} CSV binding must be evaluation-ready")

    verified_local_sources: Dict[str, str] = {}
    for scenario in registry.scenarios:
        projection = scenario.reviewed_subscenario_projection
        if projection is None:
            continue
        evidence_sources = (
            projection.evidence.official_report,
            *projection.evidence.raw_window_sources,
        )
        parent = projection.parent_source_csv
        if parent is not None:
            expected_local = f"{registry.annotation_catalog.source_root_path}/{parent.relative_path}"
            if not any(
                source.source_kind == "historical_node_csv"
                and source.local_path == expected_local
                and source.sha256 == parent.source_sha256
                for source in projection.evidence.raw_window_sources
            ):
                raise ValueError(
                    f"{scenario.scenario_id} evidence must pin its parent node CSV"
                )
        for source in evidence_sources:
            prior = verified_local_sources.get(source.source_id)
            serialized = _canonical_sha256(source.to_dict())
            if prior is not None and prior != serialized:
                raise ValueError("one evidence source_id cannot identify different content")
            verified_local_sources[source.source_id] = serialized
            if source.local_path is None:
                continue
            local_path = _resolve_inside(root, source.local_path, "evidence local_path")
            try:
                actual_sha256 = hashlib.sha256(local_path.read_bytes()).hexdigest()
            except OSError as error:
                raise ValueError(f"cannot read evidence source at {local_path}: {error}") from error
            if actual_sha256 != source.sha256:
                raise ValueError(
                    f"{scenario.scenario_id} local evidence SHA-256 does not match"
                )
    return registry


def materialize_reviewed_subscenario_ground_truth(
    registry: ScenarioRegistry,
    scenario_id: str,
    *,
    annotation: Optional[AttackNodeAnnotation],
    candidate_domain: CandidateDomainArtifact,
    query_graph_artifact: QueryGraphArtifact,
    graph: CanonicalGraph,
    dataset_sha256: str,
    graph_pair_labels: Optional[Mapping[str, bool]] = None,
    edge_labels: Optional[Mapping[str, bool]] = None,
) -> GroundTruthArtifact:
    """Project three-review consensus nodes into one complete graph domain.

    The resulting ground-truth artifact is bound to the registry entry, its
    report/window evidence, candidate slice, optional parent annotation,
    reviewed query artifact, canonical scenario graph, and dataset.
    """

    scenario, projection = _projection_scenario(registry, scenario_id)
    _validate_parent_annotation(projection, annotation)
    if not isinstance(query_graph_artifact, QueryGraphArtifact):
        raise TypeError("query_graph_artifact must be a QueryGraphArtifact")
    if not isinstance(graph, CanonicalGraph) or not graph.nodes:
        raise ValueError("graph must be a non-empty CanonicalGraph")
    dataset_digest = _digest("dataset_sha256", dataset_sha256)
    scenario_graph_sha256 = canonical_graph_sha256(graph)
    if not isinstance(candidate_domain, CandidateDomainArtifact):
        raise TypeError("candidate_domain must be a CandidateDomainArtifact")
    if (
        candidate_domain.scenario_id != scenario.scenario_id
        or candidate_domain.scenario_entry_sha256 != scenario.entry_sha256
        or candidate_domain.evidence_sha256 != projection.evidence.evidence_sha256
        or candidate_domain.dataset_sha256 != dataset_digest
        or candidate_domain.graph_sha256 != scenario_graph_sha256
    ):
        raise ValueError("candidate domain must match this scenario, evidence, graph, and dataset")
    if query_graph_artifact.report_sha256 != projection.evidence.official_report.sha256:
        raise ValueError("reviewed query report must match the registered official report")
    raw_window_hashes = {
        source.sha256 for source in projection.evidence.raw_window_sources
    }
    if query_graph_artifact.audit_sha256 not in raw_window_hashes:
        raise ValueError("reviewed query audit must match one registered raw-window source")
    parent_nodes = (
        None
        if annotation is None
        else {
            _resolve_graph_node_id(graph, identifier) for identifier in annotation.node_ids
        }
    )

    # QueryGraphArtifact construction already verifies exactly three distinct
    # reviews, unanimous approval, and one shared consensus digest.  Resolve the
    # reviewed audit identifiers into this exact scenario graph without fuzzy
    # matching or content invention.
    reviewed_node_ids = query_graph_artifact.reviews[0].attack_node_ids
    query_by_id = {node.id: node for node in query_graph_artifact.graph.nodes}
    projected = []
    resolved_by_reviewed: Dict[str, str] = {}
    for reviewed_id in reviewed_node_ids:
        query_node = query_by_id.get(reviewed_id)
        resolved = _resolve_graph_node_id(graph, reviewed_id, query_node=query_node)
        projected.append(resolved)
        resolved_by_reviewed[reviewed_id] = resolved
    if len(projected) != len(set(projected)):
        raise ValueError("reviewed attack nodes must resolve to distinct scenario nodes")
    attack_node_ids = tuple(sorted(projected))
    if not set(attack_node_ids).issubset(candidate_domain.node_ids):
        raise ValueError("reviewed attack nodes must be inside the candidate domain")
    if parent_nodes is not None and not set(attack_node_ids).issubset(parent_nodes):
        raise ValueError("reviewed attack nodes must be a subset of the parent annotation")

    reviewed_edges = query_graph_artifact.reviews[0].attack_edges
    resolved_edges = {
        CanonicalTriple(
            resolved_by_reviewed[edge.head],
            edge.relation,
            resolved_by_reviewed[edge.tail],
        )
        for edge in reviewed_edges
    }
    if not resolved_edges.issubset(graph.triples):
        raise ValueError("reviewed attack edges must be exact canonical graph edges")
    if not resolved_edges.issubset(candidate_domain.edges):
        raise ValueError("reviewed attack edges must be inside the candidate domain")

    projection_payload = {
        "candidate_slice_sha256": candidate_domain.candidate_slice_sha256,
        "dataset_sha256": dataset_digest,
        "evidence_sha256": projection.evidence.evidence_sha256,
        "format_version": "attackweaver-reviewed-subscenario-ground-truth-projection-v2",
        "parent_annotation_scenario_id": None if annotation is None else annotation.scenario_id,
        "parent_annotation_sha256": None if annotation is None else annotation.source_sha256,
        "projected_attack_node_ids": list(attack_node_ids),
        "query_graph_artifact_sha256": query_graph_artifact.artifact_sha256,
        "query_graph_consensus_sha256": query_graph_artifact.consensus_sha256,
        "registry_sha256": registry.registry_sha256,
        "scenario_entry_sha256": scenario.entry_sha256,
        "scenario_graph_sha256": scenario_graph_sha256,
        "scenario_id": scenario.scenario_id,
    }
    projection_sha256 = _canonical_sha256(projection_payload)
    sources = {
        "candidate_slice": candidate_domain.candidate_slice_sha256,
        "candidate_slice_rule": projection.evidence.candidate_slice_rule_sha256,
        "dataset": dataset_digest,
        "evidence": projection.evidence.evidence_sha256,
        "evidence_iocs": projection.evidence.iocs_sha256,
        "evidence_report_section": projection.evidence.report_section_sha256,
        "evidence_targets": projection.evidence.targets_sha256,
        "evidence_window": projection.evidence.window_sha256,
        "official_report": projection.evidence.official_report.sha256,
        "query_audit": query_graph_artifact.audit_sha256,
        "query_consensus": query_graph_artifact.consensus_sha256,
        "query_graph": query_graph_artifact.graph_sha256,
        "query_graph_artifact": query_graph_artifact.artifact_sha256,
        "query_report": query_graph_artifact.report_sha256,
        "scenario_entry": scenario.entry_sha256,
        "scenario_graph": scenario_graph_sha256,
        "scenario_projection": projection_sha256,
        "scenario_registry": registry.registry_sha256,
    }
    if annotation is not None:
        sources["parent_annotation"] = annotation.source_sha256
    return GroundTruthArtifact(
        scenario_id=scenario.scenario_id,
        dataset_id=scenario.data_source,
        scenario_sha256=projection_sha256,
        dataset_sha256=dataset_digest,
        source_sha256=sources,
        all_node_ids=tuple(node.id for node in graph.nodes),
        attack_node_ids=attack_node_ids,
        graph_pair_labels=graph_pair_labels,
        edge_labels=edge_labels,
    )


def select_scenarios(
    registry: ScenarioRegistry,
    *,
    scenario_ids: Optional[Iterable[str]] = None,
    data_families: Optional[Iterable[str]] = None,
    data_sources: Optional[Iterable[str]] = None,
) -> Tuple[PaperScenario, ...]:
    """Select registry rows while preserving the paper's canonical order."""

    if not isinstance(registry, ScenarioRegistry):
        raise TypeError("registry must be a ScenarioRegistry")

    def normalize(name: str, supplied: Optional[Iterable[str]], known: Iterable[str]) -> Optional[set]:
        if supplied is None:
            return None
        if isinstance(supplied, (str, bytes)):
            raise TypeError(f"{name} must be an iterable of values")
        values = tuple(_text(f"{name} value", value) for value in supplied)
        if len(values) != len(set(values)):
            raise ValueError(f"{name} must not contain duplicates")
        unknown = set(values) - set(known)
        if unknown:
            raise ValueError(f"unknown {name}: {sorted(unknown)}")
        return set(values)

    ids = normalize("scenario_ids", scenario_ids, (row.scenario_id for row in registry.scenarios))
    families = normalize("data_families", data_families, DATA_FAMILIES)
    sources = normalize("data_sources", data_sources, (row.data_source for row in registry.scenarios))
    return tuple(
        row
        for row in registry.scenarios
        if (ids is None or row.scenario_id in ids)
        and (families is None or row.data_family in families)
        and (sources is None or row.data_source in sources)
    )


def build_evaluation_plan(registry: ScenarioRegistry) -> Tuple[ScenarioEvaluationPlanPoint, ...]:
    """Create one integrity-bound evaluation point for each of the 26 rows."""

    if not isinstance(registry, ScenarioRegistry):
        raise TypeError("registry must be a ScenarioRegistry")
    return tuple(
        ScenarioEvaluationPlanPoint(
            order=row.order,
            scenario_id=row.scenario_id,
            scenario_name=row.scenario_name,
            data_source=row.data_source,
            data_family=row.data_family,
            materialization_mode=row.materialization_mode,
            scenario_entry_sha256=row.entry_sha256,
            registry_sha256=registry.registry_sha256,
        )
        for row in registry.scenarios
    )


__all__ = [
    "ANNOTATION_CATALOG_SHA256",
    "DATA_FAMILIES",
    "DIRECT_CSV",
    "PAPER_SCENARIO_SPECS",
    "PAPER_TABLE_ID",
    "REGISTRY_FORMAT_VERSION",
    "REVIEWED_SUBSCENARIO_PROJECTION",
    "AnnotationCatalogReference",
    "CandidateDomainArtifact",
    "EvidenceSourceBinding",
    "EvidenceWindow",
    "PaperScenario",
    "ProjectionEvidenceBinding",
    "QueryGraphArtifactContract",
    "ReviewedSubscenarioProjection",
    "ScenarioEvaluationPlanPoint",
    "ScenarioRegistry",
    "SourceCsvBinding",
    "build_evaluation_plan",
    "build_reviewed_candidate_domain",
    "load_scenario_registry",
    "materialize_reviewed_subscenario_ground_truth",
    "select_scenarios",
]
