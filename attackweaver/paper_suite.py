"""Deterministic execution matrix for every AttackWeaver research question.

The module converts the paper-fixed configuration, ablation registry, sweep
registry, and 26-scenario registry into individually addressable run points.
It plans measurements without manufacturing them: a point is complete only
after its named executable path emits a hash-bound measured run record.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .experiment_runner import RQ4_DATASETS, RQ4_DEFAULT_DATASET
from .scenario_registry import ScenarioRegistry


SCHEMA_VERSION = "attackweaver.paper-suite-plan.v2"
MANUSCRIPT_SHA256 = (
    "4f987d3dd01210bab9cfb1699be24c0bba3e5a6972b7e71a6fe57a08955f105e"
)
DEFAULT_SEEDS = (2026, 2027, 2028, 2029, 2030)
GRAPH_DATASETS = (
    "E3-Theia",
    "E3-Trace",
    "E3-Cadets",
    "E3-ClearScope",
    "E5-Theia",
    "E5-Cadets",
    "OpTC",
    "ATLAS",
)
DATASET_FAMILIES = ("E3", "E5", "OpTC", "ATLAS")
EVALUATION_DATASETS = ("DARPA-E3", "DARPA-E5", "OpTC", "ATLAS")
SENSITIVITY_DATASETS = RQ4_DATASETS
SCALABILITY_VOLUMES_GB = (10, 20, 30, 40, 50, 60)
RQ1_METHODS = (
    "Poirot",
    "DeepHunter",
    "ProvG-Searcher",
    "APT-CGLP",
    "IsoNet++",
    "AttackWeaver",
)
RQ2_METHODS = ("GNNExplainer", "PGExplainer", "CGIB", "AttackWeaver")
RQ5_METHODS = RQ1_METHODS
RQ6_METHODS = (
    "Poirot",
    "IsoNet++",
    "ProvG-Searcher",
    "AttackWeaver-GPT-4o-2024-11-20",
    "AttackWeaver-Qwen2.5-14B-LoRA",
)
RQ7_CONDITIONS = (
    "none",
    "provenance-graph-camouflage-30",
    "provenance-graph-camouflage-50",
    "query-semantic-dilution-30",
    "query-semantic-dilution-50",
)
PAPER_SUITE_COUNTS: Mapping[str, int] = MappingProxyType(
    {
        "RQ1": 240,
        "RQ2": 80,
        "RQ3": 75,
        "RQ4": 1000,
        "RQ5": 150,
        "RQ6": 650,
        "RQ7": 25,
    }
)
PAPER_SUITE_POINT_COUNT = sum(PAPER_SUITE_COUNTS.values())
SWEEP_PARAMETERS = ("gamma", "lambda", "threshold", "max_depth", "top_k")
PAPER_SWEEP_VALUES: Mapping[str, Tuple[float, ...]] = MappingProxyType(
    {
        "gamma": (0.5, 0.75, 1.0, 1.5, 2.0),
        "lambda": (0.1, 0.2, 0.3, 0.4, 0.5),
        "threshold": (0.1, 0.2, 0.4, 0.6, 0.8),
        "max_depth": (2, 4, 6, 8, 12),
        "top_k": (3, 5, 7, 9, 12),
    }
)

_BASELINE_CONFIGS = MappingProxyType(
    {
        "APT-CGLP": "configs/baselines/apt_cglp.json",
        "DeepHunter": "configs/baselines/deephunter.json",
        "IsoNet++": "configs/baselines/isonet_plus_plus.json",
        "Poirot": "configs/baselines/poirot.json",
        "ProvG-Searcher": "configs/baselines/provg_searcher.json",
    }
)
_EXPLAINER_CONFIGS = MappingProxyType(
    {
        "cgib": "configs/explainers/cgib.json",
        "gnnexplainer": "configs/explainers/gnnexplainer.json",
        "pgexplainer": "configs/explainers/pgexplainer.json",
    }
)
INPUT_FILES = (
    "configs/ablations.json",
    "configs/baselines/apt_cglp.json",
    "configs/baselines/deephunter.json",
    "configs/baselines/isonet_plus_plus.json",
    "configs/baselines/poirot.json",
    "configs/baselines/provg_searcher.json",
    "configs/baselines/training.json",
    "configs/evaluation.json",
    "configs/explainers/cgib.json",
    "configs/explainers/gnnexplainer.json",
    "configs/explainers/pgexplainer.json",
    "configs/gpt4o_2024-11-20.json",
    "configs/lora_qwen2.5-14b.json",
    "configs/paper.json",
    "configs/paper_scenarios.json",
    "configs/public_datasets.json",
    "results/reported/manifest.json",
)

_GRAPH_METRICS = (
    "graph.accuracy",
    "graph.f1",
    "graph.precision",
    "graph.recall",
    "graph.false_positive_rate",
)
_NODE_METRICS = (
    "node.coverage",
    "node.precision",
    "node.false_positive_rate",
    "node.workload_reduction",
)
_RQ4_MATCHING_METRICS = (
    "graph.accuracy",
    "graph.precision",
    "graph.recall",
    "node.coverage",
    "node.workload_reduction",
    "stage_seconds.search",
)
_RQ4_REASONING_METRICS = (
    "node.coverage",
    "node.workload_reduction",
    "stage_seconds.reconstruction",
)
_RQ6_BACKEND_METRICS = (
    "total_tokens",
    "stage_seconds.reconstruction",
    "llm_calls",
    "estimated_cost_usd",
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _load_json(path: Path) -> Mapping[str, object]:
    def reject_duplicates(pairs: Sequence[Tuple[str, object]]) -> Dict[str, object]:
        result: Dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON value in {path}: {value}")

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except FileNotFoundError as error:
        raise ValueError(f"required paper-suite input is absent: {path}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _sha256_file(path: Path) -> str:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except FileNotFoundError as error:
        raise ValueError(f"required paper-suite input is absent: {path}") from error


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _require_sequence(name: str, value: object) -> Sequence[object]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array")
    return value


def _exact_keys(payload: Mapping[str, Any], expected: Sequence[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


@dataclass(frozen=True)
class PaperRunPoint:
    """One independently executable and resumable paper measurement."""

    rq: str
    table: str
    unit_id: str
    method: str
    condition: str
    seed: int
    metrics: Tuple[str, ...]
    entrypoint: str
    scenario_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.rq not in {f"RQ{index}" for index in range(1, 8)}:
            raise ValueError("rq must be RQ1 through RQ7")
        for name in ("table", "unit_id", "method", "condition", "entrypoint"):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        if self.scenario_id is not None:
            object.__setattr__(
                self,
                "scenario_id",
                _require_text("scenario_id", self.scenario_id),
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        metrics = tuple(_require_text("metric", value) for value in self.metrics)
        if not metrics or len(set(metrics)) != len(metrics):
            raise ValueError("metrics must be a non-empty unique sequence")
        object.__setattr__(self, "metrics", metrics)

    @cached_property
    def run_id(self) -> str:
        descriptor = {
            "condition": self.condition,
            "entrypoint": self.entrypoint,
            "method": self.method,
            "metrics": list(self.metrics),
            "rq": self.rq,
            "scenario_id": self.scenario_id,
            "schema_version": SCHEMA_VERSION,
            "seed": self.seed,
            "table": self.table,
            "unit_id": self.unit_id,
        }
        return f"{self.rq.lower()}-{_sha256_json(descriptor)[:20]}"

    def to_dict(self) -> Dict[str, object]:
        return {
            "condition": self.condition,
            "entrypoint": self.entrypoint,
            "method": self.method,
            "metrics": list(self.metrics),
            "rq": self.rq,
            "run_id": self.run_id,
            "scenario_id": self.scenario_id,
            "seed": self.seed,
            "table": self.table,
            "unit_id": self.unit_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperRunPoint":
        _exact_keys(
            payload,
            (
                "condition",
                "entrypoint",
                "method",
                "metrics",
                "rq",
                "run_id",
                "scenario_id",
                "seed",
                "table",
                "unit_id",
            ),
            "paper run point",
        )
        metrics = _require_sequence("paper run point metrics", payload["metrics"])
        point = cls(
            rq=payload["rq"],
            table=payload["table"],
            unit_id=payload["unit_id"],
            method=payload["method"],
            condition=payload["condition"],
            seed=payload["seed"],
            metrics=tuple(metrics),
            entrypoint=payload["entrypoint"],
            scenario_id=payload["scenario_id"],
        )
        if payload["run_id"] != point.run_id:
            raise ValueError("paper run point run_id mismatch")
        return point


@dataclass(frozen=True)
class PaperSuitePlan:
    """Complete paper matrix plus byte hashes of every planning input."""

    points: Tuple[PaperRunPoint, ...]
    input_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        points = tuple(self.points)
        if not points:
            raise ValueError("paper suite must contain at least one run point")
        if any(not isinstance(point, PaperRunPoint) for point in points):
            raise TypeError("paper suite points must be PaperRunPoint instances")
        run_ids = tuple(point.run_id for point in points)
        if len(set(run_ids)) != len(run_ids):
            raise ValueError("paper suite run IDs must be unique")
        object.__setattr__(self, "points", points)
        actual_counts = {f"RQ{index}": 0 for index in range(1, 8)}
        for point in points:
            actual_counts[point.rq] += 1
        if actual_counts != dict(PAPER_SUITE_COUNTS):
            raise ValueError(
                "paper suite must contain the fixed RQ1-RQ7 matrix; "
                f"expected={dict(PAPER_SUITE_COUNTS)}, actual={actual_counts}"
            )
        if not isinstance(self.input_sha256, Mapping) or not self.input_sha256:
            raise ValueError("input_sha256 must be a non-empty mapping")
        hashes: Dict[str, str] = {}
        for raw_name, raw_digest in self.input_sha256.items():
            name = _require_text("input hash name", raw_name)
            digest = _require_text("input SHA-256", raw_digest)
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("input hashes must be lowercase SHA-256 digests")
            hashes[name] = digest
        object.__setattr__(
            self, "input_sha256", MappingProxyType(dict(sorted(hashes.items())))
        )

    @property
    def counts_by_rq(self) -> Mapping[str, int]:
        counts = {f"RQ{index}": 0 for index in range(1, 8)}
        for point in self.points:
            counts[point.rq] += 1
        return MappingProxyType(counts)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "counts_by_rq": dict(self.counts_by_rq),
            "input_sha256": dict(self.input_sha256),
            "points": [point.to_dict() for point in self.points],
            "schema_version": SCHEMA_VERSION,
            "total_points": len(self.points),
        }

    @cached_property
    def plan_sha256(self) -> str:
        return _sha256_json(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["plan_sha256"] = self.plan_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperSuitePlan":
        _exact_keys(
            payload,
            (
                "counts_by_rq",
                "input_sha256",
                "plan_sha256",
                "points",
                "schema_version",
                "total_points",
            ),
            "paper suite plan",
        )
        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError("unsupported paper-suite schema_version")
        point_rows = _require_sequence("paper suite points", payload["points"])
        if not all(isinstance(row, Mapping) for row in point_rows):
            raise TypeError("paper suite points must be JSON objects")
        if not isinstance(payload["input_sha256"], Mapping):
            raise TypeError("paper suite input_sha256 must be a JSON object")
        plan = cls(
            points=tuple(PaperRunPoint.from_dict(row) for row in point_rows),
            input_sha256=payload["input_sha256"],
        )
        if payload["counts_by_rq"] != dict(plan.counts_by_rq):
            raise ValueError("paper suite counts_by_rq mismatch")
        if payload["total_points"] != len(plan.points):
            raise ValueError("paper suite total_points mismatch")
        if payload["plan_sha256"] != plan.plan_sha256:
            raise ValueError("paper suite plan SHA-256 mismatch")
        return plan


def _points(
    *,
    rq: str,
    table: str,
    units: Iterable[Tuple[str, Optional[str]]],
    methods: Sequence[str],
    conditions: Sequence[str],
    seeds: Sequence[int],
    metrics: Sequence[str],
    entrypoint: str,
) -> Tuple[PaperRunPoint, ...]:
    result = []
    for unit_id, scenario_id in units:
        for method in methods:
            for condition in conditions:
                for seed in seeds:
                    result.append(
                        PaperRunPoint(
                            rq=rq,
                            table=table,
                            unit_id=unit_id,
                            method=method,
                            condition=condition,
                            seed=seed,
                            metrics=tuple(metrics),
                            entrypoint=entrypoint,
                            scenario_id=scenario_id,
                        )
                    )
    return tuple(result)


def _validate_fixed_inputs(
    root: Path,
    paper: Mapping[str, object],
    evaluation: Mapping[str, object],
    seeds: Tuple[int, ...],
) -> Tuple[Mapping[str, object], Mapping[str, object]]:
    paper_eval = paper.get("evaluation")
    if not isinstance(paper_eval, Mapping):
        raise ValueError("configs/paper.json evaluation must be an object")
    paper_seeds = _require_sequence("paper evaluation seeds", paper_eval.get("seeds"))
    evaluation_seeds = _require_sequence("evaluation seeds", evaluation.get("seeds"))
    if tuple(paper_seeds) != seeds or tuple(evaluation_seeds) != seeds:
        raise ValueError("paper and evaluation configs must use fixed seeds 2026-2030")

    paper_sweeps = paper_eval.get("sweeps")
    evaluation_sweeps = evaluation.get("sweeps")
    if not isinstance(paper_sweeps, Mapping) or not isinstance(evaluation_sweeps, Mapping):
        raise ValueError("paper and evaluation sweep registries must be objects")
    if set(paper_sweeps) != set(SWEEP_PARAMETERS) or set(evaluation_sweeps) != set(
        SWEEP_PARAMETERS
    ):
        raise ValueError("RQ4 sweep registries must contain the five paper parameters")
    for parameter in SWEEP_PARAMETERS:
        expected = PAPER_SWEEP_VALUES[parameter]
        paper_values = tuple(
            _require_sequence(f"paper RQ4 {parameter}", paper_sweeps[parameter])
        )
        evaluation_values = tuple(
            _require_sequence(f"evaluation RQ4 {parameter}", evaluation_sweeps[parameter])
        )
        if paper_values != expected or evaluation_values != expected:
            raise ValueError(f"RQ4 {parameter} values disagree with the paper grid")

    sensitivity_datasets = tuple(
        _require_text("paper sensitivity dataset", value)
        for value in _require_sequence(
            "paper sensitivity datasets", paper_eval.get("sensitivity_datasets")
        )
    )
    if sensitivity_datasets != SENSITIVITY_DATASETS:
        raise ValueError(
            "paper sensitivity datasets must be the eight ordered release views"
        )
    if paper_eval.get("sensitivity_dataset") != RQ4_DEFAULT_DATASET:
        raise ValueError("paper sensitivity dataset must be E3-Trace")
    datasets = tuple(
        _require_text("evaluation dataset", value)
        for value in _require_sequence(
            "evaluation datasets", paper_eval.get("datasets")
        )
    )
    if len(datasets) != len(EVALUATION_DATASETS) or set(datasets) != set(
        EVALUATION_DATASETS
    ):
        raise ValueError("paper evaluation datasets disagree with the paper")

    paper_percentages = tuple(
        _require_sequence(
            "paper adversarial percentages",
            paper_eval.get("adversarial_percentages"),
        )
    )
    rq7 = evaluation.get("rq7")
    if not isinstance(rq7, Mapping):
        raise ValueError("configs/evaluation.json rq7 must be an object")
    if (
        paper_percentages != (30, 50)
        or tuple(_require_sequence("RQ7 benign camouflage", rq7.get("benign_camouflage")))
        != (30, 50)
        or tuple(_require_sequence("RQ7 IOC dilution", rq7.get("ioc_dilution")))
        != (30, 50)
    ):
        raise ValueError("RQ7 perturbation levels must be exactly 30 and 50 percent")

    rq1 = paper.get("rq1_baselines")
    if not isinstance(rq1, Mapping) or tuple(
        _require_sequence("RQ1 baseline methods", rq1.get("methods"))
    ) != RQ1_METHODS[:-1]:
        raise ValueError("paper RQ1 baseline registry disagrees with the compared methods")
    for method, relative_path in _BASELINE_CONFIGS.items():
        config = _load_json(root / relative_path)
        if config.get("method") != method:
            raise ValueError(f"baseline config {relative_path} has the wrong method")

    rq2 = paper.get("rq2_explainers")
    if not isinstance(rq2, Mapping) or rq2.get("runs") != len(seeds):
        raise ValueError("paper RQ2 explainer registry must specify five runs")
    for method, relative_path in _EXPLAINER_CONFIGS.items():
        config = _load_json(root / relative_path)
        if config.get("method") != method:
            raise ValueError(f"explainer config {relative_path} has the wrong method")

    lora = _load_json(root / "configs/lora_qwen2.5-14b.json")
    if (
        lora.get("base_model_id") != "Qwen/Qwen2.5-14B"
        or lora.get("rank") != 8
        or lora.get("epochs") != 5
    ):
        raise ValueError("Qwen2.5-14B LoRA config disagrees with the paper")
    gpt = _load_json(root / "configs/gpt4o_2024-11-20.json")
    if gpt.get("model") != "gpt-4o-2024-11-20":
        raise ValueError("GPT-4o backend config disagrees with the paper release")

    reported = _load_json(root / "results/reported/manifest.json")
    if reported.get("source_manuscript_sha256") != MANUSCRIPT_SHA256:
        raise ValueError("reported-result manifest is not bound to the fixed manuscript")
    return paper_eval, evaluation_sweeps


def _rq5_metrics(method: str) -> Tuple[str, ...]:
    partition = (
        "stage_seconds.partition",
        "stage_resources.partition.host_peak_rss_bytes",
    )
    search = (
        "stage_seconds.search",
        "stage_resources.search.host_peak_rss_bytes",
        "stage_resources.search.gpu_peak_nvidia_smi_bytes",
    )
    reconstruction = (
        "stage_seconds.reconstruction",
        "stage_resources.reconstruction.host_peak_rss_bytes",
        "stage_resources.reconstruction.gpu_peak_nvidia_smi_bytes",
    )
    if method == "Poirot":
        return search[:2]
    if method in {"DeepHunter", "IsoNet++", "APT-CGLP"}:
        return search
    if method == "ProvG-Searcher":
        return partition + search + reconstruction[:2]
    if method == "AttackWeaver":
        return partition + search + reconstruction
    raise ValueError(f"unsupported RQ5 method: {method}")


def build_paper_suite_plan(
    repository_root: Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> PaperSuitePlan:
    """Build all paper RQ matrices from versioned, hash-bound inputs."""

    root = Path(repository_root)
    fixed_seeds = tuple(seeds)
    if fixed_seeds != DEFAULT_SEEDS:
        raise ValueError("paper suite requires the five fixed seeds 2026-2030")
    paper_path = root / "configs" / "paper.json"
    evaluation_path = root / "configs" / "evaluation.json"
    ablation_path = root / "configs" / "ablations.json"
    scenario_path = root / "configs" / "paper_scenarios.json"
    paper = _load_json(paper_path)
    evaluation = _load_json(evaluation_path)
    ablations = _load_json(ablation_path)
    scenarios = _load_json(scenario_path)
    _, sweeps = _validate_fixed_inputs(root, paper, evaluation, fixed_seeds)

    registry = ScenarioRegistry.from_dict(scenarios)
    scenario_units = tuple(
        (row.scenario_id, row.scenario_id) for row in registry.scenarios
    )

    variant_rows = ablations.get("variants")
    if not isinstance(variant_rows, list) or len(variant_rows) != 10:
        raise ValueError("RQ3 requires ten single-factor variants")
    rq3_methods = ["full"]
    rq3_partition_methods = ["full"]
    rq3_axis_counts: Dict[str, int] = {}
    for row in variant_rows:
        if not isinstance(row, Mapping):
            raise ValueError("RQ3 variants must be JSON objects")
        experiment_id = _require_text("experiment_id", row.get("experiment_id"))
        rq3_methods.append(experiment_id)
        changed_axis = _require_text("changed_axis", row.get("changed_axis"))
        rq3_axis_counts[changed_axis] = rq3_axis_counts.get(changed_axis, 0) + 1
        if changed_axis == "partition":
            rq3_partition_methods.append(experiment_id)
    if len(set(rq3_methods)) != 11:
        raise ValueError("RQ3 variant identifiers must be unique")
    if len(rq3_partition_methods) != 4:
        raise ValueError("RQ3 partition-quality figure requires three partition variants")
    if rq3_axis_counts != {
        "embedding": 1,
        "partition": 3,
        "evidence_compression": 2,
        "reasoning": 4,
    }:
        raise ValueError("RQ3 variants disagree with the four paper component groups")

    rq4_conditions = []
    for parameter in SWEEP_PARAMETERS:
        values = tuple(sweeps[parameter])
        rq4_conditions.extend((parameter, value) for value in values)

    points = []
    points.extend(
        _points(
            rq="RQ1",
            table="tab:accrute",
            units=((value, None) for value in GRAPH_DATASETS),
            methods=RQ1_METHODS,
            conditions=("graph-pair-effectiveness",),
            seeds=fixed_seeds,
            metrics=_GRAPH_METRICS,
            entrypoint="attackweaver execute-paper-point",
        )
    )
    points.extend(
        _points(
            rq="RQ2",
            table="tab:interpretation_auc",
            units=((value, None) for value in DATASET_FAMILIES),
            methods=RQ2_METHODS,
            conditions=("edge-evidence-interpretation",),
            seeds=fixed_seeds,
            metrics=("edge.roc_auc",),
            entrypoint="attackweaver execute-paper-point",
        )
    )
    points.extend(
        _points(
            rq="RQ3",
            table="tab:abluty",
            units=(("E3-Theia", None),),
            methods=tuple(rq3_methods),
            conditions=("component-ablation",),
            seeds=fixed_seeds,
            metrics=(
                "graph.precision",
                "graph.recall",
                "node.coverage",
                "node.workload_reduction",
            ),
            entrypoint="attackweaver execute-paper-point",
        )
    )
    points.extend(
        _points(
            rq="RQ3",
            table="fig:partition_quality",
            units=(("all-26-paper-scenarios", None),),
            methods=tuple(rq3_partition_methods),
            conditions=("partition-quality",),
            seeds=fixed_seeds,
            metrics=("community_f1",),
            entrypoint="attackweaver execute-paper-point",
        )
    )
    for dataset in SENSITIVITY_DATASETS:
        table = (
            "fig:param_analysis"
            if dataset == RQ4_DEFAULT_DATASET
            else "website:hyperparameter-sensitivity"
        )
        for parameter, value in rq4_conditions:
            metrics = (
                _RQ4_REASONING_METRICS
                if parameter in {"max_depth", "top_k"}
                else _RQ4_MATCHING_METRICS
            )
            points.extend(
                _points(
                    rq="RQ4",
                    table=table,
                    units=((dataset, None),),
                    methods=("AttackWeaver",),
                    conditions=(f"{parameter}={value}",),
                    seeds=fixed_seeds,
                    metrics=metrics,
                    entrypoint="attackweaver execute-paper-point",
                )
            )
    for dataset in EVALUATION_DATASETS:
        for method in RQ5_METHODS:
            points.extend(
                _points(
                    rq="RQ5",
                    table="tab:perform",
                    units=((dataset, None),),
                    methods=(method,),
                    conditions=("stage-wise-overhead",),
                    seeds=fixed_seeds,
                    metrics=_rq5_metrics(method),
                    entrypoint="attackweaver execute-paper-point",
                )
            )
    for volume_gb in SCALABILITY_VOLUMES_GB:
        points.extend(
            _points(
                rq="RQ5",
                table="fig:scalability",
                units=(("OpTC-fixed-attack-scenario", None),),
                methods=("AttackWeaver",),
                conditions=(f"audit-log-volume-gb={volume_gb}",),
                seeds=fixed_seeds,
                metrics=(
                    "stage_seconds.partition",
                    "stage_seconds.search",
                    "stage_seconds.reconstruction",
                    "stage_resources.partition.host_peak_rss_bytes",
                    "stage_resources.search.gpu_peak_nvidia_smi_bytes",
                    "stage_resources.reconstruction.gpu_peak_nvidia_smi_bytes",
                ),
                entrypoint="attackweaver execute-paper-point",
            )
        )
    for method in RQ6_METHODS:
        metrics = _NODE_METRICS
        if method.startswith("AttackWeaver-"):
            metrics = metrics + _RQ6_BACKEND_METRICS
        points.extend(
            _points(
                rq="RQ6",
                table="tab:method_comparison / tab:llm_backend_cost",
                units=scenario_units,
                methods=(method,),
                conditions=("attack-chain-reconstruction",),
                seeds=fixed_seeds,
                metrics=metrics,
                entrypoint="attackweaver execute-paper-point",
            )
        )
    points.extend(
        _points(
            rq="RQ7",
            table="tab:adversarial_attack",
            units=(("E3-Trace", None),),
            methods=("AttackWeaver-Qwen2.5-14B-LoRA",),
            conditions=RQ7_CONDITIONS,
            seeds=fixed_seeds,
            metrics=(
                "graph.f1",
                "node.coverage",
                "node.workload_reduction",
            ),
            entrypoint="attackweaver execute-paper-point",
        )
    )

    return PaperSuitePlan(
        points=tuple(points),
        input_sha256={
            relative_path: _sha256_file(root / relative_path)
            for relative_path in INPUT_FILES
        },
    )


__all__ = [
    "DATASET_FAMILIES",
    "DEFAULT_SEEDS",
    "EVALUATION_DATASETS",
    "GRAPH_DATASETS",
    "INPUT_FILES",
    "MANUSCRIPT_SHA256",
    "PAPER_SUITE_COUNTS",
    "PAPER_SUITE_POINT_COUNT",
    "PAPER_SWEEP_VALUES",
    "PaperRunPoint",
    "PaperSuitePlan",
    "RQ1_METHODS",
    "RQ2_METHODS",
    "RQ5_METHODS",
    "RQ6_METHODS",
    "RQ7_CONDITIONS",
    "SCALABILITY_VOLUMES_GB",
    "SCHEMA_VERSION",
    "SENSITIVITY_DATASETS",
    "SWEEP_PARAMETERS",
    "build_paper_suite_plan",
]
