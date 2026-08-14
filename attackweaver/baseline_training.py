"""Deterministic, resumable training for the executable compared baselines.

The training boundary reuses the repository's hash-bound graph-pair dataset,
temporal split validation, and fitted TransE coordinate space.  Learning
baselines use paper-release batches of 20 and Adam at 1e-4.  Poirot is an
explicit non-learning baseline and emits a complete checkpoint without an
optimizer or fabricated optimization steps.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from .baselines import (
    APTCGLPBaseline,
    BaselineConfig,
    BaselineOutput,
    build_baseline,
)
from .embedding import TransEEmbedder
from .pair_training import (
    GraphPairDataset,
    PairSplitManifest,
    PairTrainingError,
    TensorizedGraphPair,
    collate_graph_pairs,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    tensorize_graph_pair,
    validate_pair_split,
)
from .query import canonical_json_sha256, require_sha256


PathLike = Union[str, Path]
PAPER_BASELINE_BATCH_SIZE = 20
PAPER_BASELINE_LEARNING_RATE = 1e-4
PAPER_BASELINE_TRAINING_STEPS = 500_000
_TRAINING_CONFIG_VERSION = "attackweaver.baseline-training-config.v1"
_REPORT_EMBEDDING_VERSION = "attackweaver.report-embeddings.v1"
_CHECKPOINT_VERSION = 1
_CHECKPOINT_MANIFEST_VERSION = "attackweaver.baseline-checkpoint-manifest.v1"


class BaselineTrainingError(PairTrainingError):
    """Base class for fail-closed baseline training errors."""


class ReportEmbeddingError(BaselineTrainingError):
    """Raised when graph-language supervision is missing or not hash-bound."""


class BaselineCheckpointError(BaselineTrainingError):
    """Raised when a checkpoint or its canonical manifest does not verify."""


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _strict_json(text: str, artifact_name: str) -> Mapping[str, Any]:
    def reject_duplicates(items: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        payload = json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON number {value}")
            ),
        )
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid {artifact_name}: {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{artifact_name} must contain one JSON object")
    return payload


def _canonical_json_text(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _file_sha256(path: PathLike) -> str:
    source = Path(path)
    try:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError as error:
        raise BaselineCheckpointError(
            f"cannot hash artifact {source}: {error}"
        ) from error


def _tensor_payload(tensor: Tensor) -> Mapping[str, object]:
    if not isinstance(tensor, Tensor):
        raise TypeError("checkpoint state values must be tensors")
    if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
        raise BaselineCheckpointError("checkpoint tensors must be finite")
    return {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
        "values": tensor.detach().cpu().tolist(),
    }


def _model_state_sha256(state: Mapping[str, Tensor]) -> str:
    if not isinstance(state, Mapping) or not all(
        isinstance(name, str) and isinstance(value, Tensor)
        for name, value in state.items()
    ):
        raise BaselineCheckpointError("model_state must map names to tensors")
    return canonical_json_sha256(
        {name: _tensor_payload(value) for name, value in sorted(state.items())}
    )


def _dtype_from_name(name: str) -> torch.dtype:
    choices = {
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if name not in choices:
        raise ValueError("dtype must be float32 or float64")
    return choices[name]


@dataclass(frozen=True)
class BaselineTrainingConfig:
    """Paper optimizer/batch choices with configurable bounded total steps."""

    seed: int
    total_steps: int = PAPER_BASELINE_TRAINING_STEPS
    optimizer: str = "Adam"
    learning_rate: float = PAPER_BASELINE_LEARNING_RATE
    batch_size: int = PAPER_BASELINE_BATCH_SIZE
    sampling: str = "without_replacement"
    device: str = "cpu"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= 2**63 - 1
        ):
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(self.total_steps, bool)
            or not isinstance(self.total_steps, int)
            or self.total_steps <= 0
        ):
            raise ValueError("total_steps must be a positive integer")
        if self.optimizer != "Adam":
            raise ValueError("baseline learning models use Adam")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or float(self.learning_rate) != PAPER_BASELINE_LEARNING_RATE
        ):
            raise ValueError("baseline learning rate is fixed to 1e-4")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size != PAPER_BASELINE_BATCH_SIZE
        ):
            raise ValueError("baseline batch size is fixed to 20")
        if not isinstance(self.sampling, str) or self.sampling not in {
            "without_replacement",
            "with_replacement",
        }:
            raise ValueError("sampling must be without_replacement or with_replacement")
        if not isinstance(self.device, str) or not self.device.strip():
            raise ValueError("baseline training device must be non-empty text")
        target = torch.device(self.device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("baseline training device must be cpu or cuda")
        _dtype_from_name(self.dtype)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "schema_version": _TRAINING_CONFIG_VERSION,
            "seed": self.seed,
            "total_steps": self.total_steps,
            "optimizer": self.optimizer,
            "learning_rate": float(self.learning_rate),
            "batch_size": self.batch_size,
            "sampling": self.sampling,
            "device": self.device,
            "dtype": self.dtype,
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["config_sha256"] = self.config_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselineTrainingConfig":
        expected = {
            "schema_version",
            "seed",
            "total_steps",
            "optimizer",
            "learning_rate",
            "batch_size",
            "sampling",
            "device",
            "dtype",
        }
        if not isinstance(payload, Mapping):
            raise TypeError("baseline training config must be an object")
        extra = set(payload) - expected - {"config_sha256"}
        missing = expected - set(payload)
        if extra or missing:
            raise ValueError(
                f"invalid baseline training config keys; missing={sorted(missing)}, "
                f"extra={sorted(extra)}"
            )
        if payload["schema_version"] != _TRAINING_CONFIG_VERSION:
            raise ValueError("unsupported baseline training config schema_version")
        config = cls(
            seed=payload["seed"],
            total_steps=payload["total_steps"],
            optimizer=payload["optimizer"],
            learning_rate=payload["learning_rate"],
            batch_size=payload["batch_size"],
            sampling=payload["sampling"],
            device=payload["device"],
            dtype=payload["dtype"],
        )
        supplied = payload.get("config_sha256")
        if supplied is not None and supplied != config.config_sha256:
            raise ValueError("baseline training config_sha256 mismatch")
        return config

    @classmethod
    def from_json(cls, text: str) -> "BaselineTrainingConfig":
        return cls.from_dict(_strict_json(text, "baseline training config JSON"))


def load_baseline_training_config(path: PathLike) -> BaselineTrainingConfig:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise BaselineTrainingError(
            f"cannot read baseline training config: {error}"
        ) from error
    return BaselineTrainingConfig.from_json(text)


@dataclass(frozen=True)
class ReportEmbeddingArtifact:
    """Strict pair-ID to report-vector mapping for APT-CGLP supervision."""

    embedding_dim: int
    embeddings: Mapping[str, Tuple[float, ...]]

    def __post_init__(self) -> None:
        if (
            isinstance(self.embedding_dim, bool)
            or not isinstance(self.embedding_dim, int)
            or self.embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer")
        if not isinstance(self.embeddings, Mapping) or not self.embeddings:
            raise ValueError("report embeddings must be a non-empty object")
        normalized: Dict[str, Tuple[float, ...]] = {}
        for pair_id, vector in self.embeddings.items():
            if not isinstance(pair_id, str) or not pair_id.strip():
                raise ValueError("report embedding pair IDs must be non-empty text")
            if (
                not isinstance(vector, (tuple, list))
                or len(vector) != self.embedding_dim
            ):
                raise ValueError(
                    f"report embedding for {pair_id!r} must have dimension "
                    f"{self.embedding_dim}"
                )
            values = []
            for value in vector:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError("report embedding values must be finite numbers")
                values.append(float(value))
            normalized[pair_id.strip()] = tuple(values)
        if len(normalized) != len(self.embeddings):
            raise ValueError("normalized report embedding pair IDs must be unique")
        object.__setattr__(self, "embeddings", dict(sorted(normalized.items())))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "schema_version": _REPORT_EMBEDDING_VERSION,
            "embedding_dim": self.embedding_dim,
            "embeddings": {
                pair_id: list(vector) for pair_id, vector in self.embeddings.items()
            },
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReportEmbeddingArtifact":
        _exact_keys(
            payload,
            (
                "schema_version",
                "embedding_dim",
                "embeddings",
                "artifact_sha256",
            ),
            "report embedding artifact",
        )
        if payload["schema_version"] != _REPORT_EMBEDDING_VERSION:
            raise ValueError("unsupported report embedding schema_version")
        artifact = cls(
            embedding_dim=payload["embedding_dim"], embeddings=payload["embeddings"]
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("report embedding artifact_sha256 mismatch")
        if artifact.to_dict() != dict(payload):
            raise ValueError("report embedding artifact is not canonical")
        return artifact

    @classmethod
    def from_json(cls, text: str) -> "ReportEmbeddingArtifact":
        try:
            return cls.from_dict(_strict_json(text, "report embedding JSON"))
        except (TypeError, ValueError) as error:
            if isinstance(error, ReportEmbeddingError):
                raise
            raise ReportEmbeddingError(str(error)) from error


def load_report_embeddings(path: PathLike) -> ReportEmbeddingArtifact:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ReportEmbeddingError(f"cannot read report embeddings: {error}") from error
    return ReportEmbeddingArtifact.from_json(text)


def _step_seed(seed: int, absolute_step: int, epoch: int) -> int:
    payload = {
        "schema_version": "attackweaver.baseline-batch.v1",
        "seed": seed,
        "absolute_step": absolute_step,
        "epoch": epoch,
    }
    return int(canonical_json_sha256(payload)[:16], 16)


@dataclass(frozen=True)
class BaselineTrainingBatch:
    query: Any
    provenance: Any
    labels: Tensor
    pair_ids: Tuple[str, ...]
    report_embeddings: Optional[Tensor] = None

    def __post_init__(self) -> None:
        self.query.validate()
        self.provenance.validate()
        if self.query.num_graphs != PAPER_BASELINE_BATCH_SIZE:
            raise ValueError("baseline query batch must contain exactly 20 graphs")
        if self.provenance.num_graphs != PAPER_BASELINE_BATCH_SIZE:
            raise ValueError("baseline provenance batch must contain exactly 20 graphs")
        if self.labels.shape != (PAPER_BASELINE_BATCH_SIZE,):
            raise ValueError("baseline labels must have shape [20]")
        if len(self.pair_ids) != PAPER_BASELINE_BATCH_SIZE:
            raise ValueError("baseline pair_ids must contain exactly 20 values")
        if any(
            not isinstance(pair_id, str) or not pair_id for pair_id in self.pair_ids
        ):
            raise ValueError("baseline pair IDs must be non-empty text")
        if self.report_embeddings is not None:
            if (
                self.report_embeddings.ndim != 2
                or self.report_embeddings.shape[0] != 20
            ):
                raise ValueError("report embedding batch must have shape [20, D]")
            if not torch.isfinite(self.report_embeddings).all().item():
                raise ValueError("report embedding batch must be finite")


class BaselineBatchFactory:
    """Absolute-step deterministic batch-20 factory over validated train members."""

    STATE_VERSION = 1

    def __init__(
        self,
        dataset: GraphPairDataset,
        split: PairSplitManifest,
        embedder: TransEEmbedder,
        baseline_config: BaselineConfig,
        training_config: BaselineTrainingConfig,
        *,
        transe_checkpoint_sha256: str,
        report_artifact: Optional[ReportEmbeddingArtifact] = None,
        report_file_sha256: Optional[str] = None,
    ) -> None:
        if not isinstance(dataset, GraphPairDataset):
            raise TypeError("dataset must be a GraphPairDataset")
        if not isinstance(split, PairSplitManifest):
            raise TypeError("split must be a PairSplitManifest")
        if not isinstance(embedder, TransEEmbedder) or not embedder.is_fitted:
            raise ValueError("a fitted TransEEmbedder is required")
        if baseline_config.node_feature_dim != embedder.config.embedding_dim:
            raise ValueError(
                "baseline node_feature_dim must match TransE embedding_dim"
            )
        if baseline_config.edge_feature_dim != embedder.config.embedding_dim:
            raise ValueError(
                "baseline edge_feature_dim must match TransE embedding_dim"
            )
        require_sha256(transe_checkpoint_sha256, "transe_checkpoint_sha256")
        training_pairs = validate_pair_split(dataset, split)
        if (
            baseline_config.method != "Poirot"
            and training_config.sampling == "without_replacement"
            and len(training_pairs) < PAPER_BASELINE_BATCH_SIZE
        ):
            raise ValueError(
                "without-replacement baseline training requires at least 20 train pairs"
            )

        train_pair_ids = {pair.manifest.pair_id for pair in training_pairs}
        if baseline_config.method == "APT-CGLP":
            if report_artifact is None or report_file_sha256 is None:
                raise ReportEmbeddingError(
                    "APT-CGLP training requires a hash-bound report embedding artifact"
                )
            expected_dim = int(baseline_config.hyperparameters["report_embedding_dim"])
            if report_artifact.embedding_dim != expected_dim:
                raise ReportEmbeddingError(
                    "report embedding dimension does not match APT-CGLP config"
                )
            supplied_ids = set(report_artifact.embeddings)
            missing = sorted(train_pair_ids - supplied_ids)
            oov = sorted(supplied_ids - train_pair_ids)
            if missing or oov:
                raise ReportEmbeddingError(
                    "report embedding membership must exactly match train pair IDs; "
                    f"missing={missing}, OOV={oov}"
                )
            require_sha256(report_file_sha256, "report_file_sha256")
        elif report_artifact is not None or report_file_sha256 is not None:
            raise ReportEmbeddingError(
                "report embeddings are accepted only for APT-CGLP"
            )

        self.dataset_manifest = dataset.manifest
        self.split = split
        self.baseline_config = baseline_config
        self.training_config = training_config
        self.transe_checkpoint_sha256 = transe_checkpoint_sha256
        self.report_artifact = report_artifact
        self.report_file_sha256 = report_file_sha256
        self._pairs = tuple(training_pairs)
        dtype = _dtype_from_name(training_config.dtype)
        self._tensorized = tuple(
            tensorize_graph_pair(
                pair,
                embedder,
                device=training_config.device,
                dtype=dtype,
            )
            for pair in self._pairs
        )
        self.next_step = 0

    @property
    def batches_per_epoch(self) -> int:
        if self.training_config.sampling == "with_replacement":
            return 1
        return len(self._tensorized) // PAPER_BASELINE_BATCH_SIZE

    def indices_for_step(self, absolute_step: int) -> Tuple[int, ...]:
        if (
            isinstance(absolute_step, bool)
            or not isinstance(absolute_step, int)
            or absolute_step < 0
        ):
            raise ValueError("absolute_step must be a non-negative integer")
        if self.baseline_config.method == "Poirot":
            raise BaselineTrainingError("Poirot has no optimization batches")
        if self.training_config.sampling == "with_replacement":
            generator = random.Random(
                _step_seed(self.training_config.seed, absolute_step, absolute_step)
            )
            return tuple(
                generator.randrange(len(self._tensorized))
                for _ in range(PAPER_BASELINE_BATCH_SIZE)
            )
        per_epoch = self.batches_per_epoch
        epoch = absolute_step // per_epoch
        within_epoch = absolute_step % per_epoch
        order = list(range(len(self._tensorized)))
        random.Random(_step_seed(self.training_config.seed, 0, epoch)).shuffle(order)
        start = within_epoch * PAPER_BASELINE_BATCH_SIZE
        selected = tuple(order[start : start + PAPER_BASELINE_BATCH_SIZE])
        if len(selected) != PAPER_BASELINE_BATCH_SIZE or len(set(selected)) != 20:
            raise RuntimeError("baseline sampler violated batch-20 cardinality")
        return selected

    def batch_for_step(self, absolute_step: int) -> BaselineTrainingBatch:
        indices = self.indices_for_step(absolute_step)
        selected: Sequence[TensorizedGraphPair] = [
            self._tensorized[index] for index in indices
        ]
        matching_batch = collate_graph_pairs(
            selected, expected_pairs=PAPER_BASELINE_BATCH_SIZE
        )
        pair_ids = tuple(pair.pair_id for pair in selected)
        report_batch = None
        if self.report_artifact is not None:
            report_batch = torch.tensor(
                [self.report_artifact.embeddings[pair_id] for pair_id in pair_ids],
                dtype=matching_batch.provenance.node_features.dtype,
                device=matching_batch.provenance.node_features.device,
            )
        return BaselineTrainingBatch(
            query=matching_batch.query,
            provenance=matching_batch.provenance,
            labels=matching_batch.labels,
            pair_ids=pair_ids,
            report_embeddings=report_batch,
        )

    def __call__(self, absolute_step: int) -> BaselineTrainingBatch:
        if absolute_step != self.next_step:
            raise BaselineTrainingError(
                f"baseline factory expected step {self.next_step}, got {absolute_step}"
            )
        batch = self.batch_for_step(absolute_step)
        self.next_step += 1
        return batch

    def contract(self) -> Dict[str, object]:
        return {
            "baseline_config_sha256": self.baseline_config.config_sha256,
            "training_config_sha256": self.training_config.config_sha256,
            "pair_dataset_manifest_sha256": self.dataset_manifest.manifest_sha256,
            "pair_dataset_file_sha256": self.dataset_manifest.file_sha256,
            "pair_split_manifest_sha256": self.split.manifest_sha256,
            "transe_checkpoint_sha256": self.transe_checkpoint_sha256,
            "report_embedding_artifact_sha256": (
                self.report_artifact.artifact_sha256
                if self.report_artifact is not None
                else None
            ),
            "report_embedding_file_sha256": self.report_file_sha256,
            "training_pair_sha256": tuple(pair.pair_sha256 for pair in self._pairs),
            "training_pair_ids": tuple(pair.manifest.pair_id for pair in self._pairs),
        }

    def state_dict(self) -> Dict[str, object]:
        return {
            "version": self.STATE_VERSION,
            "contract": self.contract(),
            "next_step": self.next_step,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if not isinstance(state, Mapping) or set(state) != {
            "version",
            "contract",
            "next_step",
        }:
            raise BaselineCheckpointError("sampler state has an invalid schema")
        if state["version"] != self.STATE_VERSION:
            raise BaselineCheckpointError("unsupported sampler state version")
        if state["contract"] != self.contract():
            raise BaselineCheckpointError("checkpoint sampler contract does not match")
        step = state["next_step"]
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or not 0 <= step <= self.training_config.total_steps
        ):
            raise BaselineCheckpointError("checkpoint sampler next_step is invalid")
        self.next_step = step


@dataclass(frozen=True)
class BaselineStepResult:
    step: int
    loss: float


@dataclass(frozen=True)
class BaselineTrainingSummary:
    start_step: int
    final_step: int
    last_result: Optional[BaselineStepResult]


class BaselineTrainer:
    """Adam trainer with complete model/optimizer/RNG state restoration."""

    STATE_VERSION = 1

    def __init__(
        self,
        model: nn.Module,
        baseline_config: BaselineConfig,
        training_config: BaselineTrainingConfig,
    ) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch module")
        if getattr(model, "config", None) != baseline_config:
            raise ValueError("model does not match baseline_config")
        self.model = model
        self.baseline_config = baseline_config
        self.training_config = training_config
        parameters = tuple(model.parameters())
        if baseline_config.method == "Poirot":
            if parameters:
                raise ValueError("Poirot must remain a parameter-free heuristic")
            self.optimizer: Optional[torch.optim.Optimizer] = None
        else:
            if not parameters:
                raise ValueError("learning baseline has no trainable parameters")
            devices = {parameter.device for parameter in parameters}
            dtypes = {parameter.dtype for parameter in parameters}
            if len(devices) != 1 or len(dtypes) != 1:
                raise ValueError("model parameters must share one device and dtype")
            self.optimizer = torch.optim.Adam(
                model.parameters(), lr=PAPER_BASELINE_LEARNING_RATE
            )
        self.current_step = 0
        self._seed_rngs()

    @property
    def is_learning(self) -> bool:
        return self.optimizer is not None

    @property
    def model_device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        return (
            parameter.device
            if parameter is not None
            else torch.device(self.training_config.device)
        )

    def _seed_rngs(self) -> None:
        random.seed(self.training_config.seed)
        torch.manual_seed(self.training_config.seed)
        if self.model_device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA baseline training requested but unavailable")
            torch.cuda.manual_seed_all(self.training_config.seed)

    def _rng_state(self) -> Dict[str, object]:
        cuda_states: Tuple[Tensor, ...] = tuple()
        if self.model_device.type == "cuda":
            cuda_states = tuple(
                value.clone() for value in torch.cuda.get_rng_state_all()
            )
        return {
            "python": copy.deepcopy(random.getstate()),
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": cuda_states,
        }

    def _restore_rng_state(self, state: object) -> None:
        if not isinstance(state, Mapping) or set(state) != {
            "python",
            "torch_cpu",
            "torch_cuda",
        }:
            raise BaselineCheckpointError("checkpoint RNG state has invalid schema")
        cpu = state["torch_cpu"]
        cuda = state["torch_cuda"]
        if not isinstance(cpu, Tensor) or cpu.dtype != torch.uint8:
            raise BaselineCheckpointError("checkpoint CPU RNG state is invalid")
        if not isinstance(cuda, (tuple, list)) or not all(
            isinstance(value, Tensor) and value.dtype == torch.uint8 for value in cuda
        ):
            raise BaselineCheckpointError("checkpoint CUDA RNG state is invalid")
        if self.model_device.type == "cpu" and cuda:
            raise BaselineCheckpointError("CUDA RNG state cannot restore into CPU run")
        try:
            random.setstate(state["python"])  # type: ignore[arg-type]
            torch.set_rng_state(cpu.cpu())
            if cuda:
                torch.cuda.set_rng_state_all([value.cpu() for value in cuda])
        except (TypeError, ValueError, RuntimeError) as error:
            raise BaselineCheckpointError(
                f"checkpoint RNG state cannot be restored: {error}"
            ) from error

    def train_one_step(self, batch: BaselineTrainingBatch) -> BaselineStepResult:
        if not self.is_learning or self.optimizer is None:
            raise BaselineTrainingError("Poirot has no optimization step")
        if self.current_step >= self.training_config.total_steps:
            raise BaselineTrainingError("configured baseline training is complete")
        if not isinstance(batch, BaselineTrainingBatch):
            raise TypeError("batch must be a BaselineTrainingBatch")
        expects_report = self.baseline_config.method == "APT-CGLP"
        if expects_report != (batch.report_embeddings is not None):
            raise ReportEmbeddingError(
                "APT-CGLP report embedding batch is inconsistent"
            )
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if expects_report:
            if not isinstance(self.model, APTCGLPBaseline):
                raise BaselineTrainingError("APT-CGLP model contract is inconsistent")
            output = self.model(batch.provenance, batch.report_embeddings)
        else:
            output = self.model(batch.query, batch.provenance)
        if not isinstance(output, BaselineOutput):
            raise BaselineTrainingError(
                "baseline forward did not return BaselineOutput"
            )
        loss = self.model.compute_loss(output, batch.labels)
        if not torch.isfinite(loss).item():
            raise BaselineTrainingError("baseline training loss is non-finite")
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not gradients:
            raise BaselineTrainingError("baseline loss produced no gradients")
        if any(not torch.isfinite(value).all().item() for value in gradients):
            raise BaselineTrainingError("baseline gradients are non-finite")
        self.optimizer.step()
        self.current_step += 1
        return BaselineStepResult(self.current_step, float(loss.detach().cpu()))

    def state_dict(self) -> Dict[str, object]:
        return {
            "version": self.STATE_VERSION,
            "baseline_config": self.baseline_config.to_dict(),
            "training_config": self.training_config.to_dict(),
            "current_step": self.current_step,
            "model_state": {
                name: value.detach().cpu().clone()
                for name, value in self.model.state_dict().items()
            },
            "optimizer_state": (
                copy.deepcopy(self.optimizer.state_dict())
                if self.optimizer is not None
                else None
            ),
            "rng_state": copy.deepcopy(self._rng_state()),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        required = {
            "version",
            "baseline_config",
            "training_config",
            "current_step",
            "model_state",
            "optimizer_state",
            "rng_state",
        }
        if not isinstance(state, Mapping) or set(state) != required:
            raise BaselineCheckpointError("trainer state has an invalid schema")
        if state["version"] != self.STATE_VERSION:
            raise BaselineCheckpointError("unsupported trainer state version")
        if state["baseline_config"] != self.baseline_config.to_dict():
            raise BaselineCheckpointError("checkpoint baseline config does not match")
        if state["training_config"] != self.training_config.to_dict():
            raise BaselineCheckpointError("checkpoint training config does not match")
        step = state["current_step"]
        if (
            isinstance(step, bool)
            or not isinstance(step, int)
            or not 0 <= step <= self.training_config.total_steps
        ):
            raise BaselineCheckpointError("checkpoint current_step is invalid")
        model_state = state["model_state"]
        if not isinstance(model_state, Mapping):
            raise BaselineCheckpointError("checkpoint model_state must be a mapping")
        current = self.model.state_dict()
        if set(model_state) != set(current):
            raise BaselineCheckpointError("checkpoint model parameter names differ")
        for name, current_value in current.items():
            saved = model_state[name]
            if (
                not isinstance(saved, Tensor)
                or saved.shape != current_value.shape
                or saved.dtype != current_value.dtype
            ):
                raise BaselineCheckpointError(
                    f"checkpoint model tensor {name!r} is incompatible"
                )
        if self.is_learning != (state["optimizer_state"] is not None):
            raise BaselineCheckpointError(
                "checkpoint optimizer presence is inconsistent"
            )

        previous = self.state_dict()
        try:
            self.model.load_state_dict(model_state, strict=True)  # type: ignore[arg-type]
            if self.optimizer is not None:
                optimizer_state = state["optimizer_state"]
                if not isinstance(optimizer_state, Mapping):
                    raise BaselineCheckpointError("optimizer state must be a mapping")
                self.optimizer.load_state_dict(optimizer_state)  # type: ignore[arg-type]
                for optimizer_values in self.optimizer.state.values():
                    for key, value in tuple(optimizer_values.items()):
                        if isinstance(value, Tensor):
                            optimizer_values[key] = value.to(self.model_device)
            self.current_step = step
            self._restore_rng_state(state["rng_state"])
        except Exception as error:
            self.model.load_state_dict(previous["model_state"], strict=True)  # type: ignore[arg-type]
            if self.optimizer is not None:
                self.optimizer.load_state_dict(previous["optimizer_state"])  # type: ignore[arg-type]
            self.current_step = int(previous["current_step"])
            self._restore_rng_state(previous["rng_state"])
            if isinstance(error, BaselineCheckpointError):
                raise
            raise BaselineCheckpointError(
                f"checkpoint trainer state cannot be restored: {error}"
            ) from error


@dataclass(frozen=True)
class BaselineCheckpointManifest:
    """Canonical sidecar binding every upstream and checkpoint artifact."""

    method: str
    baseline_config: Mapping[str, Any]
    training_config: Mapping[str, Any]
    pair_dataset_manifest_sha256: str
    pair_dataset_file_sha256: str
    pair_split_manifest_sha256: str
    transe_checkpoint_sha256: str
    report_embedding_artifact_sha256: Optional[str]
    report_embedding_file_sha256: Optional[str]
    current_step: int
    sampler_next_step: int
    completion_status: str
    checkpoint_artifact_sha256: str
    model_state_sha256: str

    def __post_init__(self) -> None:
        baseline = BaselineConfig.from_dict(self.baseline_config)
        training = BaselineTrainingConfig.from_dict(self.training_config)
        if baseline.method != self.method:
            raise ValueError("checkpoint method does not match baseline config")
        object.__setattr__(self, "baseline_config", baseline.to_dict())
        object.__setattr__(self, "training_config", training.to_dict())
        for name in (
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
            "transe_checkpoint_sha256",
            "checkpoint_artifact_sha256",
            "model_state_sha256",
        ):
            require_sha256(getattr(self, name), name)
        for name in (
            "report_embedding_artifact_sha256",
            "report_embedding_file_sha256",
        ):
            value = getattr(self, name)
            if value is not None:
                require_sha256(value, name)
        if baseline.method == "APT-CGLP":
            if (
                self.report_embedding_artifact_sha256 is None
                or self.report_embedding_file_sha256 is None
            ):
                raise ValueError("APT-CGLP checkpoint must bind report embeddings")
        elif (
            self.report_embedding_artifact_sha256 is not None
            or self.report_embedding_file_sha256 is not None
        ):
            raise ValueError("non-APT checkpoint cannot bind report embeddings")
        for name in ("current_step", "sampler_next_step"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if baseline.method == "Poirot":
            if (
                self.current_step != 0
                or self.sampler_next_step != 0
                or self.completion_status != "not_applicable_complete"
            ):
                raise ValueError(
                    "Poirot checkpoint must be complete without optimization"
                )
        else:
            if self.current_step != self.sampler_next_step:
                raise ValueError("trainer and sampler steps must match")
            if self.current_step > training.total_steps:
                raise ValueError("checkpoint step exceeds configured total_steps")
            expected_status = (
                "paper_release_complete"
                if self.current_step == PAPER_BASELINE_TRAINING_STEPS
                and training.total_steps == PAPER_BASELINE_TRAINING_STEPS
                else (
                    "configured_complete"
                    if self.current_step == training.total_steps
                    else "partial"
                )
            )
            if self.completion_status != expected_status:
                raise ValueError("checkpoint completion_status is inconsistent")

    @property
    def is_paper_complete(self) -> bool:
        return self.completion_status in {
            "not_applicable_complete",
            "paper_release_complete",
        }

    def _content_dict(self) -> Dict[str, object]:
        return {
            "schema_version": _CHECKPOINT_MANIFEST_VERSION,
            "method": self.method,
            "baseline_config": dict(self.baseline_config),
            "baseline_config_sha256": self.baseline_config["config_sha256"],
            "training_config": dict(self.training_config),
            "training_config_sha256": self.training_config["config_sha256"],
            "pair_dataset_manifest_sha256": self.pair_dataset_manifest_sha256,
            "pair_dataset_file_sha256": self.pair_dataset_file_sha256,
            "pair_split_manifest_sha256": self.pair_split_manifest_sha256,
            "transe_checkpoint_sha256": self.transe_checkpoint_sha256,
            "report_embedding_artifact_sha256": self.report_embedding_artifact_sha256,
            "report_embedding_file_sha256": self.report_embedding_file_sha256,
            "current_step": self.current_step,
            "sampler_next_step": self.sampler_next_step,
            "configured_total_steps": self.training_config["total_steps"],
            "paper_release_total_steps": PAPER_BASELINE_TRAINING_STEPS,
            "completion_status": self.completion_status,
            "checkpoint_artifact_sha256": self.checkpoint_artifact_sha256,
            "model_state_sha256": self.model_state_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselineCheckpointManifest":
        expected = {
            "schema_version",
            "method",
            "baseline_config",
            "baseline_config_sha256",
            "training_config",
            "training_config_sha256",
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
            "transe_checkpoint_sha256",
            "report_embedding_artifact_sha256",
            "report_embedding_file_sha256",
            "current_step",
            "sampler_next_step",
            "configured_total_steps",
            "paper_release_total_steps",
            "completion_status",
            "checkpoint_artifact_sha256",
            "model_state_sha256",
            "manifest_sha256",
        }
        _exact_keys(payload, expected, "baseline checkpoint manifest")
        if payload["schema_version"] != _CHECKPOINT_MANIFEST_VERSION:
            raise ValueError("unsupported baseline checkpoint manifest version")
        require_sha256(payload["manifest_sha256"], "manifest_sha256")
        signed_content = dict(payload)
        del signed_content["manifest_sha256"]
        if payload["manifest_sha256"] != canonical_json_sha256(signed_content):
            raise ValueError("baseline checkpoint manifest_sha256 mismatch")
        baseline = BaselineConfig.from_dict(payload["baseline_config"])
        training = BaselineTrainingConfig.from_dict(payload["training_config"])
        if payload["baseline_config_sha256"] != baseline.config_sha256:
            raise ValueError("checkpoint baseline_config_sha256 mismatch")
        if payload["training_config_sha256"] != training.config_sha256:
            raise ValueError("checkpoint training_config_sha256 mismatch")
        if payload["configured_total_steps"] != training.total_steps:
            raise ValueError("configured_total_steps mismatch")
        if payload["paper_release_total_steps"] != PAPER_BASELINE_TRAINING_STEPS:
            raise ValueError("paper_release_total_steps mismatch")
        manifest = cls(
            method=payload["method"],
            baseline_config=payload["baseline_config"],
            training_config=payload["training_config"],
            pair_dataset_manifest_sha256=payload["pair_dataset_manifest_sha256"],
            pair_dataset_file_sha256=payload["pair_dataset_file_sha256"],
            pair_split_manifest_sha256=payload["pair_split_manifest_sha256"],
            transe_checkpoint_sha256=payload["transe_checkpoint_sha256"],
            report_embedding_artifact_sha256=payload[
                "report_embedding_artifact_sha256"
            ],
            report_embedding_file_sha256=payload["report_embedding_file_sha256"],
            current_step=payload["current_step"],
            sampler_next_step=payload["sampler_next_step"],
            completion_status=payload["completion_status"],
            checkpoint_artifact_sha256=payload["checkpoint_artifact_sha256"],
            model_state_sha256=payload["model_state_sha256"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("baseline checkpoint manifest_sha256 mismatch")
        if manifest.to_dict() != dict(payload):
            raise ValueError("baseline checkpoint manifest is not canonical")
        return manifest


def load_baseline_checkpoint_manifest(path: PathLike) -> BaselineCheckpointManifest:
    try:
        payload = _strict_json(
            Path(path).read_text(encoding="utf-8"),
            "baseline checkpoint manifest JSON",
        )
        return BaselineCheckpointManifest.from_dict(payload)
    except (OSError, UnicodeError, TypeError, ValueError) as error:
        if isinstance(error, BaselineCheckpointError):
            raise
        raise BaselineCheckpointError(
            f"invalid checkpoint manifest: {error}"
        ) from error


def _safe_load_checkpoint(path: PathLike) -> Mapping[str, object]:
    try:
        try:
            state = torch.load(Path(path), map_location="cpu", weights_only=True)
        except TypeError:  # PyTorch 2.1 compatibility.
            state = torch.load(Path(path), map_location="cpu")
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        raise BaselineCheckpointError(
            f"checkpoint cannot be loaded safely: {error}"
        ) from error
    expected = {
        "version",
        "method",
        "contract",
        "trainer_state",
        "sampler_state",
    }
    if not isinstance(state, Mapping) or set(state) != expected:
        raise BaselineCheckpointError("baseline checkpoint has an invalid schema")
    if state["version"] != _CHECKPOINT_VERSION:
        raise BaselineCheckpointError("unsupported baseline checkpoint version")
    return state


def _manifest_path(
    checkpoint_path: PathLike, manifest_path: Optional[PathLike]
) -> Path:
    return (
        Path(manifest_path)
        if manifest_path is not None
        else Path(str(Path(checkpoint_path)) + ".manifest.json")
    )


def _completion_status(method: str, current_step: int, total_steps: int) -> str:
    if method == "Poirot":
        return "not_applicable_complete"
    if current_step == PAPER_BASELINE_TRAINING_STEPS and total_steps == current_step:
        return "paper_release_complete"
    if current_step == total_steps:
        return "configured_complete"
    return "partial"


def save_baseline_checkpoint(
    checkpoint_path: PathLike,
    trainer: BaselineTrainer,
    factory: BaselineBatchFactory,
    *,
    manifest_path: Optional[PathLike] = None,
) -> BaselineCheckpointManifest:
    if not isinstance(trainer, BaselineTrainer) or not isinstance(
        factory, BaselineBatchFactory
    ):
        raise TypeError("trainer and factory use invalid types")
    if trainer.baseline_config != factory.baseline_config:
        raise BaselineCheckpointError("trainer and factory baseline configs differ")
    if trainer.training_config != factory.training_config:
        raise BaselineCheckpointError("trainer and factory training configs differ")
    if trainer.baseline_config.method != "Poirot" and (
        trainer.current_step != factory.next_step
    ):
        raise BaselineCheckpointError("trainer and sampler steps differ")
    if trainer.baseline_config.method == "Poirot" and (
        trainer.current_step != 0 or factory.next_step != 0
    ):
        raise BaselineCheckpointError("Poirot checkpoint cannot contain training steps")

    trainer_state = trainer.state_dict()
    checkpoint = {
        "version": _CHECKPOINT_VERSION,
        "method": trainer.baseline_config.method,
        "contract": factory.contract(),
        "trainer_state": trainer_state,
        "sampler_state": factory.state_dict(),
    }
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    checkpoint_sha256 = _file_sha256(destination)
    model_state = trainer_state["model_state"]
    if not isinstance(model_state, Mapping):
        raise BaselineCheckpointError("trainer emitted invalid model_state")
    manifest = BaselineCheckpointManifest(
        method=trainer.baseline_config.method,
        baseline_config=trainer.baseline_config.to_dict(),
        training_config=trainer.training_config.to_dict(),
        pair_dataset_manifest_sha256=factory.dataset_manifest.manifest_sha256,
        pair_dataset_file_sha256=factory.dataset_manifest.file_sha256,
        pair_split_manifest_sha256=factory.split.manifest_sha256,
        transe_checkpoint_sha256=factory.transe_checkpoint_sha256,
        report_embedding_artifact_sha256=(
            factory.report_artifact.artifact_sha256
            if factory.report_artifact is not None
            else None
        ),
        report_embedding_file_sha256=factory.report_file_sha256,
        current_step=trainer.current_step,
        sampler_next_step=factory.next_step,
        completion_status=_completion_status(
            trainer.baseline_config.method,
            trainer.current_step,
            trainer.training_config.total_steps,
        ),
        checkpoint_artifact_sha256=checkpoint_sha256,
        model_state_sha256=_model_state_sha256(model_state),  # type: ignore[arg-type]
    )
    sidecar = _manifest_path(destination, manifest_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(
        _canonical_json_text(manifest.to_dict()) + "\n", encoding="utf-8"
    )
    return manifest


def _verify_checkpoint_and_manifest(
    checkpoint_path: PathLike,
    manifest_path: Optional[PathLike],
    *,
    require_complete: bool,
) -> Tuple[Mapping[str, object], BaselineCheckpointManifest]:
    manifest = load_baseline_checkpoint_manifest(
        _manifest_path(checkpoint_path, manifest_path)
    )
    if _file_sha256(checkpoint_path) != manifest.checkpoint_artifact_sha256:
        raise BaselineCheckpointError("checkpoint artifact SHA-256 mismatch")
    if require_complete and not manifest.is_paper_complete:
        raise BaselineCheckpointError(
            "checkpoint is not a complete 500,000-step paper release"
        )
    state = _safe_load_checkpoint(checkpoint_path)
    if state["method"] != manifest.method:
        raise BaselineCheckpointError("checkpoint method differs from manifest")
    trainer_state = state["trainer_state"]
    sampler_state = state["sampler_state"]
    if not isinstance(trainer_state, Mapping) or not isinstance(sampler_state, Mapping):
        raise BaselineCheckpointError("checkpoint trainer/sampler state is invalid")
    if trainer_state.get("baseline_config") != manifest.baseline_config:
        raise BaselineCheckpointError(
            "checkpoint baseline config differs from manifest"
        )
    if trainer_state.get("training_config") != manifest.training_config:
        raise BaselineCheckpointError(
            "checkpoint training config differs from manifest"
        )
    if trainer_state.get("current_step") != manifest.current_step:
        raise BaselineCheckpointError("checkpoint step differs from manifest")
    if sampler_state.get("next_step") != manifest.sampler_next_step:
        raise BaselineCheckpointError("checkpoint sampler step differs from manifest")
    model_state = trainer_state.get("model_state")
    if not isinstance(model_state, Mapping):
        raise BaselineCheckpointError("checkpoint model_state is invalid")
    if _model_state_sha256(model_state) != manifest.model_state_sha256:  # type: ignore[arg-type]
        raise BaselineCheckpointError("checkpoint model_state SHA-256 mismatch")
    contract = state["contract"]
    if not isinstance(contract, Mapping):
        raise BaselineCheckpointError("checkpoint artifact contract is invalid")
    checks = {
        "baseline_config_sha256": manifest.baseline_config["config_sha256"],
        "training_config_sha256": manifest.training_config["config_sha256"],
        "pair_dataset_manifest_sha256": manifest.pair_dataset_manifest_sha256,
        "pair_dataset_file_sha256": manifest.pair_dataset_file_sha256,
        "pair_split_manifest_sha256": manifest.pair_split_manifest_sha256,
        "transe_checkpoint_sha256": manifest.transe_checkpoint_sha256,
        "report_embedding_artifact_sha256": manifest.report_embedding_artifact_sha256,
        "report_embedding_file_sha256": manifest.report_embedding_file_sha256,
    }
    if any(contract.get(key) != value for key, value in checks.items()):
        raise BaselineCheckpointError("checkpoint upstream artifact contract differs")
    return state, manifest


def load_baseline_checkpoint(
    checkpoint_path: PathLike,
    *,
    manifest_path: Optional[PathLike] = None,
    device: str = "cpu",
    require_complete: bool = True,
) -> nn.Module:
    """Load a verified model; defaults to complete 500,000-step releases only."""

    state, manifest = _verify_checkpoint_and_manifest(
        checkpoint_path, manifest_path, require_complete=require_complete
    )
    config = BaselineConfig.from_dict(manifest.baseline_config)
    model = build_baseline(config).to(
        device=torch.device(device),
        dtype=_dtype_from_name(manifest.training_config["dtype"]),
    )
    trainer_state = state["trainer_state"]
    if not isinstance(trainer_state, Mapping):
        raise BaselineCheckpointError("checkpoint trainer_state is invalid")
    model_state = trainer_state["model_state"]
    try:
        model.load_state_dict(model_state, strict=True)  # type: ignore[arg-type]
    except (RuntimeError, TypeError, ValueError) as error:
        raise BaselineCheckpointError(
            f"checkpoint model cannot be restored: {error}"
        ) from error
    return model


@dataclass(frozen=True)
class BaselineTrainingRun:
    trainer: BaselineTrainer
    batch_factory: BaselineBatchFactory
    summary: BaselineTrainingSummary
    checkpoint_manifest: Optional[BaselineCheckpointManifest]


def _load_resume(
    checkpoint_path: PathLike,
    manifest_path: Optional[PathLike],
    trainer: BaselineTrainer,
    factory: BaselineBatchFactory,
) -> None:
    state, manifest = _verify_checkpoint_and_manifest(
        checkpoint_path, manifest_path, require_complete=False
    )
    expected = factory.contract()
    contract = state["contract"]
    if contract != expected:
        raise BaselineCheckpointError(
            "resume checkpoint does not match current dataset/split/TransE/report artifacts"
        )
    if manifest.baseline_config != trainer.baseline_config.to_dict():
        raise BaselineCheckpointError("resume baseline config differs")
    if manifest.training_config != trainer.training_config.to_dict():
        raise BaselineCheckpointError("resume training config differs")
    trainer.load_state_dict(state["trainer_state"])  # type: ignore[arg-type]
    factory.load_state_dict(state["sampler_state"])  # type: ignore[arg-type]
    if trainer.current_step != factory.next_step:
        raise BaselineCheckpointError("restored trainer and sampler steps differ")


def train_baseline_from_pairs(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    baseline_config: BaselineConfig,
    training_config: BaselineTrainingConfig,
    report_embeddings_path: Optional[PathLike] = None,
    resume_from: Optional[PathLike] = None,
    resume_manifest_path: Optional[PathLike] = None,
    checkpoint_path: Optional[PathLike] = None,
    checkpoint_manifest_path: Optional[PathLike] = None,
    max_steps: Optional[int] = None,
) -> BaselineTrainingRun:
    """Train from validated train membership or checkpoint parameter-free Poirot."""

    if not isinstance(baseline_config, BaselineConfig):
        raise TypeError("baseline_config must be a BaselineConfig")
    if not isinstance(training_config, BaselineTrainingConfig):
        raise TypeError("training_config must be a BaselineTrainingConfig")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer when supplied")
    dataset = load_graph_pair_jsonl(pair_jsonl_path)
    split = load_pair_split_manifest(split_manifest_path)
    transe_sha256 = _file_sha256(transe_checkpoint_path)
    embedder = TransEEmbedder.load(
        transe_checkpoint_path, device=training_config.device
    )
    report_artifact = None
    report_file_sha256 = None
    if report_embeddings_path is not None:
        report_artifact = load_report_embeddings(report_embeddings_path)
        report_file_sha256 = _file_sha256(report_embeddings_path)
    factory = BaselineBatchFactory(
        dataset,
        split,
        embedder,
        baseline_config,
        training_config,
        transe_checkpoint_sha256=transe_sha256,
        report_artifact=report_artifact,
        report_file_sha256=report_file_sha256,
    )
    dtype = _dtype_from_name(training_config.dtype)
    model = build_baseline(baseline_config).to(
        device=torch.device(training_config.device), dtype=dtype
    )
    trainer = BaselineTrainer(model, baseline_config, training_config)
    if resume_from is not None:
        _load_resume(
            resume_from,
            resume_manifest_path,
            trainer,
            factory,
        )
    elif resume_manifest_path is not None:
        raise ValueError("resume_manifest_path requires resume_from")

    start_step = trainer.current_step
    last_result = None
    if baseline_config.method != "Poirot":
        target = training_config.total_steps
        if max_steps is not None:
            target = min(target, trainer.current_step + max_steps)
        try:
            while trainer.current_step < target:
                batch = factory(trainer.current_step)
                last_result = trainer.train_one_step(batch)
        except Exception:
            factory.next_step = trainer.current_step
            raise
    summary = BaselineTrainingSummary(
        start_step=start_step,
        final_step=trainer.current_step,
        last_result=last_result,
    )
    manifest = None
    if checkpoint_path is not None:
        manifest = save_baseline_checkpoint(
            checkpoint_path,
            trainer,
            factory,
            manifest_path=checkpoint_manifest_path,
        )
    elif checkpoint_manifest_path is not None:
        raise ValueError("checkpoint_manifest_path requires checkpoint_path")
    return BaselineTrainingRun(trainer, factory, summary, manifest)


__all__ = [
    "BaselineBatchFactory",
    "BaselineCheckpointError",
    "BaselineCheckpointManifest",
    "BaselineStepResult",
    "BaselineTrainer",
    "BaselineTrainingBatch",
    "BaselineTrainingConfig",
    "BaselineTrainingError",
    "BaselineTrainingRun",
    "BaselineTrainingSummary",
    "PAPER_BASELINE_BATCH_SIZE",
    "PAPER_BASELINE_LEARNING_RATE",
    "PAPER_BASELINE_TRAINING_STEPS",
    "ReportEmbeddingArtifact",
    "ReportEmbeddingError",
    "load_baseline_checkpoint",
    "load_baseline_checkpoint_manifest",
    "load_baseline_training_config",
    "load_report_embeddings",
    "save_baseline_checkpoint",
    "train_baseline_from_pairs",
]
