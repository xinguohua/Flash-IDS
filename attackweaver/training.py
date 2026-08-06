"""Paper-fixed training loop for the AttackWeaver graph matcher.

The active manuscript fixes the optimizer, learning rate, graph-pair batch
size, and number of optimization steps.  It does not fix how graph pairs are
sampled or how BFS candidate subgraphs are constructed.  This module therefore
owns only optimization: callers supply a batch factory keyed by the absolute
training step, while the trainer validates every batch and runs exactly the
paper-stated optimization contract.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Callable, Mapping, Optional, Tuple, Union

import torch
from torch import Tensor

from .config import MatchingConfig
from .matching import AttackWeaverMatcher, GraphTensor, MatchingLoss


PAPER_GNN_OPTIMIZER = "Adam"
PAPER_GNN_LEARNING_RATE = 1e-4
PAPER_GNN_BATCH_SIZE = 20
PAPER_GNN_TRAINING_STEPS = 500_000


class MatchingTrainingError(RuntimeError):
    """Base class for fail-closed matching-training errors."""


class MatchingBatchError(MatchingTrainingError):
    """Raised when a caller-provided graph-pair batch violates the contract."""


class BatchFactoryExhaustedError(MatchingTrainingError):
    """Raised when a batch factory cannot supply every configured step."""


class MatchingCheckpointError(MatchingTrainingError):
    """Raised when a checkpoint is malformed or incompatible with a trainer."""


@dataclass(frozen=True)
class MatchingTrainingConfig:
    """Immutable paper-fixed optimizer settings plus an explicit RNG seed."""

    seed: int
    optimizer: str = PAPER_GNN_OPTIMIZER
    learning_rate: float = PAPER_GNN_LEARNING_RATE
    batch_size: int = PAPER_GNN_BATCH_SIZE
    total_steps: int = PAPER_GNN_TRAINING_STEPS

    def __post_init__(self) -> None:
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= 2**63 - 1
        ):
            raise ValueError("seed must be an explicit non-negative integer")
        if self.optimizer != PAPER_GNN_OPTIMIZER:
            raise ValueError("the manuscript fixes the GNN optimizer to Adam")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or self.learning_rate != PAPER_GNN_LEARNING_RATE
        ):
            raise ValueError("the manuscript fixes the GNN learning rate to 1e-4")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size != PAPER_GNN_BATCH_SIZE
        ):
            raise ValueError("the manuscript fixes the graph-pair batch size to 20")
        if (
            isinstance(self.total_steps, bool)
            or not isinstance(self.total_steps, int)
            or self.total_steps != PAPER_GNN_TRAINING_STEPS
        ):
            raise ValueError("the manuscript fixes GNN training to 500,000 steps")


@dataclass(frozen=True)
class MatchingBatch:
    """One caller-constructed batch of paired query/provenance graphs."""

    query: GraphTensor
    provenance: GraphTensor
    labels: Tensor

    def validate(self, expected_graph_pairs: int = PAPER_GNN_BATCH_SIZE) -> None:
        """Validate graph pairing, exact size, labels, devices, and edge support."""

        if (
            isinstance(expected_graph_pairs, bool)
            or not isinstance(expected_graph_pairs, int)
            or expected_graph_pairs <= 0
        ):
            raise ValueError("expected_graph_pairs must be a positive integer")
        if not isinstance(self.query, GraphTensor) or not isinstance(
            self.provenance, GraphTensor
        ):
            raise MatchingBatchError("query and provenance must be GraphTensor values")
        if not isinstance(self.labels, Tensor):
            raise MatchingBatchError("labels must be a torch.Tensor")

        try:
            # GraphTensor fields remain mutable, so validate at every step.
            self.query.validate()
            self.provenance.validate()
        except (TypeError, ValueError) as error:
            raise MatchingBatchError(f"invalid graph tensor: {error}") from error

        if self.query.num_graphs != self.provenance.num_graphs:
            raise MatchingBatchError(
                "query and provenance batches must contain equal graph counts"
            )
        if self.query.num_graphs != expected_graph_pairs:
            raise MatchingBatchError(
                f"each training batch must contain exactly {expected_graph_pairs} "
                "graph pairs"
            )
        if self.labels.ndim != 1 or tuple(self.labels.shape) != (
            expected_graph_pairs,
        ):
            raise MatchingBatchError(
                f"labels must have shape [{expected_graph_pairs}]"
            )
        if self.labels.dtype.is_complex:
            raise MatchingBatchError("labels cannot use a complex dtype")
        if self.labels.is_floating_point() and not torch.isfinite(self.labels).all().item():
            raise MatchingBatchError("labels must be finite")
        if not torch.all((self.labels == 0) | (self.labels == 1)).item():
            raise MatchingBatchError("labels must contain only binary values 0 and 1")

        query_device = self.query.node_features.device
        provenance_device = self.provenance.node_features.device
        if query_device != provenance_device or self.labels.device != query_device:
            raise MatchingBatchError(
                "query, provenance, and labels must be on the same device"
            )

        if self.provenance.num_edges == 0:
            raise MatchingBatchError("every provenance graph must contain an edge")
        edge_counts = torch.bincount(
            self.provenance.edge_batch, minlength=expected_graph_pairs
        )
        if edge_counts.shape[0] != expected_graph_pairs or torch.any(
            edge_counts == 0
        ).item():
            raise MatchingBatchError(
                "every provenance graph in the batch must contain at least one edge"
            )


@dataclass(frozen=True)
class MatchingStepResult:
    """Scalar diagnostics emitted after one successful optimization step."""

    step: int
    total_loss: float
    binary_cross_entropy: float
    selection_loss: float


@dataclass(frozen=True)
class MatchingTrainingSummary:
    """Summary returned after running all remaining configured steps."""

    start_step: int
    final_step: int
    last_result: Optional[MatchingStepResult]


BatchFactory = Callable[[int], MatchingBatch]


class MatchingTrainer:
    """Resumable optimizer for :class:`AttackWeaverMatcher`.

    The batch factory receives the absolute zero-based step number.  This makes
    data selection resumable without the trainer inventing a dataset, sampler,
    or BFS policy; a stateful factory remains responsible for checkpointing its
    own external state.
    """

    STATE_VERSION = 1

    def __init__(
        self,
        model: AttackWeaverMatcher,
        config: MatchingTrainingConfig,
    ) -> None:
        if not isinstance(model, AttackWeaverMatcher):
            raise TypeError("model must be an AttackWeaverMatcher")
        if not isinstance(config, MatchingTrainingConfig):
            raise TypeError("config must be a MatchingTrainingConfig")
        # Fail before constructing optimizer state when training cannot use the
        # manuscript's relaxed Bernoulli path.
        model.config.require_training_temperature()
        parameters = tuple(model.parameters())
        if not parameters:
            raise ValueError("matching model has no trainable parameters")
        devices = {parameter.device for parameter in parameters}
        dtypes = {parameter.dtype for parameter in parameters}
        if len(devices) != 1 or len(dtypes) != 1:
            raise ValueError("matching model parameters must share one device and dtype")
        if not next(iter(dtypes)).is_floating_point:
            raise ValueError("matching model parameters must use a floating dtype")

        self.model = model
        self.config = config
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.current_step = 0
        self._seed_rngs()

    @property
    def is_complete(self) -> bool:
        return self.current_step == self.config.total_steps

    @property
    def model_device(self) -> torch.device:
        return next(self.model.parameters()).device

    @property
    def model_dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def _seed_rngs(self) -> None:
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.model_device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("model is on CUDA but CUDA is unavailable")
            torch.cuda.manual_seed_all(self.config.seed)

    def _rng_state(self) -> Mapping[str, object]:
        cuda_states: Tuple[Tensor, ...] = tuple()
        if self.model_device.type == "cuda":
            cuda_states = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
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
            raise MatchingCheckpointError("checkpoint RNG state has an invalid schema")
        cpu_state = state["torch_cpu"]
        cuda_states = state["torch_cuda"]
        if not isinstance(cpu_state, Tensor) or cpu_state.dtype != torch.uint8:
            raise MatchingCheckpointError("checkpoint CPU RNG state is invalid")
        if not isinstance(cuda_states, (tuple, list)) or not all(
            isinstance(item, Tensor) and item.dtype == torch.uint8
            for item in cuda_states
        ):
            raise MatchingCheckpointError("checkpoint CUDA RNG state is invalid")
        if self.model_device.type == "cuda":
            if not torch.cuda.is_available():
                raise MatchingCheckpointError(
                    "cannot restore a CUDA training checkpoint without CUDA"
                )
            if len(cuda_states) != torch.cuda.device_count():
                raise MatchingCheckpointError(
                    "checkpoint CUDA RNG state does not match visible devices"
                )
        elif cuda_states:
            raise MatchingCheckpointError(
                "CUDA RNG state is incompatible with a CPU matching model"
            )

        try:
            random.setstate(state["python"])  # type: ignore[arg-type]
            torch.set_rng_state(cpu_state.cpu())
            if cuda_states:
                torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])
        except (TypeError, ValueError, RuntimeError) as error:
            raise MatchingCheckpointError(
                f"checkpoint RNG state cannot be restored: {error}"
            ) from error

    def _model_contract(self) -> Mapping[str, object]:
        return {
            "class": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
            "node_feature_dim": self.model.node_feature_dim,
            "edge_feature_dim": self.model.edge_feature_dim,
            "matching_config": asdict(self.model.config),
            "parameters": tuple(
                (name, tuple(parameter.shape), str(parameter.dtype))
                for name, parameter in self.model.named_parameters()
            ),
        }

    def _optimizer_contract(self) -> Mapping[str, object]:
        """Return every immutable Adam choice, excluding parameter identities."""

        return {
            "class": (
                f"{type(self.optimizer).__module__}."
                f"{type(self.optimizer).__qualname__}"
            ),
            "param_groups": tuple(
                {
                    key: copy.deepcopy(value)
                    for key, value in group.items()
                    if key != "params"
                }
                for group in self.optimizer.param_groups
            ),
        }

    def _validate_batch_for_model(self, batch: MatchingBatch) -> None:
        if not isinstance(batch, MatchingBatch):
            raise MatchingBatchError("batch factory must return a MatchingBatch")
        batch.validate(self.config.batch_size)
        if batch.query.node_feature_dim != self.model.node_feature_dim:
            raise MatchingBatchError(
                f"query node feature dimension must be {self.model.node_feature_dim}"
            )
        if batch.provenance.node_feature_dim != self.model.node_feature_dim:
            raise MatchingBatchError(
                "provenance node feature dimension does not match the model"
            )
        if batch.query.edge_feature_dim != self.model.edge_feature_dim:
            raise MatchingBatchError(
                f"query edge feature dimension must be {self.model.edge_feature_dim}"
            )
        if batch.provenance.edge_feature_dim != self.model.edge_feature_dim:
            raise MatchingBatchError(
                "provenance edge feature dimension does not match the model"
            )
        if batch.query.node_features.device != self.model_device:
            raise MatchingBatchError("training batch and model must share one device")
        if batch.query.node_features.dtype != self.model_dtype:
            raise MatchingBatchError("training features and model must share one dtype")

    @staticmethod
    def _loss_result(step: int, loss: MatchingLoss) -> MatchingStepResult:
        return MatchingStepResult(
            step=step,
            total_loss=float(loss.total.detach().cpu()),
            binary_cross_entropy=float(loss.binary_cross_entropy.detach().cpu()),
            selection_loss=float(loss.selection.detach().cpu()),
        )

    def _train_one_step(self, batch: MatchingBatch) -> MatchingStepResult:
        """Run one atomic paper-fixed optimization step.

        This helper exists so equation and resume tests do not execute the full
        500,000-step schedule.  Production callers should use :meth:`fit`.
        """

        if self.current_step >= self.config.total_steps:
            raise MatchingTrainingError("all 500,000 training steps are complete")
        self._validate_batch_for_model(batch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        output = self.model(batch.query, batch.provenance)
        loss = self.model.compute_loss(output, batch.labels, batch.provenance)
        if not torch.isfinite(loss.total).item():
            self.optimizer.zero_grad(set_to_none=True)
            raise MatchingTrainingError("matching loss is NaN or infinity")
        loss.total.backward()

        gradients = [
            parameter.grad
            for parameter in self.model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not gradients:
            self.optimizer.zero_grad(set_to_none=True)
            raise MatchingTrainingError("matching loss produced no gradients")
        if any(not torch.isfinite(gradient).all().item() for gradient in gradients):
            self.optimizer.zero_grad(set_to_none=True)
            raise MatchingTrainingError("matching gradients contain NaN or infinity")

        self.optimizer.step()
        self.current_step += 1
        return self._loss_result(self.current_step, loss)

    def fit(self, batch_factory: BatchFactory) -> MatchingTrainingSummary:
        """Train through exactly step 500,000 using caller-supplied batches."""

        if not callable(batch_factory):
            raise TypeError("batch_factory must be callable")
        start_step = self.current_step
        last_result: Optional[MatchingStepResult] = None
        while self.current_step < self.config.total_steps:
            requested_step = self.current_step
            try:
                batch = batch_factory(requested_step)
            except StopIteration as error:
                raise BatchFactoryExhaustedError(
                    f"batch factory exhausted before training step {requested_step}"
                ) from error
            if not isinstance(batch, MatchingBatch):
                raise MatchingBatchError(
                    f"batch factory returned an invalid value at step {requested_step}"
                )
            last_result = self._train_one_step(batch)
        return MatchingTrainingSummary(start_step, self.current_step, last_result)

    def state_dict(self) -> Mapping[str, object]:
        """Return a detached, resumable training checkpoint state."""

        return {
            "version": self.STATE_VERSION,
            "training_config": asdict(self.config),
            "model_contract": copy.deepcopy(self._model_contract()),
            "optimizer_contract": copy.deepcopy(self._optimizer_contract()),
            "current_step": self.current_step,
            "model_state": copy.deepcopy(self.model.state_dict()),
            "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
            "rng_state": copy.deepcopy(self._rng_state()),
        }

    def _validate_model_state(self, state: object) -> None:
        if not isinstance(state, Mapping):
            raise MatchingCheckpointError("checkpoint model state must be a mapping")
        current = self.model.state_dict()
        if set(state) != set(current):
            raise MatchingCheckpointError("checkpoint model parameter names do not match")
        for name, current_value in current.items():
            saved_value = state[name]
            if not isinstance(saved_value, Tensor):
                raise MatchingCheckpointError(
                    f"checkpoint model value {name!r} is not a tensor"
                )
            if saved_value.shape != current_value.shape:
                raise MatchingCheckpointError(
                    f"checkpoint model shape differs for {name!r}"
                )
            if saved_value.dtype != current_value.dtype:
                raise MatchingCheckpointError(
                    f"checkpoint model dtype differs for {name!r}"
                )

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore a checkpoint only when every immutable contract matches."""

        required = {
            "version",
            "training_config",
            "model_contract",
            "optimizer_contract",
            "current_step",
            "model_state",
            "optimizer_state",
            "rng_state",
        }
        if not isinstance(state, Mapping) or set(state) != required:
            raise MatchingCheckpointError("checkpoint has an invalid top-level schema")
        if state["version"] != self.STATE_VERSION:
            raise MatchingCheckpointError("unsupported matching checkpoint version")
        if state["training_config"] != asdict(self.config):
            raise MatchingCheckpointError("checkpoint training config does not match")
        if state["model_contract"] != self._model_contract():
            raise MatchingCheckpointError("checkpoint model contract does not match")
        if state["optimizer_contract"] != self._optimizer_contract():
            raise MatchingCheckpointError("checkpoint optimizer contract does not match")

        saved_step = state["current_step"]
        if (
            isinstance(saved_step, bool)
            or not isinstance(saved_step, int)
            or not 0 <= saved_step <= self.config.total_steps
        ):
            raise MatchingCheckpointError("checkpoint current_step is invalid")
        self._validate_model_state(state["model_state"])
        if not isinstance(state["optimizer_state"], Mapping):
            raise MatchingCheckpointError("checkpoint optimizer state must be a mapping")

        # Loading is transactional: a malformed optimizer or RNG state cannot
        # leave the live trainer half-restored.
        previous_model = copy.deepcopy(self.model.state_dict())
        previous_optimizer = copy.deepcopy(self.optimizer.state_dict())
        previous_step = self.current_step
        previous_rng = copy.deepcopy(self._rng_state())
        try:
            self.model.load_state_dict(state["model_state"], strict=True)  # type: ignore[arg-type]
            self.optimizer.load_state_dict(state["optimizer_state"])  # type: ignore[arg-type]
            if self._optimizer_contract() != state["optimizer_contract"]:
                raise MatchingCheckpointError(
                    "checkpoint optimizer state violates its immutable contract"
                )
            self.current_step = saved_step
            self._restore_rng_state(state["rng_state"])
        except Exception as error:
            self.model.load_state_dict(previous_model, strict=True)
            self.optimizer.load_state_dict(previous_optimizer)
            self.current_step = previous_step
            self._restore_rng_state(previous_rng)
            if isinstance(error, MatchingCheckpointError):
                raise
            raise MatchingCheckpointError(
                f"checkpoint state cannot be restored: {error}"
            ) from error

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        """Persist a detached trainer state with ``torch.save``."""

        torch.save(dict(self.state_dict()), Path(path))

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        """Load a checkpoint with PyTorch's restricted weights-only unpickler."""

        try:
            state = torch.load(Path(path), map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, TypeError) as error:
            raise MatchingCheckpointError(
                f"matching checkpoint cannot be loaded safely: {error}"
            ) from error
        if not isinstance(state, Mapping):
            raise MatchingCheckpointError("checkpoint payload must be a mapping")
        self.load_state_dict(state)


def load_matcher_checkpoint(
    path: Union[str, Path],
    *,
    device: str = "cpu",
    require_complete: bool = True,
) -> AttackWeaverMatcher:
    """Restore a matcher for inference from a versioned trainer checkpoint.

    The loader reconstructs the model exclusively from the immutable contract
    stored by :class:`MatchingTrainer`, verifies its parameter declaration,
    and uses PyTorch's restricted ``weights_only`` unpickler.  By default only
    a checkpoint at the manuscript's 500,000th optimization step is accepted.
    """

    try:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError) as error:
        raise MatchingCheckpointError(
            f"matching checkpoint cannot be loaded safely: {error}"
        ) from error
    required = {
        "version",
        "training_config",
        "model_contract",
        "optimizer_contract",
        "current_step",
        "model_state",
        "optimizer_state",
        "rng_state",
    }
    if not isinstance(state, Mapping) or set(state) != required:
        raise MatchingCheckpointError("checkpoint has an invalid top-level schema")
    if state["version"] != MatchingTrainer.STATE_VERSION:
        raise MatchingCheckpointError("unsupported matching checkpoint version")

    training_payload = state["training_config"]
    contract = state["model_contract"]
    if not isinstance(training_payload, Mapping) or not isinstance(contract, Mapping):
        raise MatchingCheckpointError("checkpoint contracts must be mappings")
    try:
        training_config = MatchingTrainingConfig(**dict(training_payload))
    except (TypeError, ValueError) as error:
        raise MatchingCheckpointError("checkpoint training contract is invalid") from error
    contract_fields = {
        "class",
        "node_feature_dim",
        "edge_feature_dim",
        "matching_config",
        "parameters",
    }
    if set(contract) != contract_fields:
        raise MatchingCheckpointError("checkpoint model contract is invalid")
    if contract["class"] != (
        "attackweaver.matching.AttackWeaverMatcher"
    ):
        raise MatchingCheckpointError("checkpoint model class is not AttackWeaverMatcher")
    matching_payload = contract["matching_config"]
    if not isinstance(matching_payload, Mapping):
        raise MatchingCheckpointError("checkpoint matching configuration is invalid")
    try:
        matching_config = MatchingConfig(**dict(matching_payload))
        node_feature_dim = int(contract["node_feature_dim"])
        edge_feature_dim = int(contract["edge_feature_dim"])
    except (TypeError, ValueError, OverflowError) as error:
        raise MatchingCheckpointError("checkpoint model dimensions are invalid") from error
    if node_feature_dim <= 0 or edge_feature_dim <= 0:
        raise MatchingCheckpointError("checkpoint model dimensions must be positive")

    model = AttackWeaverMatcher(
        node_feature_dim=node_feature_dim,
        edge_feature_dim=edge_feature_dim,
        config=matching_config,
    )
    declared_parameters = tuple(
        (name, tuple(parameter.shape), str(parameter.dtype))
        for name, parameter in model.named_parameters()
    )
    if tuple(contract["parameters"]) != declared_parameters:
        raise MatchingCheckpointError("checkpoint parameter contract does not match")
    model_state = state["model_state"]
    if not isinstance(model_state, Mapping):
        raise MatchingCheckpointError("checkpoint model state must be a mapping")
    try:
        model.load_state_dict(model_state, strict=True)  # type: ignore[arg-type]
    except (RuntimeError, TypeError, ValueError) as error:
        raise MatchingCheckpointError("checkpoint model tensors do not match") from error
    current_step = state["current_step"]
    if isinstance(current_step, bool) or not isinstance(current_step, int):
        raise MatchingCheckpointError("checkpoint current_step is invalid")
    if not 0 <= current_step <= training_config.total_steps:
        raise MatchingCheckpointError("checkpoint current_step is invalid")
    if require_complete and current_step != training_config.total_steps:
        raise MatchingCheckpointError(
            "inference requires the completed 500,000-step matching checkpoint"
        )
    try:
        target = torch.device(device)
    except (TypeError, RuntimeError) as error:
        raise MatchingCheckpointError("inference device is invalid") from error
    if target.type == "cuda" and not torch.cuda.is_available():
        raise MatchingCheckpointError("CUDA inference requested without CUDA")
    if target.type not in {"cpu", "cuda"}:
        raise MatchingCheckpointError("matching inference supports cpu or cuda")
    return model.to(target).eval()


__all__ = [
    "BatchFactory",
    "BatchFactoryExhaustedError",
    "MatchingBatch",
    "MatchingBatchError",
    "MatchingCheckpointError",
    "MatchingStepResult",
    "MatchingTrainer",
    "MatchingTrainingConfig",
    "MatchingTrainingError",
    "MatchingTrainingSummary",
    "load_matcher_checkpoint",
    "PAPER_GNN_BATCH_SIZE",
    "PAPER_GNN_LEARNING_RATE",
    "PAPER_GNN_OPTIMIZER",
    "PAPER_GNN_TRAINING_STEPS",
]
