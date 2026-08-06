"""Configuration with manuscript operating points as executable defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PartitionConfig:
    """Partition settings.

    ``base_weight`` is a normalization only. The manuscript specifies every
    weight as a multiple of :math:`W_base` but does not give its magnitude.
    Scaling all weights equally does not change weighted modularity.
    """

    seed: int
    gamma: float = 1.0
    base_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.gamma <= 0:
            raise ValueError("gamma must be positive")
        if self.base_weight <= 0:
            raise ValueError("base_weight must be positive")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an explicit integer")


@dataclass(frozen=True)
class MatchingConfig:
    layers: int = 5
    node_state_dim: int = 32
    edge_state_dim: int = 16
    selection_weight: float = 0.3
    match_threshold: float = 0.4
    gumbel_temperature: Optional[float] = None
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.layers != 5:
            raise ValueError("the paper-aligned encoder uses exactly five layers")
        if self.node_state_dim != 32 or self.edge_state_dim != 16:
            raise ValueError("paper-aligned state dimensions are node=32, edge=16")
        if self.selection_weight < 0:
            raise ValueError("selection_weight must be non-negative")
        if not 0 < self.match_threshold < 1:
            raise ValueError("match_threshold must lie in (0, 1)")
        if self.gumbel_temperature is not None and self.gumbel_temperature <= 0:
            raise ValueError("gumbel_temperature must be positive when specified")

    def require_training_temperature(self) -> float:
        if self.gumbel_temperature is None:
            raise ValueError(
                "The manuscript does not specify the relaxed-Bernoulli "
                "temperature; set gumbel_temperature explicitly for training."
            )
        return self.gumbel_temperature


@dataclass(frozen=True)
class ReasoningConfig:
    top_k: int = 7
    max_depth: int = 6

    def __post_init__(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer")
