"""AttackWeaver implementation for provenance-based threat hunting.

The package exposes versioned method, configuration, grounding, training, and
evaluation contracts; see ``REPRODUCTION.md`` for the execution protocol.
"""

from .config import MatchingConfig, PartitionConfig, ReasoningConfig

__all__ = ["MatchingConfig", "PartitionConfig", "ReasoningConfig"]
__version__ = "1.0.0"
