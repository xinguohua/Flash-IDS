"""Paper-derived AttackWeaver reference implementation.

The public repository does not include the authors' final data or checkpoints;
see :mod:`REPRODUCTION.md` for the precise reproducibility boundary.
"""

from .config import MatchingConfig, PartitionConfig, ReasoningConfig

__all__ = ["MatchingConfig", "PartitionConfig", "ReasoningConfig"]
__version__ = "0.1.0"
