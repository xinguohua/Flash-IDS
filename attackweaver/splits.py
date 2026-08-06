"""Chronological data splitting contract used by AttackWeaver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True, order=True)
class TimedItem:
    timestamp: float
    item_id: str

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("item_id must be non-empty")


@dataclass(frozen=True)
class ChronologicalSplit:
    train: tuple[TimedItem, ...]
    validation: tuple[TimedItem, ...]
    test: tuple[TimedItem, ...]

    def assert_disjoint(self) -> None:
        groups = [
            {item.item_id for item in self.train},
            {item.item_id for item in self.validation},
            {item.item_id for item in self.test},
        ]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("chronological split contains overlapping item IDs")


def chronological_8_1_1(items: Iterable[TimedItem]) -> ChronologicalSplit:
    """Stable chronological 80/10/10 split of benign records.

    Timestamp ties are resolved by stable ``item_id`` order because the paper
    does not specify a tie rule. The rule is recorded here so repeated runs do
    not depend on filesystem or hash iteration order.
    """

    rows = tuple(sorted(items))
    if len({row.item_id for row in rows}) != len(rows):
        raise ValueError("item IDs must be unique")
    if len(rows) < 10:
        raise ValueError("at least ten records are required for an 8:1:1 split")
    train_end = int(len(rows) * 0.8)
    validation_end = int(len(rows) * 0.9)
    split = ChronologicalSplit(
        train=rows[:train_end],
        validation=rows[train_end:validation_end],
        test=rows[validation_end:],
    )
    split.assert_disjoint()
    return split


def assert_later_attack_window(
    benign: Sequence[TimedItem], attack: Sequence[TimedItem]
) -> None:
    if not benign or not attack:
        raise ValueError("both benign and attack windows must be non-empty")
    if min(item.timestamp for item in attack) <= max(item.timestamp for item in benign):
        raise ValueError("attack-derived evaluation data must be from a later window")
