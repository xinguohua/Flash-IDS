import pytest

from attackweaver.splits import (
    TimedItem,
    assert_later_attack_window,
    chronological_8_1_1,
)


def test_chronological_split_is_8_1_1_and_stable() -> None:
    rows = [TimedItem(float(i // 2), f"id-{i:02d}") for i in reversed(range(20))]
    split = chronological_8_1_1(rows)
    assert (len(split.train), len(split.validation), len(split.test)) == (16, 2, 2)
    assert split.train[-1].timestamp <= split.validation[0].timestamp
    assert split.validation[-1].timestamp <= split.test[0].timestamp
    assert split.train[0].item_id == "id-00"


def test_later_attack_window_is_enforced() -> None:
    benign = [TimedItem(1, "b1"), TimedItem(2, "b2")]
    assert_later_attack_window(benign, [TimedItem(3, "a1")])
    with pytest.raises(ValueError, match="later window"):
        assert_later_attack_window(benign, [TimedItem(2, "a1")])
