from types import SimpleNamespace

import pytest

import attackweaver.resource_monitor as resource_monitor
from attackweaver.resource_monitor import (
    ResourceMonitor,
    ResourcePolicy,
    ResourceUnavailableError,
    StageResourceBook,
    StageTimerBook,
)


class _FakeProcess:
    def __init__(self):
        self.values = iter((100, 300, 200, 200))

    def memory_info(self):
        return SimpleNamespace(rss=next(self.values, 200))


class _FakePsutil:
    @staticmethod
    def Process():
        return _FakeProcess()


class _FakeCuda:
    synchronized = []

    @staticmethod
    def is_available():
        return True

    @staticmethod
    def current_device():
        return 2

    @classmethod
    def synchronize(cls, device):
        cls.synchronized.append(device)

    @staticmethod
    def reset_peak_memory_stats(device):
        assert device == 2

    @staticmethod
    def max_memory_allocated(device):
        assert device == 2
        return 4096

    @staticmethod
    def max_memory_reserved(device):
        assert device == 2
        return 8192


class _FakeTorch:
    cuda = _FakeCuda


def _missing_dependency():
    raise ImportError("not installed")


def test_resource_monitor_records_host_gpu_and_elapsed(monkeypatch):
    monkeypatch.setattr(resource_monitor, "_import_psutil", lambda: _FakePsutil)
    monkeypatch.setattr(resource_monitor, "_import_torch", lambda: _FakeTorch)
    monitor = ResourceMonitor(
        ResourcePolicy(
            host="required",
            gpu="required",
            nvidia_smi="disabled",
            poll_interval_seconds=0.001,
        )
    )
    with monitor:
        sum(range(100))

    snapshot = monitor.snapshot
    assert snapshot.elapsed_seconds >= 0
    assert snapshot.host_available
    assert snapshot.host_peak_rss_bytes >= 100
    assert snapshot.gpu_available
    assert snapshot.gpu_peak_allocated_bytes == 4096
    assert snapshot.gpu_peak_reserved_bytes == 8192
    assert snapshot.notices == ("nvidia-smi measurement disabled by policy",)


def test_optional_resources_are_explicitly_unavailable(monkeypatch):
    monkeypatch.setattr(resource_monitor, "_import_psutil", _missing_dependency)
    monkeypatch.setattr(resource_monitor, "_import_torch", _missing_dependency)
    monitor = ResourceMonitor(
        ResourcePolicy(host="optional", gpu="optional", nvidia_smi="disabled")
    )
    with monitor:
        pass
    snapshot = monitor.snapshot
    assert snapshot.host_peak_rss_bytes is None
    assert snapshot.gpu_peak_allocated_bytes is None
    assert not snapshot.host_available
    assert not snapshot.gpu_available
    assert len(snapshot.notices) == 3


def test_required_resource_fails_closed(monkeypatch):
    monkeypatch.setattr(resource_monitor, "_import_psutil", _missing_dependency)
    with pytest.raises(ResourceUnavailableError, match="host RSS"):
        with ResourceMonitor(ResourcePolicy(host="required", gpu="disabled")):
            pass


def test_disabled_resources_are_not_reported_as_zero():
    monitor = ResourceMonitor(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )
    with monitor:
        pass
    assert monitor.snapshot.host_peak_rss_bytes is None
    assert monitor.snapshot.gpu_peak_allocated_bytes is None
    assert "disabled" in " ".join(monitor.snapshot.notices)


def test_stage_timer_book_records_once_even_when_stage_raises():
    timers = StageTimerBook()
    with pytest.raises(RuntimeError, match="boom"):
        with timers.measure("matching"):
            raise RuntimeError("boom")
    assert timers.durations["matching"] >= 0
    with pytest.raises(ValueError, match="already"):
        with timers.measure("matching"):
            pass


def test_resource_monitor_is_single_use():
    monitor = ResourceMonitor(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )
    with monitor:
        pass
    with pytest.raises(RuntimeError, match="single-use"):
        with monitor:
            pass


def test_nvidia_smi_peak_is_sampled_and_reported(monkeypatch):
    values = iter((100, 300, 200))

    def sample(binary, device):
        assert binary == "nvidia-smi"
        assert device == 2
        return next(values, 200)

    monkeypatch.setattr(
        resource_monitor, "_read_nvidia_smi_used_memory_bytes", sample
    )
    monitor = ResourceMonitor(
        ResourcePolicy(
            host="disabled",
            gpu="disabled",
            nvidia_smi="required",
            cuda_device=2,
            poll_interval_seconds=0.001,
        )
    )
    with monitor:
        sum(range(100))
    assert monitor.snapshot.nvidia_smi_available
    assert monitor.snapshot.gpu_peak_nvidia_smi_bytes >= 200
    assert monitor.snapshot.to_dict()["gpu_peak_nvidia_smi_bytes"] >= 200


def test_stage_resource_book_preserves_stage_boundaries_and_peak() -> None:
    book = StageResourceBook(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )
    with book.measure("partition"):
        sum(range(100))
    with book.measure("search"):
        sum(range(200))
    assert tuple(book.snapshots) == ("partition", "search")
    assert set(book.to_dict()) == {"partition", "search"}
    aggregate = book.aggregate_snapshot(1.5)
    assert aggregate.elapsed_seconds == 1.5
    assert not aggregate.host_available
    with pytest.raises(ValueError, match="already"):
        with book.measure("search"):
            pass
