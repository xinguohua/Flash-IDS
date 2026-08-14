"""Wall-clock, host-memory, CUDA-memory, and nvidia-smi measurement utilities.

Host and GPU collection have explicit ``required``, ``optional``, and
``disabled`` policies.  Required measurements fail closed.  Optional
measurements remain ``None`` and carry a notice when their backend is absent,
so an unavailable sensor is never silently reported as zero.
"""

from __future__ import annotations

import importlib
import math
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic_ns, perf_counter
from types import MappingProxyType
from typing import Any, Dict, Iterator, Mapping, Optional, Tuple, Union


class ResourceUnavailableError(RuntimeError):
    """Raised when a resource required by the measurement policy is absent."""


def _import_psutil() -> Any:
    return importlib.import_module("psutil")


def _import_torch() -> Any:
    return importlib.import_module("torch")


def _nvidia_smi_device(cuda_device: Optional[Union[int, str]]) -> Optional[str]:
    if cuda_device is None:
        return None
    value = str(cuda_device).strip()
    if value.lower().startswith("cuda:"):
        value = value.split(":", 1)[1]
    if not value:
        raise ValueError("cuda_device cannot resolve to an empty nvidia-smi device")
    return value


def _read_nvidia_smi_used_memory_bytes(
    binary: str, cuda_device: Optional[Union[int, str]]
) -> int:
    """Read device-used memory through nvidia-smi without invoking a shell."""

    command = [
        binary,
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]
    device = _nvidia_smi_device(cuda_device)
    if device is not None:
        command.append(f"--id={device}")
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ResourceUnavailableError(f"nvidia-smi query failed: {detail}")
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ResourceUnavailableError(
            "nvidia-smi query must resolve exactly one GPU; set cuda_device explicitly"
        )
    try:
        mebibytes = float(rows[0])
    except ValueError as error:
        raise ResourceUnavailableError("nvidia-smi returned invalid memory.used") from error
    if not math.isfinite(mebibytes) or mebibytes < 0:
        raise ResourceUnavailableError("nvidia-smi returned invalid memory.used")
    return int(round(mebibytes * 1024 * 1024))


def _validate_mode(name: str, mode: str) -> None:
    if mode not in {"required", "optional", "disabled"}:
        raise ValueError(f"{name} must be required, optional, or disabled")


@dataclass(frozen=True)
class ResourcePolicy:
    """Availability and sampling policy for one measurement scope."""

    host: str = "optional"
    gpu: str = "optional"
    nvidia_smi: str = "optional"
    poll_interval_seconds: float = 0.05
    cuda_device: Optional[Union[int, str]] = None
    nvidia_smi_binary: str = "nvidia-smi"

    def __post_init__(self) -> None:
        _validate_mode("host", self.host)
        _validate_mode("gpu", self.gpu)
        _validate_mode("nvidia_smi", self.nvidia_smi)
        if (
            isinstance(self.poll_interval_seconds, bool)
            or not isinstance(self.poll_interval_seconds, (int, float))
            or not math.isfinite(float(self.poll_interval_seconds))
            or self.poll_interval_seconds <= 0
        ):
            raise ValueError("poll_interval_seconds must be finite and positive")
        if self.cuda_device is not None and not isinstance(
            self.cuda_device, (int, str)
        ):
            raise ValueError("cuda_device must be an integer, string, or None")
        if isinstance(self.cuda_device, bool):
            raise ValueError("cuda_device cannot be boolean")
        if (
            not isinstance(self.nvidia_smi_binary, str)
            or not self.nvidia_smi_binary.strip()
        ):
            raise ValueError("nvidia_smi_binary must be non-empty text")


@dataclass(frozen=True)
class ResourceSnapshot:
    elapsed_seconds: float
    host_peak_rss_bytes: Optional[int]
    gpu_peak_allocated_bytes: Optional[int]
    gpu_peak_reserved_bytes: Optional[int]
    gpu_peak_nvidia_smi_bytes: Optional[int]
    host_available: bool
    gpu_available: bool
    nvidia_smi_available: bool
    notices: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be finite and non-negative")
        for name in (
            "host_peak_rss_bytes",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
            "gpu_peak_nvidia_smi_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.host_available != (self.host_peak_rss_bytes is not None):
            raise ValueError("host availability and host measurement disagree")
        gpu_values = (
            self.gpu_peak_allocated_bytes,
            self.gpu_peak_reserved_bytes,
        )
        if self.gpu_available != all(value is not None for value in gpu_values):
            raise ValueError("GPU availability and GPU measurements disagree")
        if self.nvidia_smi_available != (
            self.gpu_peak_nvidia_smi_bytes is not None
        ):
            raise ValueError(
                "nvidia-smi availability and nvidia-smi measurement disagree"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "elapsed_seconds": self.elapsed_seconds,
            "host_peak_rss_bytes": self.host_peak_rss_bytes,
            "gpu_peak_allocated_bytes": self.gpu_peak_allocated_bytes,
            "gpu_peak_reserved_bytes": self.gpu_peak_reserved_bytes,
            "gpu_peak_nvidia_smi_bytes": self.gpu_peak_nvidia_smi_bytes,
            "host_available": self.host_available,
            "gpu_available": self.gpu_available,
            "nvidia_smi_available": self.nvidia_smi_available,
            "notices": list(self.notices),
        }


class ResourceMonitor:
    """Context manager recording elapsed time and optional memory peaks."""

    def __init__(self, policy: Optional[ResourcePolicy] = None) -> None:
        self.policy = policy if policy is not None else ResourcePolicy()
        self._active = False
        self._finished = False
        self._start = 0.0
        self._process = None
        self._torch = None
        self._cuda_device = None
        self._host_peak: Optional[int] = None
        self._host_error: Optional[Exception] = None
        self._stop_event: Optional[threading.Event] = None
        self._host_thread: Optional[threading.Thread] = None
        self._nvidia_smi_peak: Optional[int] = None
        self._nvidia_smi_error: Optional[Exception] = None
        self._nvidia_smi_stop_event: Optional[threading.Event] = None
        self._nvidia_smi_thread: Optional[threading.Thread] = None
        self._notices = []  # type: ignore[var-annotated]
        self._snapshot: Optional[ResourceSnapshot] = None

    @property
    def snapshot(self) -> ResourceSnapshot:
        if self._snapshot is None:
            raise RuntimeError("resource snapshot is available only after the context exits")
        return self._snapshot

    def _notice_or_raise(self, mode: str, message: str, error: Exception) -> None:
        if mode == "required":
            raise ResourceUnavailableError(message) from error
        self._notices.append(f"{message}: {type(error).__name__}")

    def _start_host_monitoring(self) -> None:
        if self.policy.host == "disabled":
            self._notices.append("host measurement disabled by policy")
            return
        try:
            psutil = _import_psutil()
            self._process = psutil.Process()
            self._host_peak = int(self._process.memory_info().rss)
        except Exception as error:
            self._process = None
            self._host_peak = None
            self._notice_or_raise(
                self.policy.host, "host RSS measurement unavailable", error
            )
            return

        self._stop_event = threading.Event()
        self._host_thread = threading.Thread(
            target=self._poll_host,
            name="attackweaver-rss-monitor",
            daemon=True,
        )
        self._host_thread.start()

    def _poll_host(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.wait(self.policy.poll_interval_seconds):
            try:
                assert self._process is not None
                rss = int(self._process.memory_info().rss)
                self._host_peak = max(self._host_peak or 0, rss)
            except Exception as error:
                self._host_error = error
                self._stop_event.set()
                return

    def _start_gpu_monitoring(self) -> None:
        if self.policy.gpu == "disabled":
            self._notices.append("GPU measurement disabled by policy")
            return
        try:
            torch = _import_torch()
            if not bool(torch.cuda.is_available()):
                raise ResourceUnavailableError("CUDA is not available")
            device = (
                self.policy.cuda_device
                if self.policy.cuda_device is not None
                else int(torch.cuda.current_device())
            )
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            self._torch = torch
            self._cuda_device = device
        except Exception as error:
            self._torch = None
            self._cuda_device = None
            self._notice_or_raise(
                self.policy.gpu, "CUDA peak-memory measurement unavailable", error
            )

    def _start_nvidia_smi_monitoring(self) -> None:
        if self.policy.nvidia_smi == "disabled":
            self._notices.append("nvidia-smi measurement disabled by policy")
            return
        try:
            self._nvidia_smi_peak = _read_nvidia_smi_used_memory_bytes(
                self.policy.nvidia_smi_binary,
                self.policy.cuda_device,
            )
        except Exception as error:
            self._nvidia_smi_peak = None
            self._notice_or_raise(
                self.policy.nvidia_smi,
                "nvidia-smi peak-memory measurement unavailable",
                error,
            )
            return
        self._nvidia_smi_stop_event = threading.Event()
        self._nvidia_smi_thread = threading.Thread(
            target=self._poll_nvidia_smi,
            name="attackweaver-nvidia-smi-monitor",
            daemon=True,
        )
        self._nvidia_smi_thread.start()

    def _poll_nvidia_smi(self) -> None:
        assert self._nvidia_smi_stop_event is not None
        while not self._nvidia_smi_stop_event.wait(
            self.policy.poll_interval_seconds
        ):
            try:
                used = _read_nvidia_smi_used_memory_bytes(
                    self.policy.nvidia_smi_binary,
                    self.policy.cuda_device,
                )
                self._nvidia_smi_peak = max(self._nvidia_smi_peak or 0, used)
            except Exception as error:
                self._nvidia_smi_error = error
                self._nvidia_smi_stop_event.set()
                return

    def __enter__(self) -> "ResourceMonitor":
        if self._active or self._finished:
            raise RuntimeError("ResourceMonitor instances are single-use")
        self._active = True
        self._start = perf_counter()
        try:
            self._start_host_monitoring()
            self._start_gpu_monitoring()
            self._start_nvidia_smi_monitoring()
        except Exception:
            self._stop_host_thread()
            self._stop_nvidia_smi_thread()
            self._active = False
            self._finished = True
            raise
        return self

    def _stop_host_thread(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._host_thread is not None:
            self._host_thread.join(
                timeout=max(1.0, self.policy.poll_interval_seconds * 4)
            )
        if self._process is not None and self._host_error is None:
            try:
                rss = int(self._process.memory_info().rss)
                self._host_peak = max(self._host_peak or 0, rss)
            except Exception as error:
                self._host_error = error

    def _stop_nvidia_smi_thread(self) -> None:
        if self._nvidia_smi_stop_event is not None:
            self._nvidia_smi_stop_event.set()
        if self._nvidia_smi_thread is not None:
            self._nvidia_smi_thread.join(
                timeout=max(1.0, self.policy.poll_interval_seconds * 4)
            )
        if self._nvidia_smi_peak is not None and self._nvidia_smi_error is None:
            try:
                used = _read_nvidia_smi_used_memory_bytes(
                    self.policy.nvidia_smi_binary,
                    self.policy.cuda_device,
                )
                self._nvidia_smi_peak = max(self._nvidia_smi_peak, used)
            except Exception as error:
                self._nvidia_smi_error = error

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if not self._active:
            raise RuntimeError("ResourceMonitor is not active")
        self._stop_host_thread()
        self._stop_nvidia_smi_thread()

        gpu_allocated: Optional[int] = None
        gpu_reserved: Optional[int] = None
        gpu_error: Optional[Exception] = None
        if self._torch is not None:
            try:
                self._torch.cuda.synchronize(self._cuda_device)
                gpu_allocated = int(
                    self._torch.cuda.max_memory_allocated(self._cuda_device)
                )
                gpu_reserved = int(
                    self._torch.cuda.max_memory_reserved(self._cuda_device)
                )
            except Exception as error:
                gpu_error = error

        elapsed = perf_counter() - self._start
        self._active = False
        self._finished = True

        deferred_required_error: Optional[Exception] = None
        if self._host_error is not None:
            self._host_peak = None
            message = (
                "host RSS measurement failed during execution: "
                f"{type(self._host_error).__name__}"
            )
            if self.policy.host == "required":
                deferred_required_error = ResourceUnavailableError(message)
                deferred_required_error.__cause__ = self._host_error
            else:
                self._notices.append(message)
        if gpu_error is not None:
            message = (
                "CUDA peak-memory measurement failed during execution: "
                f"{type(gpu_error).__name__}"
            )
            if self.policy.gpu == "required" and deferred_required_error is None:
                deferred_required_error = ResourceUnavailableError(message)
                deferred_required_error.__cause__ = gpu_error
            else:
                self._notices.append(message)
        if self._nvidia_smi_error is not None:
            self._nvidia_smi_peak = None
            message = (
                "nvidia-smi peak-memory measurement failed during execution: "
                f"{type(self._nvidia_smi_error).__name__}"
            )
            if (
                self.policy.nvidia_smi == "required"
                and deferred_required_error is None
            ):
                deferred_required_error = ResourceUnavailableError(message)
                deferred_required_error.__cause__ = self._nvidia_smi_error
            else:
                self._notices.append(message)

        self._snapshot = ResourceSnapshot(
            elapsed_seconds=elapsed,
            host_peak_rss_bytes=self._host_peak,
            gpu_peak_allocated_bytes=gpu_allocated,
            gpu_peak_reserved_bytes=gpu_reserved,
            gpu_peak_nvidia_smi_bytes=self._nvidia_smi_peak,
            host_available=self._host_peak is not None,
            gpu_available=gpu_allocated is not None and gpu_reserved is not None,
            nvidia_smi_available=self._nvidia_smi_peak is not None,
            notices=tuple(self._notices),
        )
        if deferred_required_error is not None and exc_type is None:
            raise deferred_required_error
        return False


class StageResourceBook:
    """Measure each pipeline stage with the same resource-sensor policy."""

    def __init__(self, policy: Optional[ResourcePolicy] = None) -> None:
        self.policy = policy if policy is not None else ResourcePolicy()
        self._snapshots: Dict[str, ResourceSnapshot] = {}
        self._intervals: Dict[str, Tuple[int, int]] = {}
        self._active_names = set()

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("stage name must be non-empty text")
        if name in self._snapshots or name in self._active_names:
            raise ValueError(f"stage {name!r} has already been measured")
        self._active_names.add(name)
        monitor = ResourceMonitor(self.policy)
        started_monotonic_ns = monotonic_ns()
        ended_monotonic_ns: Optional[int] = None
        try:
            with monitor:
                yield
        finally:
            ended_monotonic_ns = monotonic_ns()
            self._active_names.remove(name)
            if monitor._snapshot is not None:
                self._snapshots[name] = monitor.snapshot
                self._intervals[name] = (
                    started_monotonic_ns,
                    ended_monotonic_ns,
                )

    @property
    def snapshots(self) -> Mapping[str, ResourceSnapshot]:
        if self._active_names:
            raise RuntimeError("cannot read stage resources during measurement")
        return MappingProxyType(dict(sorted(self._snapshots.items())))

    @property
    def monotonic_intervals(self) -> Mapping[str, Tuple[int, int]]:
        """Actual process-monotonic boundaries aligned with each snapshot."""

        if self._active_names:
            raise RuntimeError("cannot read stage intervals during measurement")
        if set(self._intervals) != set(self._snapshots):
            raise RuntimeError("stage intervals and resource snapshots disagree")
        return MappingProxyType(dict(sorted(self._intervals.items())))

    def aggregate_snapshot(self, elapsed_seconds: float) -> ResourceSnapshot:
        if not self._snapshots:
            raise ValueError("at least one stage resource snapshot is required")

        def peak(field: str) -> Optional[int]:
            values = [
                getattr(snapshot, field)
                for snapshot in self._snapshots.values()
                if getattr(snapshot, field) is not None
            ]
            return max(values) if values else None

        host = peak("host_peak_rss_bytes")
        allocated = peak("gpu_peak_allocated_bytes")
        reserved = peak("gpu_peak_reserved_bytes")
        nvidia_smi = peak("gpu_peak_nvidia_smi_bytes")
        notices = tuple(
            sorted(
                {
                    f"{stage}: {notice}"
                    for stage, snapshot in self._snapshots.items()
                    for notice in snapshot.notices
                }
            )
        )
        return ResourceSnapshot(
            elapsed_seconds=float(elapsed_seconds),
            host_peak_rss_bytes=host,
            gpu_peak_allocated_bytes=allocated,
            gpu_peak_reserved_bytes=reserved,
            gpu_peak_nvidia_smi_bytes=nvidia_smi,
            host_available=host is not None,
            gpu_available=allocated is not None and reserved is not None,
            nvidia_smi_available=nvidia_smi is not None,
            notices=notices,
        )

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: snapshot.to_dict()
            for name, snapshot in sorted(self.snapshots.items())
        }


class StageTimerBook:
    """Collect non-overwriting stage durations with ``perf_counter``."""

    def __init__(self) -> None:
        self._durations: Dict[str, float] = {}
        self._active_names = set()

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("stage name must be a non-empty string")
        if name in self._durations or name in self._active_names:
            raise ValueError(f"stage {name!r} has already been measured")
        self._active_names.add(name)
        started = perf_counter()
        try:
            yield
        finally:
            duration = perf_counter() - started
            self._active_names.remove(name)
            self._durations[name] = duration

    @property
    def durations(self) -> Mapping[str, float]:
        if self._active_names:
            raise RuntimeError("cannot read durations while a stage is active")
        return MappingProxyType(dict(sorted(self._durations.items())))
