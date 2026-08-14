"""Strict, hash-sealed snapshots of the environment used for reproduction.

The snapshot records what the binding process can actually observe.  It does
not substitute manuscript hardware claims for runtime probes, and it never
reads arbitrary environment variables (which may contain credentials).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


ENVIRONMENT_SNAPSHOT_VERSION = "attackweaver.environment-snapshot.v1"
ENVIRONMENT_SNAPSHOT_PATH_ENV = "ATTACKWEAVER_ENVIRONMENT_SNAPSHOT_PATH"
ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV = (
    "ATTACKWEAVER_ENVIRONMENT_SNAPSHOT_FILE_SHA256"
)
ENVIRONMENT_SNAPSHOT_SHA256_ENV = "ATTACKWEAVER_ENVIRONMENT_SNAPSHOT_SHA256"
ENVIRONMENT_SNAPSHOT_ENV_NAMES = (
    ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV,
    ENVIRONMENT_SNAPSHOT_PATH_ENV,
    ENVIRONMENT_SNAPSHOT_SHA256_ENV,
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DISTRIBUTION_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class EnvironmentSnapshotError(RuntimeError):
    """Raised when an environment snapshot is ambiguous or malformed."""


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise EnvironmentSnapshotError(
            "environment snapshot must be strict JSON"
        ) from error


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _strict_json_object(payload: bytes, name: str) -> Mapping[str, Any]:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise EnvironmentSnapshotError(
                    f"duplicate JSON key in {name}: {key}"
                )
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise EnvironmentSnapshotError(
            f"non-finite JSON number in {name}: {value}"
        )

    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except (UnicodeError, ValueError) as error:
        raise EnvironmentSnapshotError(f"{name} must be strict JSON") from error
    if not isinstance(value, Mapping):
        raise EnvironmentSnapshotError(f"{name} must contain a JSON object")
    return value


def _exact_keys(
    payload: Mapping[str, Any],
    required: Iterable[str],
    optional: Iterable[str],
    location: str,
) -> None:
    if not isinstance(payload, Mapping):
        raise EnvironmentSnapshotError(f"{location} must be an object")
    required_set = set(required)
    allowed = required_set.union(optional)
    actual = set(payload)
    if not required_set.issubset(actual) or not actual.issubset(allowed):
        raise EnvironmentSnapshotError(
            f"invalid {location} keys; missing={sorted(required_set - actual)}, "
            f"extra={sorted(actual - allowed)}"
        )


def _text(name: str, value: object, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or "\x00" in value or value != value.strip():
        raise EnvironmentSnapshotError(f"{name} must be trimmed text")
    if not allow_empty and not value:
        raise EnvironmentSnapshotError(f"{name} must be non-empty text")
    return value


def _optional_text(name: str, value: object) -> Optional[str]:
    if value is None:
        return None
    return _text(name, value)


def _optional_integer(name: str, value: object) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise EnvironmentSnapshotError(
            f"{name} must be a non-negative integer or null"
        )
    return value


def _nonnegative_integer(name: str, value: object) -> int:
    result = _optional_integer(name, value)
    if result is None:
        raise EnvironmentSnapshotError(f"{name} cannot be null")
    return result


def _boolean(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise EnvironmentSnapshotError(f"{name} must be boolean")
    return value


def _sha256_file_stable(path: Path, name: str) -> Tuple[str, str]:
    try:
        invocation = Path(path).absolute()
        resolved = invocation.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise EnvironmentSnapshotError(f"{name} cannot be resolved") from error
    if not resolved.is_file():
        raise EnvironmentSnapshotError(f"{name} is not a regular file: {resolved}")
    before = os.stat(resolved)
    digest = hashlib.sha256()
    try:
        with resolved.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
    except OSError as error:
        raise EnvironmentSnapshotError(f"{name} cannot be hashed") from error
    after = os.stat(resolved)
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after:
        raise EnvironmentSnapshotError(f"{name} changed while it was hashed")
    return str(resolved), digest.hexdigest()


def _canonical_distribution_name(value: object) -> str:
    raw = _text("installed distribution name", value)
    canonical = re.sub(r"[-_.]+", "-", raw).lower()
    if _DISTRIBUTION_NAME.fullmatch(canonical) is None:
        raise EnvironmentSnapshotError(
            f"installed distribution has an invalid name: {raw!r}"
        )
    return canonical


def _installed_distributions() -> Tuple[Mapping[str, str], ...]:
    versions_by_name: Dict[str, str] = {}
    for distribution in importlib.metadata.distributions():
        name = _canonical_distribution_name(distribution.metadata.get("Name"))
        version = _text(
            f"installed distribution {name} version", distribution.version
        )
        existing = versions_by_name.get(name)
        if existing is not None and existing != version:
            raise EnvironmentSnapshotError(
                "installed distribution inventory is ambiguous; "
                f"{name!r} exposes conflicting versions {existing!r} and "
                f"{version!r}"
            )
        # Editable installs can expose the same distribution metadata through
        # more than one sys.path entry.  The environment contract records the
        # normalized package/version inventory, so byte-identical duplicate
        # metadata is one logical installed distribution.
        versions_by_name[name] = version
    return tuple(
        MappingProxyType({"name": name, "version": version})
        for name, version in sorted(versions_by_name.items())
    )


def _python_record() -> Mapping[str, object]:
    resolved, executable_sha256 = _sha256_file_stable(
        Path(sys.executable), "Python executable"
    )
    info = sys.version_info
    return MappingProxyType(
        {
            "compiler": _text(
                "Python compiler", platform.python_compiler().strip()
            ),
            # ``sys.executable`` may preserve a symlink spelling in a parent
            # process while a spawned interpreter reports the resolved target.
            # The executable bytes and canonical target are the runtime
            # identity; recording the mutable launcher spelling would make an
            # otherwise identical parent/child environment compare unequal.
            "executable": resolved,
            "executable_resolved": resolved,
            "executable_sha256": executable_sha256,
            "implementation": _text(
                "Python implementation", platform.python_implementation()
            ),
            "version": _text("Python version", platform.python_version()),
            "version_info": MappingProxyType(
                {
                    "major": int(info.major),
                    "minor": int(info.minor),
                    "micro": int(info.micro),
                    "releaselevel": _text(
                        "Python release level", info.releaselevel
                    ),
                    "serial": int(info.serial),
                }
            ),
        }
    )


def _platform_record() -> Mapping[str, object]:
    libc_name, libc_version = platform.libc_ver()
    return MappingProxyType(
        {
            "byteorder": sys.byteorder,
            "libc": _text("libc name", libc_name.strip(), allow_empty=True),
            "libc_version": _text(
                "libc version", libc_version.strip(), allow_empty=True
            ),
            "machine": _text("platform machine", platform.machine()),
            "release": _text("platform release", platform.release()),
            "system": _text("platform system", platform.system()),
            "version": _text("platform version", platform.version()),
        }
    )


def _unavailable_torch_record(error: Exception) -> Mapping[str, object]:
    status = "unavailable" if isinstance(error, ModuleNotFoundError) else "error"
    return MappingProxyType(
        {
            "cuda_available": False,
            "cuda_compiled_version": None,
            "cudnn_available": False,
            "cudnn_version": None,
            "device_count": 0,
            "devices": (),
            "error_type": type(error).__name__,
            "hip_compiled_version": None,
            "mps_available": False,
            "status": status,
            "version": None,
        }
    )


def _torch_record() -> Mapping[str, object]:
    try:
        torch = importlib.import_module("torch")
    except Exception as error:
        return _unavailable_torch_record(error)
    try:
        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count())
        devices = []
        if cuda_available:
            for index in range(device_count):
                properties = torch.cuda.get_device_properties(index)
                capability = torch.cuda.get_device_capability(index)
                devices.append(
                    MappingProxyType(
                        {
                            "compute_capability": (
                                int(capability[0]),
                                int(capability[1]),
                            ),
                            "index": index,
                            "name": _text(
                                "CUDA device name", str(properties.name)
                            ),
                            "total_memory_bytes": int(properties.total_memory),
                        }
                    )
                )
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_available = bool(
            mps_backend is not None
            and hasattr(mps_backend, "is_available")
            and mps_backend.is_available()
        )
        cudnn_backend = torch.backends.cudnn
        cudnn_available = bool(cudnn_backend.is_available())
        cudnn_version = cudnn_backend.version()
        return MappingProxyType(
            {
                "cuda_available": cuda_available,
                "cuda_compiled_version": _optional_text(
                    "Torch CUDA build version", getattr(torch.version, "cuda", None)
                ),
                "cudnn_available": cudnn_available,
                "cudnn_version": (
                    None if cudnn_version is None else int(cudnn_version)
                ),
                "device_count": device_count,
                "devices": tuple(devices),
                "error_type": None,
                "hip_compiled_version": _optional_text(
                    "Torch HIP build version", getattr(torch.version, "hip", None)
                ),
                "mps_available": mps_available,
                "status": "available",
                "version": _text("Torch version", str(torch.__version__)),
            }
        )
    except Exception as error:
        return _unavailable_torch_record(error)


def _nvidia_smi_record() -> Mapping[str, object]:
    invocation = shutil.which("nvidia-smi")
    base: Dict[str, object] = {
        "error_type": None,
        "executable": None,
        "executable_resolved": None,
        "executable_sha256": None,
        "gpus": (),
        "returncode": None,
        "status": "unavailable",
    }
    if invocation is None:
        return MappingProxyType(base)
    try:
        resolved, executable_sha256 = _sha256_file_stable(
            Path(invocation), "nvidia-smi executable"
        )
        base.update(
            {
                "executable": str(Path(invocation).absolute()),
                "executable_resolved": resolved,
                "executable_sha256": executable_sha256,
            }
        )
        completed = subprocess.run(
            [
                invocation,
                "--query-gpu=index,name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=10.0,
        )
        base["returncode"] = int(completed.returncode)
        if completed.returncode != 0:
            base.update({"error_type": "NvidiaSmiQueryError", "status": "error"})
            return MappingProxyType(base)
        rows = []
        reader = csv.reader(io.StringIO(completed.stdout))
        for raw in reader:
            if len(raw) != 5:
                raise EnvironmentSnapshotError(
                    "nvidia-smi returned an unexpected column count"
                )
            index_text, name, uuid, memory_mib, driver = (
                value.strip() for value in raw
            )
            index = int(index_text)
            memory = int(memory_mib)
            if index < 0 or memory < 0:
                raise EnvironmentSnapshotError(
                    "nvidia-smi returned a negative index or memory size"
                )
            rows.append(
                MappingProxyType(
                    {
                        "driver_version": _text(
                            "NVIDIA driver version", driver
                        ),
                        "index": index,
                        "memory_total_mib": memory,
                        "name": _text("NVIDIA GPU name", name),
                        "uuid": _text("NVIDIA GPU UUID", uuid),
                    }
                )
            )
        rows.sort(key=lambda item: item["index"])
        indexes = tuple(item["index"] for item in rows)
        if indexes != tuple(range(len(rows))):
            raise EnvironmentSnapshotError(
                "nvidia-smi GPU indexes must be contiguous and zero-based"
            )
        base.update({"gpus": tuple(rows), "status": "available"})
    except Exception as error:
        base.update(
            {
                "error_type": type(error).__name__,
                "gpus": (),
                "status": "error",
            }
        )
    return MappingProxyType(base)


def _freeze_rows(
    name: str, value: object, required_keys: Sequence[str]
) -> Tuple[Mapping[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        raise EnvironmentSnapshotError(f"{name} must be an array")
    rows = []
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping):
            raise EnvironmentSnapshotError(f"{name}[{index}] must be an object")
        _exact_keys(raw, required_keys, (), f"{name}[{index}]")
        rows.append(MappingProxyType(dict(raw)))
    return tuple(rows)


def _validate_python(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EnvironmentSnapshotError("python must be an object")
    _exact_keys(
        value,
        (
            "compiler",
            "executable",
            "executable_resolved",
            "executable_sha256",
            "implementation",
            "version",
            "version_info",
        ),
        (),
        "python",
    )
    for name in (
        "compiler",
        "executable",
        "executable_resolved",
        "implementation",
        "version",
    ):
        _text(f"python.{name}", value[name])
    digest = value["executable_sha256"]
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise EnvironmentSnapshotError("python.executable_sha256 is invalid")
    info = value["version_info"]
    if not isinstance(info, Mapping):
        raise EnvironmentSnapshotError("python.version_info must be an object")
    _exact_keys(
        info,
        ("major", "minor", "micro", "releaselevel", "serial"),
        (),
        "python.version_info",
    )
    for name in ("major", "minor", "micro", "serial"):
        _nonnegative_integer(f"python.version_info.{name}", info[name])
    _text("python.version_info.releaselevel", info["releaselevel"])
    result = dict(value)
    result["version_info"] = MappingProxyType(dict(info))
    return MappingProxyType(result)


def _validate_platform(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EnvironmentSnapshotError("platform must be an object")
    keys = (
        "byteorder",
        "libc",
        "libc_version",
        "machine",
        "release",
        "system",
        "version",
    )
    _exact_keys(value, keys, (), "platform")
    for name in keys:
        _text(
            f"platform.{name}",
            value[name],
            allow_empty=name in {"libc", "libc_version"},
        )
    if value["byteorder"] not in {"little", "big"}:
        raise EnvironmentSnapshotError("platform.byteorder is invalid")
    return MappingProxyType(dict(value))


def _validate_distributions(value: object) -> Tuple[Mapping[str, str], ...]:
    rows = _freeze_rows("distributions", value, ("name", "version"))
    normalized = []
    for index, row in enumerate(rows):
        name = _canonical_distribution_name(row["name"])
        if name != row["name"]:
            raise EnvironmentSnapshotError(
                f"distributions[{index}].name is not canonical"
            )
        version = _text(f"distributions[{index}].version", row["version"])
        normalized.append(MappingProxyType({"name": name, "version": version}))
    names = tuple(row["name"] for row in normalized)
    if names != tuple(sorted(names)) or len(set(names)) != len(names):
        raise EnvironmentSnapshotError(
            "distributions must be unique and sorted by canonical name"
        )
    return tuple(normalized)


def _validate_torch(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EnvironmentSnapshotError("torch must be an object")
    keys = (
        "cuda_available",
        "cuda_compiled_version",
        "cudnn_available",
        "cudnn_version",
        "device_count",
        "devices",
        "error_type",
        "hip_compiled_version",
        "mps_available",
        "status",
        "version",
    )
    _exact_keys(value, keys, (), "torch")
    status = _text("torch.status", value["status"])
    if status not in {"available", "unavailable", "error"}:
        raise EnvironmentSnapshotError("torch.status is invalid")
    for name in ("cuda_available", "cudnn_available", "mps_available"):
        _boolean(f"torch.{name}", value[name])
    for name in (
        "cuda_compiled_version",
        "error_type",
        "hip_compiled_version",
        "version",
    ):
        _optional_text(f"torch.{name}", value[name])
    device_count = _nonnegative_integer("torch.device_count", value["device_count"])
    cudnn_version = _optional_integer("torch.cudnn_version", value["cudnn_version"])
    devices = _freeze_rows(
        "torch.devices",
        value["devices"],
        ("compute_capability", "index", "name", "total_memory_bytes"),
    )
    normalized_devices = []
    for index, row in enumerate(devices):
        row_index = _nonnegative_integer(f"torch.devices[{index}].index", row["index"])
        total = _nonnegative_integer(
            f"torch.devices[{index}].total_memory_bytes", row["total_memory_bytes"]
        )
        capability = row["compute_capability"]
        if (
            not isinstance(capability, (list, tuple))
            or len(capability) != 2
            or any(
                isinstance(item, bool) or not isinstance(item, int) or item < 0
                for item in capability
            )
        ):
            raise EnvironmentSnapshotError(
                f"torch.devices[{index}].compute_capability is invalid"
            )
        normalized_devices.append(
            MappingProxyType(
                {
                    "compute_capability": tuple(capability),
                    "index": row_index,
                    "name": _text(f"torch.devices[{index}].name", row["name"]),
                    "total_memory_bytes": total,
                }
            )
        )
    if tuple(row["index"] for row in normalized_devices) != tuple(
        range(len(normalized_devices))
    ):
        raise EnvironmentSnapshotError("torch.devices indexes are invalid")
    if status == "available":
        if value["version"] is None or value["error_type"] is not None:
            raise EnvironmentSnapshotError("available Torch record is inconsistent")
        if device_count != len(normalized_devices) and value["cuda_available"]:
            raise EnvironmentSnapshotError("Torch device count is inconsistent")
    elif value["error_type"] is None:
        raise EnvironmentSnapshotError("unavailable Torch record needs error_type")
    result = dict(value)
    result["cudnn_version"] = cudnn_version
    result["device_count"] = device_count
    result["devices"] = tuple(normalized_devices)
    return MappingProxyType(result)


def _validate_nvidia_smi(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EnvironmentSnapshotError("nvidia_smi must be an object")
    keys = (
        "error_type",
        "executable",
        "executable_resolved",
        "executable_sha256",
        "gpus",
        "returncode",
        "status",
    )
    _exact_keys(value, keys, (), "nvidia_smi")
    status = _text("nvidia_smi.status", value["status"])
    if status not in {"available", "unavailable", "error"}:
        raise EnvironmentSnapshotError("nvidia_smi.status is invalid")
    for name in (
        "error_type",
        "executable",
        "executable_resolved",
        "executable_sha256",
    ):
        _optional_text(f"nvidia_smi.{name}", value[name])
    digest = value["executable_sha256"]
    if digest is not None and (
        not isinstance(digest, str) or _SHA256.fullmatch(digest) is None
    ):
        raise EnvironmentSnapshotError("nvidia_smi executable digest is invalid")
    returncode = _optional_integer("nvidia_smi.returncode", value["returncode"])
    rows = _freeze_rows(
        "nvidia_smi.gpus",
        value["gpus"],
        ("driver_version", "index", "memory_total_mib", "name", "uuid"),
    )
    normalized = []
    for index, row in enumerate(rows):
        row_index = _nonnegative_integer(
            f"nvidia_smi.gpus[{index}].index", row["index"]
        )
        memory = _nonnegative_integer(
            f"nvidia_smi.gpus[{index}].memory_total_mib",
            row["memory_total_mib"],
        )
        normalized.append(
            MappingProxyType(
                {
                    "driver_version": _text(
                        f"nvidia_smi.gpus[{index}].driver_version",
                        row["driver_version"],
                    ),
                    "index": row_index,
                    "memory_total_mib": memory,
                    "name": _text(
                        f"nvidia_smi.gpus[{index}].name", row["name"]
                    ),
                    "uuid": _text(
                        f"nvidia_smi.gpus[{index}].uuid", row["uuid"]
                    ),
                }
            )
        )
    if tuple(row["index"] for row in normalized) != tuple(range(len(normalized))):
        raise EnvironmentSnapshotError("nvidia_smi GPU indexes are invalid")
    if status == "unavailable":
        if any(value[name] is not None for name in keys if name not in {"gpus", "status"}):
            raise EnvironmentSnapshotError("unavailable nvidia-smi record is inconsistent")
    if status == "available" and (
        value["executable"] is None
        or digest is None
        or returncode != 0
        or value["error_type"] is not None
    ):
        raise EnvironmentSnapshotError("available nvidia-smi record is inconsistent")
    if status == "error" and value["error_type"] is None:
        raise EnvironmentSnapshotError("errored nvidia-smi record needs error_type")
    result = dict(value)
    result["gpus"] = tuple(normalized)
    result["returncode"] = returncode
    return MappingProxyType(result)


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """Observed interpreter, package, host, and accelerator inventory."""

    python: Mapping[str, object]
    platform: Mapping[str, object]
    distributions: Tuple[Mapping[str, str], ...]
    torch: Mapping[str, object]
    nvidia_smi: Mapping[str, object]
    format_version: str = ENVIRONMENT_SNAPSHOT_VERSION

    def __post_init__(self) -> None:
        if self.format_version != ENVIRONMENT_SNAPSHOT_VERSION:
            raise EnvironmentSnapshotError(
                "unsupported environment snapshot version"
            )
        object.__setattr__(self, "python", _validate_python(self.python))
        object.__setattr__(self, "platform", _validate_platform(self.platform))
        object.__setattr__(
            self, "distributions", _validate_distributions(self.distributions)
        )
        object.__setattr__(self, "torch", _validate_torch(self.torch))
        object.__setattr__(
            self, "nvidia_smi", _validate_nvidia_smi(self.nvidia_smi)
        )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "distributions": [dict(item) for item in self.distributions],
            "distributions_sha256": _canonical_sha256(
                [dict(item) for item in self.distributions]
            ),
            "format_version": self.format_version,
            "nvidia_smi": _plain_mapping(self.nvidia_smi),
            "platform": _plain_mapping(self.platform),
            "python": _plain_mapping(self.python),
            "torch": _plain_mapping(self.torch),
        }

    @property
    def snapshot_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["snapshot_sha256"] = self.snapshot_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EnvironmentSnapshot":
        _exact_keys(
            payload,
            (
                "distributions",
                "distributions_sha256",
                "format_version",
                "nvidia_smi",
                "platform",
                "python",
                "torch",
            ),
            ("snapshot_sha256",),
            "environment snapshot",
        )
        snapshot = cls(
            python=payload["python"],
            platform=payload["platform"],
            distributions=payload["distributions"],
            torch=payload["torch"],
            nvidia_smi=payload["nvidia_smi"],
            format_version=payload["format_version"],
        )
        distributions_sha256 = payload["distributions_sha256"]
        if (
            not isinstance(distributions_sha256, str)
            or _SHA256.fullmatch(distributions_sha256) is None
            or distributions_sha256
            != snapshot._content_dict()["distributions_sha256"]
        ):
            raise EnvironmentSnapshotError(
                "installed distribution inventory SHA-256 mismatch"
            )
        supplied = payload.get("snapshot_sha256")
        if supplied is not None and (
            not isinstance(supplied, str)
            or _SHA256.fullmatch(supplied) is None
            or supplied != snapshot.snapshot_sha256
        ):
            raise EnvironmentSnapshotError("environment snapshot SHA-256 mismatch")
        return snapshot


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _plain_mapping(value: Mapping[str, object]) -> Dict[str, object]:
    return {key: _plain(item) for key, item in value.items()}


def capture_environment_snapshot() -> EnvironmentSnapshot:
    """Capture only observed, stable environment properties."""

    return EnvironmentSnapshot(
        python=_python_record(),
        platform=_platform_record(),
        distributions=_installed_distributions(),
        torch=_torch_record(),
        nvidia_smi=_nvidia_smi_record(),
    )


def load_environment_snapshot_file(
    path: Path,
    *,
    expected_file_sha256: Optional[str] = None,
    expected_snapshot_sha256: Optional[str] = None,
    verify_current: bool = False,
) -> Tuple[EnvironmentSnapshot, Path, str]:
    """Open one canonical snapshot file and verify both of its hash seals."""

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise EnvironmentSnapshotError(
            "environment snapshot path must be absolute"
        )
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise EnvironmentSnapshotError(
                "environment snapshot path cannot traverse a symbolic link"
            )
    try:
        before = candidate.stat()
        raw = candidate.read_bytes()
        after = candidate.stat()
    except OSError as error:
        raise EnvironmentSnapshotError(
            "environment snapshot must be an existing regular file"
        ) from error
    if not candidate.is_file():
        raise EnvironmentSnapshotError(
            "environment snapshot must be an existing regular file"
        )
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_mode,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after:
        raise EnvironmentSnapshotError(
            "environment snapshot changed while it was read"
        )
    resolved = candidate.resolve(strict=True)
    file_sha256 = hashlib.sha256(raw).hexdigest()
    if expected_file_sha256 is not None and (
        not isinstance(expected_file_sha256, str)
        or _SHA256.fullmatch(expected_file_sha256) is None
        or file_sha256 != expected_file_sha256
    ):
        raise EnvironmentSnapshotError(
            "environment snapshot file SHA-256 mismatch"
        )
    payload = _strict_json_object(raw, "environment snapshot")
    if raw != _canonical_bytes(payload) + b"\n":
        raise EnvironmentSnapshotError(
            "environment snapshot must use canonical JSON plus newline"
        )
    snapshot = EnvironmentSnapshot.from_dict(payload)
    if expected_snapshot_sha256 is not None and (
        not isinstance(expected_snapshot_sha256, str)
        or _SHA256.fullmatch(expected_snapshot_sha256) is None
        or snapshot.snapshot_sha256 != expected_snapshot_sha256
    ):
        raise EnvironmentSnapshotError(
            "environment snapshot semantic SHA-256 mismatch"
        )
    if verify_current:
        verify_environment_snapshot(snapshot)
    return snapshot, resolved, file_sha256


def environment_snapshot_variables(
    path: Path,
    snapshot: EnvironmentSnapshot,
    file_sha256: str,
) -> Mapping[str, str]:
    """Return the reserved variables that bind a process to one snapshot."""

    if not isinstance(snapshot, EnvironmentSnapshot):
        raise TypeError("snapshot must be an EnvironmentSnapshot")
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        raise EnvironmentSnapshotError(
            "environment snapshot path must be absolute"
        )
    path_text = str(candidate.resolve(strict=False))
    if not isinstance(file_sha256, str) or _SHA256.fullmatch(file_sha256) is None:
        raise EnvironmentSnapshotError(
            "environment snapshot file SHA-256 is invalid"
        )
    return MappingProxyType(
        {
            ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV: file_sha256,
            ENVIRONMENT_SNAPSHOT_PATH_ENV: path_text,
            ENVIRONMENT_SNAPSHOT_SHA256_ENV: snapshot.snapshot_sha256,
        }
    )


def compare_environment_snapshots(
    expected: EnvironmentSnapshot, measured: EnvironmentSnapshot
) -> Mapping[str, object]:
    """Return bounded diagnostics for two unequal snapshots."""

    expected_packages = {
        item["name"]: item["version"] for item in expected.distributions
    }
    measured_packages = {
        item["name"]: item["version"] for item in measured.distributions
    }
    common = set(expected_packages).intersection(measured_packages)
    return MappingProxyType(
        {
            "added_distributions": tuple(
                sorted(set(measured_packages).difference(expected_packages))
            ),
            "changed_distributions": tuple(
                sorted(
                    name
                    for name in common
                    if expected_packages[name] != measured_packages[name]
                )
            ),
            "nvidia_smi_changed": expected.nvidia_smi != measured.nvidia_smi,
            "platform_changed": expected.platform != measured.platform,
            "python_changed": expected.python != measured.python,
            "removed_distributions": tuple(
                sorted(set(expected_packages).difference(measured_packages))
            ),
            "torch_changed": expected.torch != measured.torch,
        }
    )


def verify_environment_snapshot(
    expected: EnvironmentSnapshot,
) -> EnvironmentSnapshot:
    """Recapture the current process environment and require an exact match."""

    if not isinstance(expected, EnvironmentSnapshot):
        raise TypeError("expected must be an EnvironmentSnapshot")
    measured = capture_environment_snapshot()
    if measured.snapshot_sha256 != expected.snapshot_sha256:
        differences = compare_environment_snapshots(expected, measured)
        raise EnvironmentSnapshotError(
            "execution environment changed after workflow binding; "
            + ", ".join(f"{key}={value}" for key, value in differences.items())
        )
    return measured


__all__ = [
    "ENVIRONMENT_SNAPSHOT_ENV_NAMES",
    "ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV",
    "ENVIRONMENT_SNAPSHOT_PATH_ENV",
    "ENVIRONMENT_SNAPSHOT_SHA256_ENV",
    "ENVIRONMENT_SNAPSHOT_VERSION",
    "EnvironmentSnapshot",
    "EnvironmentSnapshotError",
    "capture_environment_snapshot",
    "compare_environment_snapshots",
    "environment_snapshot_variables",
    "load_environment_snapshot_file",
    "verify_environment_snapshot",
]
