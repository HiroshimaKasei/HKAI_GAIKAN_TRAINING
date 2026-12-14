"""Which processor this PC can train on, and a plain reason when the GPU cannot be used.

The module imports PyTorch only inside :func:`probe_hardware`, which is meant to run in the
short-lived ``app.workers.hardware_probe`` process so the window never waits for it and never
keeps a CUDA context open.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import subprocess
import sys
from typing import Any, Iterable
import warnings

# Oldest NVIDIA driver branch that can run a PyTorch build for each CUDA major version
# (NVIDIA CUDA release notes, "minimum required driver version for CUDA minor version compatibility").
MINIMUM_DRIVER_BRANCH_BY_CUDA_MAJOR = {13: 580, 12: 525, 11: 450}

PROBLEM_NONE = ""
PROBLEM_NO_GPU = "no_gpu"
PROBLEM_CPU_BUILD = "cpu_build"
PROBLEM_DRIVER = "driver"
PROBLEM_ARCHITECTURE = "architecture"
PROBLEM_UNUSABLE = "unusable"
PROBLEM_UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    """What was found on this PC. ``gpu_usable`` is the only field training decisions rely on."""

    gpu_usable: bool = False
    problem: str = PROBLEM_UNKNOWN
    gpu_name: str = ""
    gpu_memory_mb: int = 0
    gpu_architecture: str = ""
    driver_version: str = ""
    torch_version: str = ""
    cuda_build: str = ""
    supported_architectures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize for the probe process."""
        payload = asdict(self)
        payload["supported_architectures"] = list(self.supported_architectures)
        return payload

    @classmethod
    def from_dict(cls, payload: object) -> "HardwareInfo":
        """Read a probe result, falling back to "unknown" for anything malformed."""
        if not isinstance(payload, dict):
            return cls()
        try:
            return cls(
                gpu_usable=payload.get("gpu_usable") is True,
                problem=str(payload.get("problem", PROBLEM_UNKNOWN)),
                gpu_name=str(payload.get("gpu_name", "")),
                gpu_memory_mb=int(payload.get("gpu_memory_mb", 0) or 0),
                gpu_architecture=str(payload.get("gpu_architecture", "")),
                driver_version=str(payload.get("driver_version", "")),
                torch_version=str(payload.get("torch_version", "")),
                cuda_build=str(payload.get("cuda_build", "")),
                supported_architectures=tuple(str(item) for item in payload.get("supported_architectures", ())),
            )
        except (TypeError, ValueError):
            return cls()

    def minimum_driver_branch(self) -> int | None:
        """Return the oldest driver branch the installed PyTorch CUDA build accepts, when known."""
        try:
            return MINIMUM_DRIVER_BRANCH_BY_CUDA_MAJOR.get(int(self.cuda_build.split(".")[0]))
        except (ValueError, IndexError):
            return None

    def details(self) -> str:
        """Return the hardware facts as one line of data (no translatable words)."""
        parts = [self.gpu_name] if self.gpu_name else []
        if self.gpu_memory_mb > 0:
            parts.append(f"{self.gpu_memory_mb / 1024:.0f} GB")
        if self.driver_version:
            parts.append(f"NVIDIA {self.driver_version}")
        if self.torch_version:
            parts.append(f"PyTorch {self.torch_version}")
        return "  |  ".join(parts)


def _architecture_number(architecture: str) -> int | None:
    """Return 86 for ``sm_86`` (also ``sm_100a``); ``None`` for anything else."""
    if not architecture.startswith("sm_"):
        return None
    digits = "".join(character for character in architecture[3:] if character.isdigit())
    return int(digits) if digits else None


def cuda_architecture_supported(major: int, minor: int, built_architectures: Iterable[str]) -> bool:
    """Return whether a PyTorch build that ships ``built_architectures`` runs on an ``sm_<major><minor>`` GPU.

    NVIDIA compute architectures are backward compatible inside one major version: code built for
    ``sm_80`` or ``sm_86`` runs on an ``sm_89`` GPU (RTX 40-series), which no PyTorch build lists
    by its own name.  Code built for a newer minor version than the GPU does not run.
    """
    for architecture in built_architectures:
        number = _architecture_number(str(architecture))
        if number is None:
            continue
        if number // 10 == major and number % 10 <= minor:
            return True
    return False


def query_nvidia_smi(timeout_seconds: float = 6.0) -> tuple[str, str, int] | None:
    """Return (GPU name, driver version, memory in MB) from the NVIDIA driver, or ``None`` without one."""
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            creationflags=creation_flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return parse_nvidia_smi(completed.stdout)


def parse_nvidia_smi(output: str) -> tuple[str, str, int] | None:
    """Parse the first GPU line of ``nvidia-smi --query-gpu=name,driver_version,memory.total``."""
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or not fields[0]:
            continue
        try:
            memory_mb = int(float(fields[2]))
        except ValueError:
            memory_mb = 0
        return fields[0], fields[1], memory_mb
    return None


def classify(
    *,
    torch_version: str,
    cuda_build: str,
    cuda_available: bool,
    capability: tuple[int, int] | None,
    built_architectures: Iterable[str],
    torch_gpu_name: str,
    torch_gpu_memory_mb: int,
    driver_gpu: tuple[str, str, int] | None,
) -> HardwareInfo:
    """Turn raw PyTorch and driver facts into one :class:`HardwareInfo`."""
    architectures = tuple(str(item) for item in built_architectures)
    driver_name, driver_version, driver_memory_mb = driver_gpu or ("", "", 0)
    common = {
        "gpu_name": torch_gpu_name or driver_name,
        "gpu_memory_mb": torch_gpu_memory_mb or driver_memory_mb,
        "driver_version": driver_version,
        "torch_version": torch_version,
        "cuda_build": cuda_build,
        "supported_architectures": architectures,
    }
    if cuda_available and capability is not None:
        architecture = f"sm_{capability[0]}{capability[1]}"
        if cuda_architecture_supported(capability[0], capability[1], architectures):
            return HardwareInfo(gpu_usable=True, problem=PROBLEM_NONE, gpu_architecture=architecture, **common)
        return HardwareInfo(problem=PROBLEM_ARCHITECTURE, gpu_architecture=architecture, **common)
    if driver_gpu is None:
        return HardwareInfo(problem=PROBLEM_NO_GPU, **common)
    if not cuda_build:
        return HardwareInfo(problem=PROBLEM_CPU_BUILD, **common)
    info = HardwareInfo(problem=PROBLEM_UNUSABLE, **common)
    minimum = info.minimum_driver_branch()
    try:
        installed_branch = int(driver_version.split(".")[0])
    except (ValueError, IndexError):
        return info
    if minimum is not None and installed_branch < minimum:
        return HardwareInfo(problem=PROBLEM_DRIVER, **common)
    return info


def probe_hardware() -> HardwareInfo:
    """Inspect PyTorch and the NVIDIA driver. Imports PyTorch, so call it off the UI process."""
    driver_gpu = query_nvidia_smi()
    try:
        import torch
    except Exception:
        name, driver_version, memory_mb = driver_gpu or ("", "", 0)
        return HardwareInfo(
            problem=PROBLEM_UNKNOWN, gpu_name=name, driver_version=driver_version, gpu_memory_mb=memory_mb
        )
    cuda_available = False
    capability: tuple[int, int] | None = None
    built_architectures: list[str] = []
    gpu_name = ""
    gpu_memory_mb = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            cuda_available = bool(torch.cuda.is_available())
            built_architectures = list(torch.cuda.get_arch_list())
            if cuda_available:
                major, minor = torch.cuda.get_device_capability(0)
                capability = (int(major), int(minor))
                gpu_name = str(torch.cuda.get_device_name(0))
                gpu_memory_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
        except Exception:
            cuda_available = False
            capability = None
    return classify(
        torch_version=str(torch.__version__),
        cuda_build=str(getattr(torch.version, "cuda", None) or ""),
        cuda_available=cuda_available,
        capability=capability,
        built_architectures=built_architectures,
        torch_gpu_name=gpu_name,
        torch_gpu_memory_mb=gpu_memory_mb,
        driver_gpu=driver_gpu,
    )


def describe_hardware(info: HardwareInfo | None, selected_device: str = "auto") -> tuple[str, str]:
    """Return (plain sentence, state) for the Home page; state is ``info``, ``warning`` or ``error``.

    Every sentence returned here has a Japanese entry in ``app/ui/localization.py``.
    """
    if info is None:
        return "Checking this PC for a usable GPU...", "info"
    if info.gpu_usable:
        if selected_device == "cpu":
            return "CPU is selected. A usable GPU is present and would be much faster.", "warning"
        return "GPU ready. Training will use the GPU.", "info"
    if selected_device == "cuda":
        return (
            "GPU is selected, but no usable GPU was found. Training would stop with an error. "
            "Choose Automatic or CPU.",
            "error",
        )
    if info.problem == PROBLEM_NO_GPU:
        return "No NVIDIA GPU was found. Training runs on the CPU, which is much slower.", "warning"
    if info.problem == PROBLEM_CPU_BUILD:
        return (
            "An NVIDIA GPU was found, but the CPU-only version of PyTorch is installed. "
            "Run scripts/setup.ps1 -Backend cuda to use the GPU. Until then training runs on the CPU.",
            "warning",
        )
    if info.problem == PROBLEM_DRIVER:
        if info.minimum_driver_branch() == 580:
            return (
                "An NVIDIA GPU was found, but its driver is too old. Install NVIDIA driver 580 or newer, "
                "then restart the application. Until then training runs on the CPU.",
                "warning",
            )
        return (
            "An NVIDIA GPU was found, but its driver is too old. Install the newest NVIDIA driver, "
            "then restart the application. Until then training runs on the CPU.",
            "warning",
        )
    if info.problem == PROBLEM_ARCHITECTURE:
        return (
            "This GPU is not supported by the installed PyTorch build. Run scripts/setup.ps1 -Backend cuda "
            "again to install the build for this card. Until then training runs on the CPU.",
            "warning",
        )
    if info.problem == PROBLEM_UNUSABLE:
        return (
            "An NVIDIA GPU was found, but PyTorch cannot use it. Install the newest NVIDIA driver, "
            "then restart the application. Until then training runs on the CPU.",
            "warning",
        )
    return "The GPU could not be checked. Automatic uses the GPU when one is usable.", "info"
