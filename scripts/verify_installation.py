"""Verify local installation prerequisites."""

from __future__ import annotations

import importlib
import platform
import sys
import warnings
from argparse import ArgumentParser
from pathlib import Path
from threading import Thread


# Run from the repository root (python scripts/verify_installation.py) or as a module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Importing the application package first loads a current Visual C++ runtime before Qt.
from app.core.hardware import cuda_architecture_supported, describe_hardware, probe_hardware  # noqa: E402
from app.services.anomalib_service import REQUIRED_ANOMALIB_VERSION  # noqa: E402


def check_import(name: str) -> None:
    module = importlib.import_module(name)
    print(f"{name}: {getattr(module, '__version__', 'ok')}")


def _report_cameras() -> None:
    """Say which kinds of cameras can be used; a missing one never stops the installation."""
    from app.camera import directshow, imaging_source

    def search() -> None:
        for title, module in (("Imaging Source cameras", imaging_source), ("Generic cameras", directshow)):
            try:
                print(f"{title}: ready, {len(module.list_cameras())} connected")
            except Exception as error:  # noqa: BLE001 - only the Camera page needs it
                print(f"{title}: not available. {error}")

    # Like the application, on a thread of its own: Qt has set up the main thread in another way.
    thread = Thread(target=search)
    thread.start()
    thread.join(timeout=60)


def _verify_cuda_support() -> None:
    """Confirm the installed PyTorch build includes the active GPU architecture."""
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if not torch.cuda.is_available():
            reason, _state = describe_hardware(probe_hardware())
            raise SystemExit(f"CUDA was requested, but PyTorch cannot access an NVIDIA GPU. {reason}")
        major, minor = torch.cuda.get_device_capability(0)
        architecture = f"sm_{major}{minor}"
        supported_architectures = torch.cuda.get_arch_list()
        if not cuda_architecture_supported(int(major), int(minor), supported_architectures):
            raise SystemExit(
                f"PyTorch {torch.__version__} does not support {architecture}. "
                f"Supported architectures: {', '.join(supported_architectures)}"
            )
        print(f"CUDA GPU OK: {torch.cuda.get_device_name(0)} ({architecture})")


def main(require_cuda: bool = False) -> int:
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Python 3.11 is required.")
    print(f"Python: {platform.python_version()}")
    for module_name in ("PySide6", "torch", "torchvision", "anomalib"):
        check_import(module_name)
    import anomalib
    from anomalib.models import Dinomaly, Padim, Patchcore, SuperADD

    if anomalib.__version__ != REQUIRED_ANOMALIB_VERSION:
        raise SystemExit(f"Anomalib {REQUIRED_ANOMALIB_VERSION} is required; found {anomalib.__version__}.")
    print(
        f"Available models: {Patchcore.__name__}, {Padim.__name__}, {Dinomaly.__name__}, {SuperADD.__name__}"
    )
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    app.quit()
    target = Path.home() / "Documents" / "AnomalibProjects"
    target.mkdir(parents=True, exist_ok=True)
    print(f"Project directory OK: {target}")
    _report_cameras()
    if require_cuda:
        _verify_cuda_support()
    return 0


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    arguments = parser.parse_args()
    raise SystemExit(main(require_cuda=arguments.require_cuda))
