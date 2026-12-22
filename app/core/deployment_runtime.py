"""What besides its two files a deployment package depends on: a GPU setting and library versions.

``deployment.json`` may carry a section ``runtime``::

    "runtime": {
        "float32_matmul_precision": "high",
        "library_versions": {"anomalib": "2.9.1", "torch": "2.14.1+cu130", "timm": "1.0.32", ...}
    }

* The precision is the value of ``torch.get_float32_matmul_precision()`` during the parity validation
  of the export.  On a GPU another value gives slightly different scores (0.0003 for a SuperADD
  package, three times the allowed difference), so it is applied while the model runs.
* The versions are those installed when ``model.pt`` was written.  The file refers to classes of these
  libraries.  They are information for the program that opens the package; nothing is refused here.

The section is optional: packages exported before 0.7.1 do not have it and stay valid.  Nothing is
assumed for them.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version

RUNTIME_SECTION = "runtime"
PRECISION_KEY = "float32_matmul_precision"
VERSIONS_KEY = "library_versions"
MATMUL_PRECISIONS = frozenset({"highest", "high", "medium"})
# name in deployment.json -> installed distribution
LIBRARIES = {
    "anomalib": "anomalib",
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "numpy": "numpy",
    "opencv": "opencv-python-headless",
}


def describe_runtime() -> dict[str, object]:
    """Return the section for a package that is exported and validated in this process."""
    import torch

    versions = {}
    for name, distribution in LIBRARIES.items():
        try:
            versions[name] = version(distribution)
        except PackageNotFoundError as error:
            raise ValueError(f"The version of {distribution} is needed for the export but could not be read.") from error
    # The build ("+cu130") is only part of the version torch itself reports in some installations.
    versions["torch"] = str(torch.__version__)
    return {PRECISION_KEY: torch.get_float32_matmul_precision(), VERSIONS_KEY: versions}


def validate_runtime_section(metadata: Mapping[str, object]) -> None:
    """Reject a section that is there but cannot be understood; a missing one is an older package."""
    if RUNTIME_SECTION not in metadata:
        return
    section = metadata[RUNTIME_SECTION]
    if not isinstance(section, Mapping):
        raise ValueError("deployment.json section runtime must be an object.")
    if section.get(PRECISION_KEY) not in MATMUL_PRECISIONS:
        raise ValueError("deployment runtime float32_matmul_precision must be highest, high or medium.")
    versions = section.get(VERSIONS_KEY)
    if not isinstance(versions, Mapping) or not versions:
        raise ValueError("deployment runtime must declare library_versions.")
    if any(not isinstance(name, str) or not isinstance(value, str) or not value.strip() for name, value in versions.items()):
        raise ValueError("deployment runtime library_versions must be texts.")


def declared_precision(metadata: Mapping[str, object]) -> str | None:
    """Return the precision the package was validated with, or ``None`` for an older package."""
    section = metadata.get(RUNTIME_SECTION)
    return str(section[PRECISION_KEY]) if isinstance(section, Mapping) and PRECISION_KEY in section else None


@contextmanager
def matmul_precision(value: str | None) -> Iterator[None]:
    """Run a model with ``value`` and put the setting of the process back; ``None`` changes nothing.

    The setting belongs to the whole process, not to a thread: a program that runs several models at
    the same time should set it once at its start instead.
    """
    if value is None:
        yield
        return
    import torch

    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(before)
