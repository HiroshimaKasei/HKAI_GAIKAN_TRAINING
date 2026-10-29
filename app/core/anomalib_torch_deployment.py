"""Explicit loader for trusted, locally exported Anomalib Torch artifacts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def load_anomalib_torch_inferencer(
    path: Path,
    *,
    device: str = "cpu",
    trust_newly_created_local_artifact: bool = False,
) -> Any:
    """Load an Anomalib ``model.pt`` without changing process environment.

    PyTorch module artifacts use pickle.  Normal package loads still require
    ``TRUST_REMOTE_CODE=1``; export validation may instead explicitly trust the
    artifact it has just written in its private staging directory.
    """
    trusted_by_environment = os.environ.get("TRUST_REMOTE_CODE", "0").lower() in {"1", "true"}
    if not trust_newly_created_local_artifact and not trusted_by_environment:
        raise ValueError(
            "Loading this model.pt executes PyTorch pickle code. Set TRUST_REMOTE_CODE=1 only for an artifact "
            "exported by this trusted toolchain."
        )

    import torch
    from anomalib.deploy import TorchInferencer

    model_path = path.expanduser().resolve()
    if model_path.suffix.lower() not in {".pt", ".pth"}:
        raise ValueError(f"Unknown PyTorch checkpoint format: {model_path.suffix}")
    resolved_device = TorchInferencer._get_device(device)
    # This call is intentionally restricted by the trust gate above.
    checkpoint = torch.load(model_path, map_location=resolved_device, weights_only=False)  # nosec B614
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Anomalib Torch artifact does not contain a model.")
    model = checkpoint["model"]
    if not isinstance(model, torch.nn.Module):
        raise ValueError("Anomalib Torch artifact model is not a torch.nn.Module.")

    inferencer = TorchInferencer.__new__(TorchInferencer)
    inferencer.device = resolved_device
    inferencer.model = model.eval().to(resolved_device)
    return inferencer
