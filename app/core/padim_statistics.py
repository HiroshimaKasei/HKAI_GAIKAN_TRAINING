"""PaDiM's statistics with the memory a camera picture allows.

PaDiM keeps one 100 x 100 matrix per place of the picture and inverts all of them at the end of the
training.  Anomalib does that in one call, and PyTorch's deterministic mode, which training uses so
that runs can be repeated, needs about sixteen times the size of the matrices for it: 16 GB for
pictures of 768 x 512.  Done in portions it needs a fraction, and every number is the same, bit for
bit (``tests/test_checkpoint_on_cpu.py`` compares both).
"""

from __future__ import annotations

from types import MethodType
from typing import Any

PORTION = 1024  # places per portion


def fit_in_portions(self: Any, embedding: Any) -> list[Any]:
    """Do what ``MultiVariateGaussian.forward`` of Anomalib 2.9.1 does, a portion of the places at a time."""
    import torch

    device = embedding.device
    batch, channel, height, width = embedding.size()
    places = height * width
    vectors = embedding.view(batch, channel, places)
    self.mean = torch.mean(vectors, dim=0)
    identity = torch.eye(channel).to(device)
    inverse = torch.empty((places, channel, channel), dtype=torch.float32, device=device)
    for start in range(0, places, PORTION):
        size = min(PORTION, places - start)
        covariance = torch.zeros(size=(channel, channel, size), device=device)
        for offset in range(size):
            covariance[:, :, offset] = self._cov(vectors[:, :, start + offset], rowvar=False) + 0.01 * identity
        inverse[start : start + size] = torch.linalg.inv(covariance.permute(2, 0, 1) + 1e-5 * identity)
    self.inv_covariance = inverse
    return [self.mean, self.inv_covariance]


def save_memory(padim: Any) -> Any:
    """Let a PaDiM model of Anomalib use :func:`fit_in_portions`; other objects are left alone."""
    gaussian = getattr(getattr(padim, "model", None), "gaussian", None)
    if gaussian is not None and callable(getattr(gaussian, "_cov", None)):
        gaussian.forward = MethodType(fit_in_portions, gaussian)
    return padim
