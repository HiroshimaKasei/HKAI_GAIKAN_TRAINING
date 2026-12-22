"""A run trained on a GPU must open on a PC without one, through the real Anomalib Engine.

No GPU is needed: the checkpoint is written with the device marks a GPU leaves in it, and PyTorch is
told that no GPU is present.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pytest

from app.models.training_config import DeviceMode, TrainingConfig
from app.services.anomalib_service import AnomalibService

torch = pytest.importorskip("torch")
pytest.importorskip("anomalib.engine")

SAVED_WEIGHT = 3.5


class _NotAllowlisted:
    """Any class of our own: safe loading must refuse it."""


def _tiny_model():
    """Return the smallest real AnomalibModule: its prediction is its only weight."""
    from anomalib import LearningType
    from anomalib.models.components import AnomalibModule

    class TinyModel(AnomalibModule):
        def __init__(self) -> None:
            super().__init__(pre_processor=False, post_processor=False, evaluator=False, visualizer=False)
            self.weight = torch.nn.Parameter(torch.zeros(1))

        @property
        def trainer_arguments(self) -> dict[str, object]:
            return {}

        @property
        def learning_type(self) -> LearningType:
            return LearningType.ONE_CLASS

        def predict_step(self, *_args: object) -> object:
            return self.weight.detach().clone()

    return TinyModel()


def _write_gpu_checkpoint(path: Path, monkeypatch: pytest.MonkeyPatch, **extra: object) -> None:
    """Write a Lightning checkpoint whose tensors are marked as saved from the first GPU."""
    import lightning

    with monkeypatch.context() as patch:
        patch.setattr(torch.serialization, "location_tag", lambda _storage: "cuda:0")
        torch.save(
            {
                "state_dict": {"weight": torch.tensor([SAVED_WEIGHT])},
                "pytorch-lightning_version": lightning.__version__,
                "epoch": 0,
                "global_step": 0,
                **extra,
            },
            path,
        )


def _predict(checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    from torch.utils.data import DataLoader

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = _tiny_model()
    service = AnomalibService()
    monkeypatch.setattr(service, "_create_model", lambda *_args: model)
    components = service.create_inference_components(
        TrainingConfig(model_name="padim", device=DeviceMode.AUTO),
        tmp_path / "inference",
    )
    assert components["device"] == "cpu"
    return components["engine"].predict(
        model=components["model"],
        dataloaders=DataLoader([0]),
        return_predictions=True,
        ckpt_path=checkpoint,
    )


def test_gpu_checkpoint_is_restored_without_a_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "model.ckpt"
    _write_gpu_checkpoint(checkpoint, monkeypatch)

    (prediction,) = _predict(checkpoint, tmp_path, monkeypatch)

    assert prediction.device.type == "cpu"
    assert prediction.item() == SAVED_WEIGHT


def test_loading_on_the_cpu_still_refuses_unsafe_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / "model.ckpt"
    _write_gpu_checkpoint(checkpoint, monkeypatch, unexpected=_NotAllowlisted())

    with pytest.raises(pickle.UnpicklingError, match="[Ww]eights.only"):
        _predict(checkpoint, tmp_path, monkeypatch)
