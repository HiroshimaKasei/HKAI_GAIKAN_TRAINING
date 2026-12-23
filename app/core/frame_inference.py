"""Judge one camera frame in memory, with the computation of the inference worker and no files.

The inference worker lets Lightning run the model on images saved to a temporary folder, which is
right for folders of images but useless for timing one frame.  This module does the same steps
directly: frozen preprocessing plan, the model's own transform, the network, its normalization and
the decision score.  :class:`RunFrameJudge` loads the model through the worker's own route, keeps
the score that route gives for one reference image, and refuses to be used when the direct
computation does not reproduce it.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image

from app.core.decision_score import DecisionScore, require_matching_score_semantic, resolve_decision_score
from app.core.inference_timing import timed_call, timed_model_call
from app.core.preprocessing_pipeline import PreprocessingPipeline
from app.models.preprocessing_config import LEGACY_PREPROCESSING_CONTRACT_VERSION

# The direct computation must give the worker's score.  Batch size and device rounding leave
# differences far below this; preprocessing or normalizing twice does not.
SCORE_TOLERANCE_ABSOLUTE = 1e-3
SCORE_TOLERANCE_RELATIVE = 1e-2


@dataclass(frozen=True, slots=True)
class FrameJudgement:
    """The decision score of one frame; the timings are filled only when they were asked for."""

    score: DecisionScore
    tile_count: int
    rectified_size: tuple[int, int]
    model_input_size: tuple[int, int]
    preprocessing: dict[str, object] = field(default_factory=dict)
    host_tensor_ms: float | None = None
    host_to_device_ms: float | None = None
    transform_ms: float | None = None
    model_forward_ms: float | None = None
    postprocess_ms: float | None = None
    decision_ms: float | None = None
    # Postprocessed anomaly map of the inspected area, only when it was asked for.
    anomaly_map: np.ndarray | None = None


def read_rgb(path: Path) -> np.ndarray:
    """Decode an image file the way a camera frame arrives: uint8, RGB."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _value(output: Any, name: str) -> Any:
    return output.get(name) if isinstance(output, dict) else getattr(output, name, None)


def _scalar(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numel") and value.numel() != 1:
        raise ValueError("A frame must give exactly one image score.")
    result = float(value.item() if hasattr(value, "item") else value)
    if not isfinite(result):
        raise ValueError("The model returned an image score that is not a number.")
    return result


def _transform(model: Any, batch: Any) -> Any:
    """Apply the transform Lightning applies before each prediction batch."""
    processor = getattr(model, "pre_processor", None)
    if processor is None:
        return batch
    transform = getattr(processor, "transform", processor)
    return transform(batch) if callable(transform) else batch


def _inference_mode() -> Any:
    try:
        import torch
    except Exception:  # noqa: BLE001 - only test doubles run without PyTorch
        return nullcontext()
    return torch.inference_mode()


def judge_frame(
    model: Any,
    pipeline: PreprocessingPipeline,
    image_rgb: np.ndarray,
    device: str,
    *,
    measure_phases: bool = False,
    with_map: bool = False,
) -> FrameJudgement:
    """Return the decision score of one uint8 RGB frame.

    ``model.model`` is the network alone.  Calling ``model(...)`` instead would run Anomalib's
    preprocessing and normalization a second time.  With ``measure_phases`` the GPU is
    synchronized between the steps so that each one can be timed; leave it off to measure the
    whole frame, because the extra synchronization costs time itself.
    """
    import torch

    def run(call: Callable[[], Any], on_device: bool = True) -> tuple[Any, float | None]:
        if not measure_phases:
            return call(), None
        return timed_model_call(call, device) if on_device else timed_call(call)

    prepared, rectified, preprocessing = pipeline.prepare_array_with_timing(image_rgb)
    plan = pipeline.plan
    with _inference_mode():
        host, host_tensor_ms = run(
            lambda: torch.from_numpy(np.stack([tile.image_rgb for tile in prepared]))
            .permute(0, 3, 1, 2)
            .contiguous()
            .float()
            .div_(255),
            on_device=False,
        )
        batch, host_to_device_ms = run(lambda: host.to(device)) if device != "cpu" else (host, None)
        batch, transform_ms = run(lambda: _transform(model, batch))
        raw, model_forward_ms = run(lambda: model.model(batch))
        post_processor = getattr(model, "post_processor", None)
        output, postprocess_ms = run(lambda: post_processor(raw) if post_processor is not None else raw)

        def decide() -> tuple[DecisionScore, np.ndarray | None]:
            single = len(prepared) == 1
            reconstructed = None
            score_needs_map = plan.tiled or plan.preprocessing_contract_version == LEGACY_PREPROCESSING_CONTRACT_VERSION
            if score_needs_map or with_map:
                maps = _value(output, "anomaly_map")
                reconstructed = pipeline.reconstruct_anomaly_maps(maps[index] for index in range(len(prepared)))
            decision = resolve_decision_score(
                plan,
                postprocessed_image_score=_scalar(_value(output, "pred_score")) if single else None,
                raw_image_score=_scalar(_value(raw, "pred_score")) if single else None,
                reconstructed_map=reconstructed if score_needs_map else None,
                preprocessing_pipeline=pipeline,
            )
            return decision, reconstructed.anomaly_map if with_map and reconstructed is not None else None

        # Reading the score waits for the GPU, so a frame is only finished when its decision is known.
        (score, anomaly_map), decision_ms = run(decide, on_device=False)
    return FrameJudgement(
        score=score,
        tile_count=len(prepared),
        rectified_size=(rectified.shape[1], rectified.shape[0]),
        model_input_size=(prepared[0].image_rgb.shape[1], prepared[0].image_rgb.shape[0]),
        preprocessing=preprocessing,
        host_tensor_ms=host_tensor_ms,
        host_to_device_ms=host_to_device_ms,
        transform_ms=transform_ms,
        model_forward_ms=model_forward_ms,
        postprocess_ms=postprocess_ms,
        decision_ms=decision_ms,
        anomaly_map=anomaly_map,
    )


def scores_agree(reference: float, direct: float) -> bool:
    """Return whether the direct computation reproduced the worker's score."""
    return abs(reference - direct) <= max(SCORE_TOLERANCE_ABSOLUTE, SCORE_TOLERANCE_RELATIVE * abs(reference))


class RunFrameJudge:
    """The model of one completed run, resident in memory and ready to judge frames."""

    def __init__(
        self,
        *,
        model: Any,
        pipeline: PreprocessingPipeline,
        threshold: float,
        threshold_semantic: str,
        device: str,
        model_title: str,
        reference_score: float | None = None,
        direct_score: float | None = None,
    ) -> None:
        self.model = model
        self.pipeline = pipeline
        self.threshold = threshold
        self.threshold_semantic = threshold_semantic
        self.device = device
        self.model_title = model_title
        self.reference_score = reference_score
        self.direct_score = direct_score

    @classmethod
    def load(cls, run_directory: Path, reference_image: Path) -> "RunFrameJudge":
        """Load a completed run as the inference worker does and check the direct computation."""
        from app.core.run_artifacts import (
            read_canonical_checkpoint,
            read_persisted_threshold,
            read_persisted_threshold_metadata,
            read_verified_inspection_region,
            read_verified_preprocessing_plan,
        )
        from app.models.training_config import TrainingConfig
        from app.services.anomalib_service import AnomalibService
        from app.services.threshold_revision_service import ThresholdRevisionService

        run_directory = run_directory.expanduser().resolve()
        config = TrainingConfig.from_dict(json.loads((run_directory / "config.json").read_text(encoding="utf-8")))
        checkpoint_path = read_canonical_checkpoint(run_directory).path
        plan = read_verified_preprocessing_plan(run_directory)
        if plan is None:
            raise ValueError("This run was made by an old version. Train the model again.")
        pipeline = PreprocessingPipeline(read_verified_inspection_region(run_directory), plan)
        revision = ThresholdRevisionService.read_active_revision(run_directory)
        if revision is not None:
            threshold = revision.image_operating_point.threshold
            semantic = revision.image_operating_point.score_semantic
        else:
            threshold = read_persisted_threshold(run_directory)
            semantic = str(read_persisted_threshold_metadata(run_directory).get("score_semantic", ""))

        with TemporaryDirectory(prefix="aigaikan-frame-judge-") as temporary:
            workspace = Path(temporary)
            components = AnomalibService().create_inference_components(config, workspace, plan)
            model = components["model"]
            reference_score = _worker_score(components, model, pipeline, checkpoint_path, reference_image, workspace)
        device = "cuda" if components["device"] == "gpu" else "cpu"
        model.to(device)
        model.eval()
        judge = cls(
            model=model,
            pipeline=pipeline,
            threshold=threshold,
            threshold_semantic=semantic,
            device=device,
            model_title=components["definition"].display_name,
            reference_score=reference_score,
        )
        judge.direct_score = judge.judge(read_rgb(reference_image)).score.value
        if not scores_agree(reference_score, judge.direct_score):
            raise RuntimeError(
                "Judging a single picture directly does not reproduce the model's result "
                f"({judge.direct_score:.6g} instead of {reference_score:.6g}), so it is not used."
            )
        return judge

    def judge(self, image_rgb: np.ndarray, with_map: bool = False) -> FrameJudgement:
        """Judge one frame; the score is compared with the threshold the run really uses."""
        judgement = judge_frame(self.model, self.pipeline, image_rgb, self.device, with_map=with_map)
        require_matching_score_semantic(judgement.score, self.threshold_semantic)
        return judgement

    def is_ng(self, judgement: FrameJudgement) -> bool:
        """Apply the decision rule of the inference worker (``DECISION_COMPARATOR``)."""
        return judgement.score.value >= self.threshold


def _worker_score(
    components: dict[str, Any],
    model: Any,
    pipeline: PreprocessingPipeline,
    checkpoint_path: Path,
    image_path: Path,
    workspace: Path,
) -> float:
    """Return the score the inference worker's route gives; this also loads the checkpoint into ``model``."""
    from anomalib.data import PredictDataset
    from torch.utils.data import DataLoader

    from app.core.prediction_adapter import PreprocessedPredictionAccumulator, explicitly_postprocessed_predict

    source = image_path.resolve()
    prepared_directory = workspace / "prepared"
    prepared_directory.mkdir()
    sources, tiles = {}, {}
    for prepared in pipeline.prepare_path(source):
        staged = (prepared_directory / f"reference_tile{prepared.tile.index:02d}.png").resolve()
        Image.fromarray(prepared.image_rgb, "RGB").save(staged)
        sources[staged], tiles[staged] = source, prepared.tile
    dataset = PredictDataset(prepared_directory)
    output = explicitly_postprocessed_predict(
        components["engine"],
        model,
        dataloaders=DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn),
        return_predictions=True,
        ckpt_path=checkpoint_path,
    )
    predictions = list(PreprocessedPredictionAccumulator(sources, tiles, pipeline).add_batch(output))
    if len(predictions) != 1:
        raise RuntimeError("The model gave no result for the reference image.")
    return float(predictions[0].score)
