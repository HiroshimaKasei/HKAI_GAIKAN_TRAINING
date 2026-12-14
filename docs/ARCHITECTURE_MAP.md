# Architecture and current workflow — reviewed 2026-10-29

Repository: `stefanoKS/aigaikan_training` main commit `2d714dbaec28aac21b509f49a301366f52ce780d`. This guide reflects a static GitHub source review, not a live hardware run.

## Boundaries

- `app/main.py`: Qt startup, styling, maximized main window.
- `app/ui/main_window.py`: page navigation, project state, signals, UI orchestration (~1,823 lines at review); reduce orchestration coupling incrementally.
- `app/ui/pages/`: Home, Dataset, Inspection Region, Preprocess Images, Training Configuration, Training, Results, Inference.
- `app/core/project_manager.py`: project persistence/dataset imports/run directories.
- `app/core/dataset_manifest.py` and `dataset_validator.py`: deterministic splits, source provenance, validation and leakage checks.
- `app/core/preprocessing_pipeline.py`, `app/models/*preprocessing*`, `app/core/inspection_region.py`: production-relevant image preparation.
- `app/core/training_controller.py`: QProcess JSON-lines protocol for isolated worker.
- `app/workers/training_worker.py`: actual training, threshold calibration, final test and results.
- `app/services/anomalib_service.py`: Anomalib models, datamodules, engine.
- `app/core/model_registry.py`: validated/experimental/export statuses per model.
- `app/core/quality_metrics.py`: image-level final-test metrics and acceptance status.
- `app/services/export_service.py`, `app/core/deployment_package.py`: verified portable deployment contracts.
- `app/core/inference_benchmark.py`: single-model benchmarking; not a four-camera trigger-system benchmark.

## Actual workflow

1. User creates/opens project and assigns image folders; imports can currently run on UI thread.
2. Dataset validator checks folder/image conditions; preprocessing ROI/profile are configured and serialized.
3. `build_effective_split` makes training/held-out calibration/final-test partitions with deterministic seed and byte-content duplicate detection.
4. `training_worker` writes split, calibration, final-test manifests, preprocessing plan and staged dataset snapshot/cache.
5. `AnomalibService.create_components` creates model+Folder datamodule and Engine; fitted models run `Engine.fit`, evaluation-only models skip fitting.
6. Canonical checkpoint is resolved; predictions from held-out calibration images select application decision threshold; final test is not supposed to participate.
7. Independent final-test predictions generate masks/maps, scores, quality report and result artifacts.
8. User reviews results and, for eligible algorithms, exports two-file `model.pt` + `deployment.json`; parity validation is required.

The code's eight stage labels are not currently an accurate ordered record of every actual stage; progress can skip from 3/8 to 6/8. Fix the progress protocol without pretending model-internal work is a fixed number of batches.

## Important current distinctions

- `Final-Test Acceptance Policy PASS` checks configured sample minima (default 10 OK/10 NG), zero NG escapes, and false-reject count/rate. That is a **development acceptance check**, not a statistical factory qualification.
- Training registry has Torch export validated for SuperADD and EfficientAD; the checked `aigaikan` inference `InferenceBackend` only enables the package path for SuperADD today.
- Eight common preprocessing/decision files had identical Git blob IDs in both repositories when reviewed. The deployment-package and SuperADD runtime modules differ intentionally in some runtime checks.

## Suggested layering (incremental)

`Qt page/view -> presenter/controller -> domain service -> immutable config/result -> filesystem/model API`.

Avoid a huge rewrite: first extract dataset import, training-config validation, preflight, and result presentation responsibilities from `MainWindow`. Keep existing PySide signal signatures and persisted project format unless a migration test covers changes.
