# Architecture and current workflow — reviewed 2026-10-29, updated 2026-12-14 for 0.2.0

Repository: `stefanoKS/aigaikan_training` main commit `2d714dbaec28aac21b509f49a301366f52ce780d`. This guide reflects a static GitHub source review, not a live hardware run.

## Boundaries

- `app/__init__.py` + `app/runtime_libraries.py`: preload the newest installed MSVC C++ runtime before Qt or PyTorch is imported (PySide6 6.7.2 bundles an older `msvcp140.dll` than PyTorch 2.14 accepts).
- `app/main.py`: Qt startup, saved UI preferences (language, theme, mode), theme and title-bar styling, maximized main window.
- `app/ui/styles.py`: dark style sheet (source of truth), derived light style sheet, palettes, `apply_theme`. `app/ui/window_chrome.py`: Windows title-bar theme for the main window and dialogs.
- `app/ui/localization.py`: English/Japanese translation tables and the runtime translator.
- `app/ui/main_window.py`: page navigation, project state, signals, UI orchestration (~1,823 lines at review); reduce orchestration coupling incrementally.
- `app/ui/pages/`: Home (Quick Train panel + projects), Dataset, Inspection Region, Preprocess Images, Training Configuration, Training, Results, Inference. Simple mode shows only Home, Training, Results and Inference; page indices never change.
- `app/core/training_presets.py`: the Quick Train presets (Standard, High accuracy, Quick check) and their mapping onto `TrainingConfig`.
- `app/core/settings_manager.py`: application paths plus `UiPreferences` persistence (`%LOCALAPPDATA%\AnomalibTrainer\ui_preferences.json`).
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

## Quick Train workflow (Simple mode, default)

1. On Home the user selects a good-image folder and optionally a defect-image folder; each folder is counted in the background.
2. **Start Training** creates a project named after the folder when none is open, stores the folders by reference (`ok_train`, `ng_test`), applies the selected preset, saves the configuration and calls the same `_start_training` path as the Training page.
3. Validation, split freezing and snapshot preparation run in the background; a dataset error stops the start and is shown with the offending file name.
4. The Training page shows progress; on completion the Results page opens with a plain-language verdict that is mirrored on Home.

Quick Train adds no second training path: from step 2 onward it is the workflow below.

## Actual workflow

1. User creates/opens project and assigns image folders; imports can currently run on UI thread.
2. Dataset validator checks folder/image conditions; preprocessing ROI/profile are configured and serialized.
3. `build_effective_split` makes training/held-out calibration/final-test partitions with deterministic seed and byte-content duplicate detection.
4. `training_worker` writes split, calibration, final-test manifests, preprocessing plan and staged dataset snapshot/cache.
5. `AnomalibService.create_components` creates model+Folder datamodule and Engine; fitted models run `Engine.fit`, evaluation-only models skip fitting.
6. Canonical checkpoint is resolved; predictions from held-out calibration images select application decision threshold (a labeled threshold is centred in the empty score gap below it); final test is not supposed to participate.
7. Independent final-test predictions generate masks/maps, scores, quality report and result artifacts.
8. User reviews results and, for eligible algorithms, exports two-file `model.pt` + `deployment.json`; parity validation is required. The Results page lists a run for the open project only when the run's inspection-region hash and the `project_policy_sha256` in its `run_manifest.json` match the project.

The code's eight stage labels are not currently an accurate ordered record of every actual stage; progress can skip from 3/8 to 6/8. Fix the progress protocol without pretending model-internal work is a fixed number of batches.

## Important current distinctions

- `Final-Test Acceptance Policy PASS` checks configured sample minima (default 10 OK/10 NG), zero NG escapes, and false-reject count/rate. That is a **development acceptance check**, not a statistical factory qualification.
- Training registry has Torch export validated for SuperADD and EfficientAD; the checked `aigaikan` inference `InferenceBackend` only enables the package path for SuperADD today.
- Eight common preprocessing/decision files had identical Git blob IDs in both repositories when reviewed. The deployment-package and SuperADD runtime modules differ intentionally in some runtime checks.

## Suggested layering (incremental)

`Qt page/view -> presenter/controller -> domain service -> immutable config/result -> filesystem/model API`.

Avoid a huge rewrite: first extract dataset import, training-config validation, preflight, and result presentation responsibilities from `MainWindow`. Keep existing PySide signal signatures and persisted project format unless a migration test covers changes.
