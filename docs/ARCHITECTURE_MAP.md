# Architecture and current workflow — reviewed 2026-10-29, updated 2026-12-16 for 0.4.0 (AIGAIKAN Trainer)

Repository: `stefanoKS/aigaikan_training` main commit `2d714dbaec28aac21b509f49a301366f52ce780d`. This guide reflects a static GitHub source review, not a live hardware run.

## Boundaries

- `app/__init__.py` + `app/runtime_libraries.py`: preload the newest installed MSVC C++ runtime before Qt or PyTorch is imported (PySide6 6.7.2 bundles an older `msvcp140.dll` than PyTorch 2.14 accepts).
- `app/launcher.py`: what the shortcut starts (`pythonw -m app.launcher`). Shows the loading page, runs the update check on a thread, restarts itself after an update or hands over to `scripts/setup.ps1 -UpdatePackages` when the pinned packages changed, then calls `app.main.main(application, loading)`. Imports neither torch nor anomalib. One instance at a time (`QLockFile`).
- `app/core/updater.py`: fast-forward-only self-update from the fixed repository (`check_and_update` → `UpdateResult` with a code such as `UP_TO_DATE`, `UPDATED`, `OFFLINE`, `LOCAL_CHANGES`, `DIVERGED`, `WRONG_REMOTE`, `DISABLED`), requirement fingerprint and install state (`.aigaikan/install_state.json`). Pure Python + `git`; no Qt.
- `app/core/environment.py`: whether the application runs from its own finished `.venv`, and whether to ask about moving a PC from the Conda environment of versions up to 0.7.2. Pure Python; no Qt.
- `app/ui/loading_page.py`: frameless loading page with the four start-up steps and a failure view.
- `scripts/setup.ps1` (installer and package updater), `scripts/run.ps1` (starter; also creates a missing desktop shortcut), `scripts/create_shortcut.ps1` (`-IfMissing` leaves a working shortcut alone), `scripts/common.ps1` (shared: locate the application's Python and Git, quiet native calls); `Install / Start / Create ... Shortcut` `.bat` files in the repository root call them.
- `app/main.py`: Qt startup (`create_application`), saved UI preferences (language, theme, mode) and remembered projects, theme and title-bar styling, maximized main window, start of the hardware check. Runs with or without the launcher.
- `app/ui/styles.py`: dark style sheet (source of truth), derived light style sheet, palettes, `apply_theme`. `app/ui/window_chrome.py`: Windows title-bar theme for the main window and dialogs.
- `app/ui/localization.py`: English/Japanese translation tables and the runtime translator.
- `app/ui/main_window.py`: page navigation, project state, signals, UI orchestration (~1,823 lines at review); reduce orchestration coupling incrementally.
- `app/ui/pages/`: Home (Quick Train panel + projects), Dataset, Inspection Region, Preprocess Images, Training Configuration, Training, Results, Image Explorer, Compare Models, Inference (indices 0-9 in that order). Simple mode shows Home, Training, Results, Image Explorer, Compare Models and Inference; switching modes never changes page indices.
- `app/core/result_charts.py`: pure functions behind the graphs (`outcome_counts`, `score_histogram` with the threshold on a bin edge, `roc_points`, `area_under_curve`, `nice_ticks`). `app/ui/charts.py`: QPainter chart widgets (`ScoreHistogramChart`, `RocChart`, `BarComparisonChart`, `OutcomeTiles`) that take their colours from `theme_colors`.
- `app/ui/pages/dataset_page.py`: Dataset page. `FOLDER_TABS` describes the six folder tabs; `FolderTabButton` paints a tab; `DatasetPage` shows one folder card and the image explorer of the shown tab, or the Check view. `MainWindow._refresh_dataset_page` writes the folder facts, `_refresh_dataset_images` lists the folders through `_run_quietly("dataset_images", ...)` with `image_explorer.collect_folder_images` when the page is on screen, and `_apply_validation_report` / `_validate_dataset` deliver the check result and the split.
- `app/core/image_explorer.py`: read-only image list for the explorer (`collect_project_images`, `collect_folder_images` for the Dataset tabs, `read_manifest_roles`, `attach_run`, `filter_images`, `count_images`). `app/ui/pages/explorer_page.py`: list model with background thumbnail decoding, filters, preview with original / heat map / overlay / mask views.
- `app/core/model_comparison.py`: the models offered for comparison and `configure_for_model`, run summaries read from run folders (`list_project_runs`, `ComparedRun`), `same_data_basis`. `app/ui/pages/compare_page.py`: model check-list, queue controls, charts and run table.
- `app/core/training_presets.py`: the Quick Train presets (Standard, High accuracy, Quick check) and their mapping onto `TrainingConfig`.
- `app/core/project_library.py`: read-only `ProjectSummary` list for Home, built from the projects folder plus remembered project folders. It parses `project.json` directly and never calls `ProjectManager.load_project`, which would rewrite the file.
- `app/core/hardware.py`: `cuda_architecture_supported` (the one GPU compatibility rule, shared by the training service, the installation check and the UI), `HardwareInfo`, `classify`, `describe_hardware`. `app/workers/hardware_probe.py`: prints one `HardwareInfo` JSON line; `MainWindow.start_hardware_probe` runs it in a `QProcess` so the window never initialises CUDA itself.
- `app/ui/theme_icons.py`: painted sun/moon symbols for the theme button. `app/ui/elided_label.py`: single-line label that elides and shows the full text as a tooltip.
- `app/core/settings_manager.py`: application paths plus `UiPreferences` persistence (`%LOCALAPPDATA%\AnomalibTrainer\ui_preferences.json`) and the remembered project folders (`recent_projects.json` beside it).
- `app/core/project_manager.py`: project persistence/dataset imports/run directories.
- `app/core/dataset_manifest.py` and `dataset_validator.py`: deterministic splits, source provenance, validation and leakage checks.
- `app/core/preprocessing_pipeline.py`, `app/models/*preprocessing*`, `app/core/inspection_region.py`: production-relevant image preparation.
- `app/core/training_controller.py`: QProcess JSON-lines protocol for isolated worker.
- `app/workers/training_worker.py`: actual training, threshold calibration, final test and results.
- `app/services/anomalib_service.py`: Anomalib models, datamodules, engine.
- `app/core/model_registry.py`: validated/experimental/export statuses per model.
- `app/core/quality_metrics.py`: image-level final-test metrics and acceptance status.
- `app/services/export_service.py`, `app/core/deployment_package.py`: verified portable deployment contracts. `app/core/deployment_runtime.py`: the GPU precision setting and library versions a package brings along.
- `app/core/inference_benchmark.py`: single-model benchmarking; not a four-camera trigger-system benchmark.

## Documentation

- `README.md` (Japanese, the GitHub front page) and `README.en.md` (English) are the source of the user documentation and are kept identical in structure.
- `scripts/build_manual.py` turns both into `docs/manual.html`: one page with a language switch (Japanese first), a table of contents, light/dark display, pictures that enlarge on click and a print layout. `--single-file` writes one file with the pictures inside. It uses `markdown-it-py` and nothing from `app/`.
- `docs/images/ja`, `docs/images/en`: the screenshots used by both.

## Quick Train workflow (Simple mode, default)

1. On Home the user selects a good-image folder and optionally a defect-image folder; each folder is counted in the background.
2. **Start Training** creates a project named after the folder when none is open, stores the folders by reference (`ok_train`, `ng_test`), applies the selected preset and the **Run on** choice (`TrainingConfig.device`), saves the configuration and calls the same `_start_training` path as the Training page.
3. Validation, split freezing and snapshot preparation run in the background; a dataset error stops the start and is shown with the offending file name.
4. The Training page shows progress; on completion the Results page opens with a plain-language verdict that is mirrored on Home.

Quick Train adds no second training path: from step 2 onward it is the workflow below.

## Project management on Home

`MainWindow._refresh_project_summary` shows the open project (from memory, so an unsaved status is current) in the **Current Project** card and rebuilds the **Projects** list from `list_projects(default_root, remembered paths)`. Opening a project moves it to the front of the remembered list and emits `recent_projects_changed`, which `app/main.py` persists. A remembered folder that no longer holds a readable `project.json` is listed as missing and can be removed from the list; no project file is ever deleted or modified by the list.

## Start-up

`shortcut → pythonw -m app.launcher → LoadingPage → updater.check_and_update (thread) → [restart on UPDATED | setup.ps1 -UpdatePackages when requirements changed] → app.main.main(application, loading) → MainWindow → loading.finish()`. Every non-update outcome continues to the installed version. `python -m app.main` skips the launcher steps.

## Collecting images

- **Camera page:** `CameraPage` owns a `CameraWorker` (QThread). The page sends wishes (`search`, `open`, `set_format`, `set_setting`, `capture`, `restore`) and gets signals back; a picture for the screen is made on the camera's thread and only one is under way at a time. A capture takes the next arriving picture, `_SaveTask` writes it on a pool thread, then `picture_saved` lets `MainWindow._camera_image_changed` update the project's folder and count (`project.json` is written when it gets quiet). `camera.json` in the project keeps the settings of the newest picture.
- **Live check:** `MainWindow._start_live_check` refuses while anything else uses the model, then `LiveCheckController` starts `app.workers.live_check_worker` with the displayed run and a shared memory for one picture and its heat map. The camera thread offers every picture (`CameraWorker.set_checker` → `take`); an accepted one goes to the page (`taken_for_check`), which keeps it and calls `ask(number)`. The worker judges it with `RunFrameJudge` and answers with one JSON line; `judged` → `CameraPage.show_judgement` draws picture, verdict and heat map together. The worker ends when its input ends, so it cannot outlive the window.
- **Defect masks:** `MainWindow._open_mask_editor` opens `MaskEditorDialog` for the NG images of the project with a `MaskStore`; each saved mask calls `_mask_was_painted`, which gives the project its mask folder. `_refresh_location_result` runs `evaluate_location` in the background whenever `ResultsPage.predictions_changed` or a mask changes; it reads the stored `continuous_anomaly_map` files and the run's inspection region, no model.

## Looking at results

- **Graphs tab (Results):** `ResultsPage._refresh_graphs` feeds the displayed predictions and threshold (run or selected threshold revision) to `result_charts` and the chart widgets. Nothing is recomputed by a model.
- **Check Images (Results):** `ResultViewer` in `app/ui/result_viewer.py`, ordered and counted by `app/core/result_viewer.py`. `ResultsPage._refresh_viewer` passes the displayed predictions; `MainWindow._start_viewer_test` checks training state and the run's inspection region, then starts `viewer_test_controller` (a second `InferenceController`, worker `app.workers.inference_worker`) and feeds `prediction_emitted` / `completed` / `failed` / `running_changed` back to the viewer. Home **Test New Images** calls `_show_results_for_new_images`.
- **Speed Test (Results):** `MainWindow._start_speed_test` refuses while anything else uses the model, then `SpeedTestController` starts `app.workers.speed_test_worker`. The worker loads the run through the inference worker's own route on one reference image, checks that `judge_frame` gives the same score, warms up, runs `measure_back_to_back` and `measure_at_target_rate`, and writes `benchmarks/speed_test_<time>.json` in one step at the end. `ResultsPage._refresh_speed_test` shows the newest one. The industrial benchmark (`app/core/inference_benchmark.py`) uses the same `judge_frame` with phase timing.
- **Image Explorer:** `MainWindow._refresh_explorer` collects the project's image folders and the displayed run's `dataset_manifest.json` roles and predictions in the background, then `ExplorerPage.set_images`. Ground truth is the folder role; use and outcome come from the run.
- **Compare Models:** `MainWindow._refresh_compare_page` lists the project's completed runs in the background. `_start_model_comparison` queues models; each is trained through `_start_training` with `configure_for_model(project.training, model)`, the next one starts from `_training_completed` / `_training_failed`, cancel ends the queue, and `_finish_model_comparison` restores the saved training configuration. `_use_compared_run` validates a run against the project and stores `ProjectConfig.selected_run`, which `_load_latest_results` and `_load_default_inference_run` prefer over the newest run.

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
