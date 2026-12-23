# AGENTS.md — AIGAIKAN Trainer

> Instructions for Codex and other coding agents working in **stefanoKS/aigaikan_training**. Read this file **before** editing. Apply it together with the linked design and safety documents. This is a proposed file; it has not yet been committed to the repository.

## 1. Product and scope

AIGAIKAN Trainer (repository `HiroshimaKasei/HKAI_GAIKAN_TRAINING`, originally `stefanoKS/aigaikan_training`) is a Windows 11 / PySide6 desktop application for industrial anomaly-detection model development with Anomalib. The separate `stefanoKS/aigaikan` application operates four hardware-triggered cameras and runs production inference. This repository is **not** the camera/PLC runtime. Its Camera page only collects training images.

Primary goals: understandable operator/engineer workflow, reproducible model development, valid independent evaluation, and trustworthy portable deployment artifacts. Target UI **1920×1080 physical desktop** (primary) and 1920×1280, including Windows display scaling. The default experience is **Simple mode**: the Home page Quick Train panel must stay sufficient to train a model from one folder of good images. The 120 FPS camera specification is a capture capability, **not** a verified continuous inference requirement. Never assert throughput without hardware evidence.

## 2. Mandatory reading order

1. `docs/ARCHITECTURE_MAP.md`
2. `docs/UI_UX_GUIDELINES.md` for GUI changes
3. `docs/TRAINING_CORRECTNESS.md` for data/model/evaluation changes
4. `docs/AIGAIKAN_COMPATIBILITY.md` for preprocessing/export/model changes
5. `docs/TEST_MATRIX.md` before requesting review or merging
6. `docs/IMPLEMENTATION_PLAN.md` for planned work packages

## 3. Non-negotiable invariants

- **No silent behavior changes** to datasets, image pixels, ROI transforms, model tensors, anomaly score semantics, thresholds, or export content as part of a UI-only change.
- **No use of final-test data** for fitting, hyperparameter search, model selection or threshold calibration. Treat repeated selection on the final test as leakage; add a new untouched final test when development choices use the old test.
- **Preserve source data**. Copy/import/migration must be staged, verified and rollback-safe; never remove the only valid dataset if staging or commit fails.
- **Make run states truthful**. `Completed` requires complete, readable, internally consistent artifacts. A terminated/failed worker must never be shown as completed.
- **Production compatibility is explicit**: training success != export parity != production application compatibility != factory qualification.
- **Fail closed** for invalid model artifacts or missing runtime dependencies. No mock inference result can be labeled production validated.
- **Backwards compatibility**: existing projects, serialized configurations, runs and valid Anomalib 2.6 SuperADD packages must remain usable. Implement migrations with tests, not ad hoc JSON rewrites.
- **Source of truth**: `deployment.json` + `model.pt` for existing verified packages. Do not substitute independent inference resize/normalize defaults.
- **Do not change `stefanoKS/aigaikan` without explicit task scope**. Changes to a shared contract require coordinated tests, but the first implementation phases should stay inside this training repository.
- **No unrelated Anomalib/Torch/PySide version upgrade** in layout and correctness PRs. Baseline since 0.2.0 is `anomalib==2.9.1`, `torch==2.14.1`, `torchvision==0.29.1`, `PySide6==6.7.2` (see `requirements/`), since 0.7.2 also `timm==1.0.32`: every library in `deployment_runtime.LIBRARIES` must have a fixed version, because `model.pt` refers to its classes. The production `aigaikan` runtime is still reviewed at Anomalib 2.6.0 / Torch 2.7.x, so exports from this trainer are `BLOCKED_FOR_AIGAIKAN` until that runtime is upgraded and re-validated; never loosen `app/core/target_compatibility.py` to hide this. Treat any further Anomalib/Torch upgrade as a separate gated change.
- **No dangerous checkpoint loads** from untrusted sources. Treat Torch `.pt`/`.ckpt` files as executable untrusted artifacts unless validated and trusted.

## 4. Agent work discipline

1. Read changed modules, existing tests and user-facing behavior before implementation.
2. Write a brief change plan and note the risk class: `UI-only`, `training-behavior`, `deployment-contract`, `dependency`, or `cross-repo`.
3. Keep changes reviewable and limited to one coherent concern. Preserve object names/signals and persistent keys unless migration is deliberately included.
4. Add regression tests **before or alongside** the change. For a UI bug, add a layout/accessibility test. For an algorithm bug, add exact expected-input/output test(s).
5. Run relevant tests and report exact commands, pass/fail/skip counts. Never claim tests ran if they were not executed.
6. Report changed files, behavior changes, compatibility concerns, and hardware checks still pending.

## 5. UI-specific rules

- Support 1920×1080 (primary) and 1920×1280 at **100%, 125%, and 150%** Windows display scale; also cover 1600×900 and 1280×800 as degraded/minimum window test cases. Use the available client area, not just physical desktop size.
- No visible controls may be silently clipped. Scrolling is allowed if obvious and operable; essential actions must be reachable. For a scrollable panel, test scroll-to-control rather than asserting all descendants are simultaneously visible.
- Prefer `QVBoxLayout`, `QGridLayout`, `QFormLayout`, `QSplitter` and `QScrollArea` with explicit size policies and minimums. Avoid fixed window dimensions and hard-coded screen positions.
- Do not use `QSizePolicy.Ignored` as a universal clipping workaround. Do not disable **all** scrollbars on a page that may become taller than its viewport.
- Allow English/Japanese text expansion, long file paths, high DPI, keyboard navigation, focus indication, and validation messages. Use eliding text + tooltip for long paths; wrap explanatory text.
- For heavyweight result sets, prefer model/view widgets or paginated tables over repopulating huge `QTableWidget` instances synchronously.
- Do not block the Qt main thread on folder copying, image hashing, large validation, model loading, or prediction.
- Every colour comes from the dark style sheet in `app/ui/styles.py`; the light theme is derived from it through `_LIGHT_BY_DARK`. Add a mapping for any new colour and keep `tests/test_quick_train.py` contrast checks passing. Do not hard-code colours in widgets.
- The look follows the HKAI AIKENSA trainer (neutral greys, blue-grey accent, Segoe UI / Yu Gothic UI, rounded cards) but the application stays Qt Widgets: do not add a web view or a second UI technology without an explicit task. Reuse the `Card`, `CardTitle`, `CardText`, `TagLabel`, `StatTile` and `CheckBanner` styles for new panels.
- The Dataset page (`app/ui/pages/dataset_page.py`) only displays: `MainWindow` keeps writing the folder facts through `role_widgets`, then calls `update_folder_summaries`, `set_folder_images`, `set_validation_summary` and `set_effective_split`. A check result is cleared when another project is opened.
- Every visible string needs a Japanese entry in `app/ui/localization.py`. Simple mode hides pages and groups; it must never change project data or training behaviour.
- UI preferences (language, theme, mode) and the remembered project list are read and written only by `app/main.py` through `SettingsManager`; `MainWindow` defaults to English/Dark/Simple with no remembered projects so tests stay isolated. `app/main.py` also starts the hardware check (`MainWindow.start_hardware_probe`); tests pass a `HardwareInfo` to `set_hardware_info` instead.
- Listing projects (`app/core/project_library.py`) must stay read-only: never call `ProjectManager.load_project` to build the list, because loading rewrites `project.json`.
- Charts are painted by the widgets in `app/ui/charts.py` from numbers computed in `app/core/result_charts.py`; do not add a charting library. Good is `series_good`, NG is `series_ng` from `theme_colors`; chart text uses text colours, never a series colour; an unmeasured value is shown as "Not measured", never as zero; every chart has an empty-state sentence.
- **Check Images** on the Results page (`app/ui/result_viewer.py`) only displays: `ResultsPage` gives it the displayed run's predictions, and `MainWindow` runs the model for it through its own `viewer_test_controller` (an `InferenceController`, so the Inference page is never disturbed) and hands each result to `add_tested_prediction`. Images tested afterwards have no ground truth: never show right or wrong for them. A test is refused while training runs and for a run whose inspection region no longer matches the project; `_launch_training` stops a running test.
- **Camera** page: everything that touches a camera runs on the thread of `app/camera/worker.py`; `app/camera/base.py` is the interface, `imaging_source.py` (IC4) and `directshow.py` (generic, `comtypes`) the two kinds. Connecting must never change a camera: its present values stay until the operator changes one, and a script that tries things on a real camera saves `serialize()` first and puts it back, also when it is stopped early. The camera is held only while the page is on screen. Only `app/main.py` calls `MainWindow.enable_cameras()`; tests use a simulated `Camera` and must never open one of the PC. Pictures are saved as they arrive (PNG, full size, written beside the folder and moved in), never resized or corrected.
- **Live check** (Camera page): `app/core/live_check.py` (controller, shared memory, heat map colours), `app/workers/live_check_worker.py` (the model, in its own process), `CameraPage` displays. A verdict may only appear on the picture it was given for: the page keeps that picture and calls `ask(number)`, and ordinary pictures are not shown meanwhile. The model is loaded through `RunFrameJudge.load` with a picture of the camera, which refuses when the score differs from the normal inference route. Only pictures of the size the run was trained with are judged; never resize them. Nothing is stored or counted: this is not the inspection program. It counts as using the model (`_launch_training`, speed test and image tests exclude it).
- **Defect masks** (`app/core/mask_store.py`, `app/ui/mask_editor.py`): white on black in the size of the picture, named `<image>_mask.png`; exactly one mask per picture; an imported mask is copied to `mask_backups` before it is changed. `matching_masks` is the only place that decides which mask belongs to which image. Anomalib gets masks only when every NG image of a group has one (`_complete_masks_only`): it stops training otherwise, and an empty stand-in would say "no defect". `app/core/mask_evaluation.py` only describes the final test; never use it to choose a threshold or a model setting.
- **Speed Test** (Results page): the rules and the clock are in `app/core/speed_test.py` (no torch, tested with an artificial clock), one frame is judged by `app/core/frame_inference.judge_frame`, the worker is `app/workers/speed_test_worker.py`, the tab `app/ui/speed_test_panel.py` only displays. Time only a computation that reproduces the score of the normal inference route (`RunFrameJudge.load` checks this and refuses otherwise); call `model.model(...)`, never `model(...)`, which preprocesses and normalizes a second time. Never call a rate steady when one image was late or skipped, and never recommend a rate that was just shown not to hold. Nothing else may use the model during the test (`_speed_test_problem`, `SPEED_TEST_RUNNING`).
- Pages that list or decode images or read run folders (Dataset, Image Explorer, Compare Models) get their data through `MainWindow._run_quietly` or their own worker pool. Never read thumbnails, manifests or `results.json` files of many runs on the Qt main thread.
- Decide GPU usability with `app/core/hardware.cuda_architecture_supported`, never by looking for the exact `sm_XY` name in `torch.cuda.get_arch_list()` (RTX 40-series cards report `sm_89`, which no build lists).

## 6. Training-specific rules

- The **Compare Models** queue (`MainWindow._start_model_comparison`) must only change the model identity (`app/core/model_comparison.configure_for_model`) and must restore the project's own training configuration when it ends. Compared numbers come from each run's final test; keep the on-page notice that a model chosen this way must be confirmed on new images.
- `ProjectConfig.selected_run` (set by **Use This Model**) names the run shown on Results and used for inference and export. It is cleared when a new run completes and is honoured only when the run still matches the project's inspection region and preprocessing policy.

- Maintain distinct **training**, **calibration**, and **final-test** split roles with manifests, SHA-256 hashes and source provenance.
- Extend split grouping by capture/lot/session/trigger when available; byte-identical hashes alone do not detect adjacent-frame leakage.
- Preserve canonical Anomalib checkpoint semantics and run-local preprocessing snapshots. Export only validated models; no blanket export-enable on model registry entries.
- Report GPU memory and timings as measured or explicitly `NOT MEASURED`. Do not infer true batch-one latency from total batch duration.
- Surface lack of genuine NG evidence, small final-test sample counts, and uncertainty. Do not present ten defect images and zero escapes as statistical proof of reliability.

## 7. Protected interfaces

`app/core/preprocessing_pipeline.py`, `app/models/preprocessing_config.py`, `app/models/image_preprocessing.py`, `app/core/inspection_region.py`, `app/core/decision_score.py`, `app/core/prediction_contract.py`, `app/core/threshold_contract.py`, `app/core/deployment_package.py`, `app/core/deployment_runtime.py`, `app/core/superadd_deployment.py` are deployment-sensitive. Eight preprocessing/decision modules were identical at reviewed commits; treat any edit as cross-repository contract work. See `docs/AIGAIKAN_COMPATIBILITY.md`.

## 7a. Installation, launcher and self-update

- The shortcut runs `pythonw -m app.launcher`; `app/main.py` stays directly runnable (`python -m app.main`) without update or loading page.
- `app/core/updater.py` may only `git fetch` and `git merge --ff-only`. Never add reset, stash, clean, checkout of files, force or rebase: an operator's PC must never lose files to an update. Every outcome that is not an update must still start the installed version.
- The update source is fixed in `EXPECTED_REPOSITORIES`; do not make it configurable from a project or a settings file.
- `app/launcher.py` and `app/ui/loading_page.py` must not import torch or anomalib: the loading page has to appear before the heavy imports.
- The heavy imports must not run on the Qt main thread either: `app.main.main` calls `_import_in_background("app.ui.main_window")` first, so the loading page keeps animating and Windows does not mark it "not responding". Do not add a slow import or other blocking work between showing the loading page and `showMaximized`; modules imported there must not create widgets, pixmaps or other GUI objects at import time (`tests/test_updater_and_launcher.py` watches a UI timer during the real import).
- Persistent identifiers stay as they are: settings folder `%LOCALAPPDATA%\AnomalibTrainer`, projects folder `Documents\AnomalibProjects`, `.aigaikan/` (install state, ignored by Git). Renaming any of them needs a migration with tests.
- The application is installed in `.venv` in the application folder (since 0.8.0; no Conda). `scripts/setup.ps1` marks an unfinished one with `.venv\aigaikan_unfinished`; only a finished one may be started (`app/core/environment.py`, `Resolve-TrainerPython` in `scripts/common.ps1`). A PC that still runs from the Conda environment of an earlier version must keep starting: the launcher only asks (`should_ask_to_move`, again after a week), and nothing deletes that environment. `setup.ps1` must keep accepting the arguments older launchers pass (`-UpdatePackages -PythonPath -WaitForProcessId -StartAfter`).
- Three paths create the desktop shortcut and all go through `scripts/create_shortcut.ps1`: the installer (always writes it and verifies it), `Create AIGAIKAN Trainer Shortcut.bat` (always writes it) and `scripts/run.ps1` at every start (`-IfMissing`: only when missing or broken). A shortcut problem may warn but must never stop an installation or a start.
- PowerShell scripts must run on Windows PowerShell 5.1 (no `&&`, `?:`, `??`; native stderr handled through `Invoke-NativeQuiet` in `scripts/common.ps1`). `.bat` files use CRLF.

## 7b. Documentation in two languages

- `README.md` is the Japanese front page (what GitHub shows); `README.en.md` is the same page in English. Change both in the same commit, block for block: same headings, tables, lists, pictures and identical code blocks (`tests/test_documentation.py` compares them). Names of buttons, pages and tabs in the Japanese page are the strings of `app/ui/localization.py`, word for word.
- `docs/manual.html` is generated from the two pages by `scripts/build_manual.py`; never edit it by hand. Run `python scripts/build_manual.py` after changing either README or `APP_VERSION` (the manual shows the version) and commit the result.
- Pictures are real screenshots of the application, one set per language in `docs/images/ja` and `docs/images/en`, taken from a demo project with synthetic images. A picture must not show a customer's part, a user name or a private folder path.
- Text between `<!-- manual:skip -->` and `<!-- /manual:skip -->` appears on GitHub only (the language links). The manual page must work without internet access: no external script, style sheet or font.

## 8. Minimum checks

- Unit regression: `python -m pytest -q` (on a properly installed compatible environment).
- UI: `python -m pytest -q tests/test_main_window.py tests/test_preprocess_images_page.py tests/test_inference_page.py tests/test_results_page.py tests/test_quick_train.py tests/test_projects_and_hardware.py tests/test_ui_localization.py tests/test_ui_layout_matrix.py tests/test_result_graphs.py tests/test_image_explorer.py tests/test_model_comparison.py tests/test_dataset_page.py tests/test_result_viewer.py tests/test_speed_test.py tests/test_camera.py tests/test_live_check.py tests/test_masks.py`.
- Documentation: `python -m pytest -q tests/test_documentation.py` after editing a README, a picture or `scripts/build_manual.py`.
- Installer / launcher / update: `python -m pytest -q tests/test_updater_and_launcher.py tests/test_application_entrypoint.py`; after editing a `.ps1` file also run the installer once for real (`scripts\setup.ps1 -AssumeYes -NoShortcut` in a scratch clone, which gets its own `.venv`).
- Training safety: `python -m pytest -q tests/test_dataset_manifest.py tests/test_training_worker.py tests/test_quality_metrics.py tests/test_training_controller.py tests/test_threshold_calibrator.py`.
- Deployment: `python -m pytest -q tests/test_deployment_package.py tests/test_export_service.py tests/test_preprocessing_reference.py`.
- Real Anomalib / GPU / cross-repo hardware checks are separately gated; skipped smoke tests do not prove production readiness.

## 9. Definition of done

A change is done when the relevant tests pass, UI layouts have been checked at the required resolutions/scales (or explicitly marked as pending actual Windows validation), existing saved projects remain loadable, there is no unreviewed deployment contract change, and the change report honestly identifies every untested hardware assumption.
