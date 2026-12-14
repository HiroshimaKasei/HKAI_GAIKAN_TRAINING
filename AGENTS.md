# AGENTS.md — AIGaikan Training

> Instructions for Codex and other coding agents working in **stefanoKS/aigaikan_training**. Read this file **before** editing. Apply it together with the linked design and safety documents. This is a proposed file; it has not yet been committed to the repository.

## 1. Product and scope

AIGaikan Training is a Windows 11 / PySide6 desktop application for industrial anomaly-detection model development with Anomalib. The separate `stefanoKS/aigaikan` application operates four hardware-triggered cameras and runs production inference. This repository is **not** the camera/PLC runtime.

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
- **No unrelated Anomalib/Torch/PySide version upgrade** in layout and correctness PRs. Baseline since 0.2.0 is `anomalib==2.9.1`, `torch==2.14.1`, `torchvision==0.29.1`, `PySide6==6.7.2` (see `requirements/`). The production `aigaikan` runtime is still reviewed at Anomalib 2.6.0 / Torch 2.7.x, so exports from this trainer are `BLOCKED_FOR_AIGAIKAN` until that runtime is upgraded and re-validated; never loosen `app/core/target_compatibility.py` to hide this. Treat any further Anomalib/Torch upgrade as a separate gated change.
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
- Every visible string needs a Japanese entry in `app/ui/localization.py`. Simple mode hides pages and groups; it must never change project data or training behaviour.
- UI preferences (language, theme, mode) and the remembered project list are read and written only by `app/main.py` through `SettingsManager`; `MainWindow` defaults to English/Dark/Simple with no remembered projects so tests stay isolated. `app/main.py` also starts the hardware check (`MainWindow.start_hardware_probe`); tests pass a `HardwareInfo` to `set_hardware_info` instead.
- Listing projects (`app/core/project_library.py`) must stay read-only: never call `ProjectManager.load_project` to build the list, because loading rewrites `project.json`.
- Decide GPU usability with `app/core/hardware.cuda_architecture_supported`, never by looking for the exact `sm_XY` name in `torch.cuda.get_arch_list()` (RTX 40-series cards report `sm_89`, which no build lists).

## 6. Training-specific rules

- Maintain distinct **training**, **calibration**, and **final-test** split roles with manifests, SHA-256 hashes and source provenance.
- Extend split grouping by capture/lot/session/trigger when available; byte-identical hashes alone do not detect adjacent-frame leakage.
- Preserve canonical Anomalib checkpoint semantics and run-local preprocessing snapshots. Export only validated models; no blanket export-enable on model registry entries.
- Report GPU memory and timings as measured or explicitly `NOT MEASURED`. Do not infer true batch-one latency from total batch duration.
- Surface lack of genuine NG evidence, small final-test sample counts, and uncertainty. Do not present ten defect images and zero escapes as statistical proof of reliability.

## 7. Protected interfaces

`app/core/preprocessing_pipeline.py`, `app/models/preprocessing_config.py`, `app/models/image_preprocessing.py`, `app/core/inspection_region.py`, `app/core/decision_score.py`, `app/core/prediction_contract.py`, `app/core/threshold_contract.py`, `app/core/deployment_package.py`, `app/core/superadd_deployment.py` are deployment-sensitive. Eight preprocessing/decision modules were identical at reviewed commits; treat any edit as cross-repository contract work. See `docs/AIGAIKAN_COMPATIBILITY.md`.

## 8. Minimum checks

- Unit regression: `python -m pytest -q` (on a properly installed compatible environment).
- UI: `python -m pytest -q tests/test_main_window.py tests/test_preprocess_images_page.py tests/test_inference_page.py tests/test_results_page.py tests/test_quick_train.py tests/test_projects_and_hardware.py tests/test_ui_localization.py tests/test_ui_layout_matrix.py`.
- Training safety: `python -m pytest -q tests/test_dataset_manifest.py tests/test_training_worker.py tests/test_quality_metrics.py tests/test_training_controller.py tests/test_threshold_calibrator.py`.
- Deployment: `python -m pytest -q tests/test_deployment_package.py tests/test_export_service.py tests/test_preprocessing_reference.py`.
- Real Anomalib / GPU / cross-repo hardware checks are separately gated; skipped smoke tests do not prove production readiness.

## 9. Definition of done

A change is done when the relevant tests pass, UI layouts have been checked at the required resolutions/scales (or explicitly marked as pending actual Windows validation), existing saved projects remain loadable, there is no unreviewed deployment contract change, and the change report honestly identifies every untested hardware assumption.
