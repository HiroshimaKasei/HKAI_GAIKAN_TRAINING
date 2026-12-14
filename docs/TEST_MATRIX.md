# UI, training and deployment test / release gates

## UI matrix

The first column is **physical monitor size** and may not equal Qt logical size under display scaling. Test both maximized and a restored/resized window, with Windows taskbar visible. Offscreen Qt tests are useful but cannot replace at least one real Windows pass.

| Physical monitor / window | Scale | Languages | Main focus |
| --- | --- | --- | --- |
| 1920×1080 | 100%, 125% | EN, JA | Primary target since 0.2.0; all eight pages, header toggles, Quick Train panel, bottom toolbar, scrolling |
| 1920×1280 | 100% | EN, JA | All eight pages |
| 1920×1280 | 125% | EN, JA | Labels, controls, preview minimum height |
| 1920×1280 | 150% | EN, JA | Small logical work area; accessibility |
| 1600×900 | 100%, 125% | EN, JA | Fallback responsive layout |
| 1280×800 | 100% | EN, JA | Minimum reasonable window, controls scrollable |
| 2560×1440 | 150% | EN | Scaling and saved splitter restoration |

Run the matrix in Advanced mode (all eight pages) and check Home, Training, Results and Inference in Simple mode. Check both the Dark and the Light theme; `scripts/capture_ui_matrix.py --theme dark|light` captures either.

Test long paths with Japanese characters and spaces, long error strings, no project, sparse/huge dataset, zero NG, finished run, failed run, busy training, cancelled training and missing dependent runtime.

### What counts as a pass

- No top-level form/button/header is visually cut off or inaccessible; no unintentional main-page horizontal scrollbar.
- Intentional table horizontal scrolling is permitted with header and row accessibility.
- Scrolling reveals *all* form fields and actions. `ensureWidgetVisible` or equivalent is supported where applicable.
- Navigation names, tooltips, dynamic warnings and buttons are readable in Japanese and English.
- Image previews keep original aspect ratio; overlay coordinates and source pixels remain unchanged by widget resizing.
- Dialogs stay within the available screen area; no clipped confirmation buttons at 150% scale.
- Main-window normal/maximized transition and splitter persistence do not lose controls.
- The Qt UI thread remains responsive during staged dataset imports and validation.

### Suggested automated test mechanics (adapt, do not copy blindly)

- Add `tests/test_ui_layout_matrix.py` and a `scripts/capture_ui_matrix.py` harness.
- Build synthetic test project data and run in `QT_QPA_PLATFORM=offscreen` for automated checks.
- Exercise each page at logical viewport sizes corresponding to each target. `QT_SCALE_FACTOR` can help emulate scaling, but actual high-DPI Windows metrics must be independently checked.
- Assert scrollbars/reachability, control widget `isVisible()`, nonzero geometry, viewport intersections and `QWidget.grab()` screenshot outputs.
- For a child in a scroll area, first scroll it into view, then check its mapped bounds intersect the viewport. Simply checking a hidden off-screen child `isVisible()` is insufficient.
- Verify `QAbstractScrollArea` geometry and scroll range after calling `QApplication.processEvents()`; avoid brittle hard-coded pixel comparisons across fonts/platforms.
- Generate human-review screenshots in an output folder (not committed binary test artifacts unless intentionally selected).

## Regression test groups

### UI-only gate

`python -m pytest -q tests/test_main_window.py tests/test_preprocess_images_page.py tests/test_results_page.py tests/test_inference_page.py tests/test_inspection_region_page.py tests/test_ui_localization.py tests/test_quick_train.py tests/test_projects_and_hardware.py tests/test_workflow_sections.py tests/test_application_entrypoint.py tests/test_ui_layout_matrix.py`

`tests/test_projects_and_hardware.py` covers the GPU compatibility rule for RTX 20/30/40/50-series and pre-RTX cards against the architecture list of the pinned CUDA 13.0 build, the RTX 40-series regression in `AnomalibService.resolve_device`, hardware classification and its translated sentences, the read-only project list, remembered projects, the Home project rows (open, remove, search, Japanese), and the Run on choice being written to the project.

`tests/test_quick_train.py` covers saved preferences, theme derivation and contrast, the one-click theme/language/mode switches, the presets, the Quick Train flow from folder selection to a frozen launch snapshot, the result verdicts and the PySide6-before-PyTorch import order. During an intentional visual rearrangement, adjust tests that encode the old structure to assert **user behavior**, not obsolete widget ancestry.

### Training and metrics gate

`python -m pytest -q tests/test_dataset_manifest.py tests/test_dataset_validator.py tests/test_training_worker.py tests/test_training_controller.py tests/test_quality_metrics.py tests/test_threshold_calibrator.py tests/test_project_manager.py`

Plus new config-immutability, cancel/crash, grouped-split, rollback and artifact-validation tests.

### Preprocessing/export compatibility gate

`python -m pytest -q tests/test_preprocessing_reference.py tests/test_preprocessing_config.py tests/test_deployment_package.py tests/test_export_service.py tests/test_superadd_two_file_smoke.py tests/test_efficientad_two_file_smoke.py`

Check current test names/markers and whether relevant smoke tests skip. Never equate a skipped real-model test with a pass on the production GPU. Run trainer-vs-inference parity via production repository's opt-in `tests/test_superadd_real_package_parity.py` with an actual exported package and raw image, after compatibility review.

### Entire suite

`python -m pytest -q`

All commands must be executed in an environment satisfying the repository's pinned requirements. Do not auto-upgrade dependencies just to make unrelated tests run.

## Recorded evidence for 0.2.0 (2026-12-14)

Environment: Windows 11, Python 3.11, Anomalib 2.9.1, Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, PySide6 6.7.2, NVIDIA GeForce RTX 5060 (8 GB). UI tests ran on the Qt `offscreen` platform.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 400 passed, 7 skipped (the 7 are the opt-in smoke tests below) |
| Same suite on the unmodified sources with only the Anomalib pin changed, before the work started | 373 passed, 7 skipped, 1 deselected (the test asserting the old pin) |
| `RUN_ANOMALIB_SMOKE=1 TRUST_REMOTE_CODE=1 python -m pytest tests/test_anomalib_smoke.py` | 4 passed: PatchCore, PaDiM, Dinomaly-DINOv2, Dinomaly-DINOv3 train/export/reload parity. Without `TRUST_REMOTE_CODE=1` all four fail at Anomalib's pickle trust gate when reloading the file the test itself exported |
| `RUN_ANOMALIB_SMOKE=1 SUPERADD_EXPORT_RUN=<completed run> python -m pytest tests/test_superadd_two_file_smoke.py tests/test_superadd_anomalib_smoke.py -k "not huge"` | 4 passed, 1 deselected (Huge+ constructor not run) |

Real runs through the application: Quick Train driven through the real main window (offscreen) from two folders of synthetic 256×256 images (60 good, 14 defect) completed SuperADD Small+ in about 40 s and opened Results with 7/7 defects detected and 6/6 good images passed, status `WARNING` because the final test is below the 10/10 minimum. PaDiM completed through the worker in about 49 s. A SuperADD Torch export validated with score error 0.0 and decision match 1.0, and its target report was `BLOCKED_FOR_AIGAIKAN` (see `docs/AIGAIKAN_COMPATIBILITY.md`).

Not verified: a physical Windows display at 125%/150% scaling, light-theme title bars on real windows (title-bar theming is inactive on the offscreen platform), the CPU and CUDA 12.6 builds, EfficientAD/AnomalyDINO/SuperSimpleNet and SuperADD Huge+ on 2.9.1, the PyInstaller build and installer, real factory images, and any production-runtime or four-camera check.

## Recorded evidence for 0.2.1 (2026-12-15)

Same environment as 0.2.0 (RTX 5060, NVIDIA driver 621.47, Torch 2.14.1+cu130). UI tests ran on the Qt `offscreen` platform.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 424 passed, 7 skipped (the opt-in smoke tests; not rerun for 0.2.1) |
| UI gate in `AGENTS.md` section 8 | 121 passed |
| `python scripts/verify_installation.py --require-cuda` | `CUDA GPU OK: NVIDIA GeForce RTX 5060 (sm_120)` |
| `python -m app.workers.hardware_probe` | GPU usable, architectures `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120` |

Real runs through the main window (offscreen, real worker, 60 good / 14 defect synthetic images, Quick check preset): with **Run on = CPU** the worker logged `Using cpu device` and completed in about 32 s; with **Automatic** it logged `Using gpu device` and completed in about 43 s; both gave 7/7 defects and 6/6 good. The start-up hardware check took about 4 s in its own process. The Home page was reviewed as screenshots at 1920×1009 and 1280×800, dark and light, English and Japanese.

Not verified: any RTX 30- or 40-series card, any GTX card, a CPU-only PC, an NVIDIA driver older than 580 (the too-old-driver message is covered by unit tests only), `scripts/setup.ps1` end to end with the new `auto` default (its new functions were run on this PC; no environment was reinstalled), and the items listed for 0.2.0.

## Required evidence in each PR

- Scope; source commit; changed modules; category (`UI`, `training`, `contract`, `dependency`).
- Before/after screenshots for touched pages at 1920×1280 100% and 150% (actual Windows), and one smaller client size.
- Test commands + pass/fail/skip counts; note missing GPU, weights, SDK or factory hardware.
- Explicit statement: `Preprocessing contract changed: YES/NO` and `Deployment artifact changed: YES/NO`.
- If training behavior changed, one toy deterministic dataset test showing expected partition/threshold/quality results.
- If export contract changed, record production app version, pretrained package hashes, raw input source and score/map/decision parity evidence.

## Release blocking conditions

Block release if controls are inaccessible at primary screen settings, saved-project data is corrupted, failed run is marked completed, target runtime accepts an unchecked/corrupt model, group leakage is knowingly misrepresented, a previously valid package stops loading without intentional migration, or real hardware performance claims are based only on a synthetic single-model benchmark.
