# UI, training and deployment test / release gates

## UI matrix

The first column is **physical monitor size** and may not equal Qt logical size under display scaling. Test both maximized and a restored/resized window, with Windows taskbar visible. Offscreen Qt tests are useful but cannot replace at least one real Windows pass.

| Physical monitor / window | Scale | Languages | Main focus |
| --- | --- | --- | --- |
| 1920×1280 | 100% | EN, JA | Primary target; all eight pages |
| 1920×1280 | 125% | EN, JA | Labels, controls, preview minimum height |
| 1920×1280 | 150% | EN, JA | Small logical work area; accessibility |
| 1920×1080 | 100%, 125% | EN, JA | Header, bottom toolbar, scrolling |
| 1600×900 | 100%, 125% | EN, JA | Fallback responsive layout |
| 1280×800 | 100% | EN, JA | Minimum reasonable window, controls scrollable |
| 2560×1440 | 150% | EN | Scaling and saved splitter restoration |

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

`python -m pytest -q tests/test_main_window.py tests/test_preprocess_images_page.py tests/test_results_page.py tests/test_inference_page.py tests/test_inspection_region_page.py tests/test_ui_localization.py`

Plus new layout matrix tests. During an intentional visual rearrangement, adjust tests that encode the old structure to assert **user behavior**, not obsolete widget ancestry.

### Training and metrics gate

`python -m pytest -q tests/test_dataset_manifest.py tests/test_dataset_validator.py tests/test_training_worker.py tests/test_training_controller.py tests/test_quality_metrics.py tests/test_threshold_calibrator.py tests/test_project_manager.py`

Plus new config-immutability, cancel/crash, grouped-split, rollback and artifact-validation tests.

### Preprocessing/export compatibility gate

`python -m pytest -q tests/test_preprocessing_reference.py tests/test_preprocessing_config.py tests/test_deployment_package.py tests/test_export_service.py tests/test_superadd_two_file_smoke.py tests/test_efficientad_two_file_smoke.py`

Check current test names/markers and whether relevant smoke tests skip. Never equate a skipped real-model test with a pass on the production GPU. Run trainer-vs-inference parity via production repository's opt-in `tests/test_superadd_real_package_parity.py` with an actual exported package and raw image, after compatibility review.

### Entire suite

`python -m pytest -q`

All commands must be executed in an environment satisfying the repository's pinned requirements. Do not auto-upgrade dependencies just to make unrelated tests run.

## Required evidence in each PR

- Scope; source commit; changed modules; category (`UI`, `training`, `contract`, `dependency`).
- Before/after screenshots for touched pages at 1920×1280 100% and 150% (actual Windows), and one smaller client size.
- Test commands + pass/fail/skip counts; note missing GPU, weights, SDK or factory hardware.
- Explicit statement: `Preprocessing contract changed: YES/NO` and `Deployment artifact changed: YES/NO`.
- If training behavior changed, one toy deterministic dataset test showing expected partition/threshold/quality results.
- If export contract changed, record production app version, pretrained package hashes, raw input source and score/map/decision parity evidence.

## Release blocking conditions

Block release if controls are inaccessible at primary screen settings, saved-project data is corrupted, failed run is marked completed, target runtime accepts an unchecked/corrupt model, group leakage is knowingly misrepresented, a previously valid package stops loading without intentional migration, or real hardware performance claims are based only on a synthetic single-model benchmark.
