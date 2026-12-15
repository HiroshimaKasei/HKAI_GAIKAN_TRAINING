# Incremental implementation plan (avoid a giant rewrite)

**Primary objective:** a stable, readable, easy-to-use training application on a **1920×1080** Windows display (and 1920×1280) at 100/125/150% scaling, without changing the current model/deployment semantics. Use small PRs. Do not touch `stefanoKS/aigaikan` in these phases.

**Delivered outside this PR sequence in 0.2.0 (2026-12-14):** Anomalib 2.9.1 / PyTorch 2.14.1 upgrade of the trainer, Quick Train panel and presets, Simple/Advanced mode, Dark/Light theme, one-click EN/日本語, saved UI preferences, result verdict line, labeled-threshold margin, and the result-selection fix. **Delivered in 0.2.1 (2026-12-15):** redesigned project management on Home (current-project card, persistent project list), sun/moon theme button, Run on choice with start-up hardware check, GPU compatibility rule fix for RTX 40-series, `setup.ps1` backend detection and driver check. See `CHANGELOG.md`. Remaining items below still apply; additionally open are the production-runtime re-validation for the upgraded trainer, moving model export off the UI thread, and theming the inspection-region canvas.

**Delivered in 0.3.0 (2026-12-15):** rename to AIGAIKAN Trainer, one-click installer with shortcut, loading page and fast-forward-only automatic update at start, Results Graphs tab, Image Explorer page, Compare Models page with a training queue and Use This Model (`ProjectConfig.selected_run`). No preprocessing, threshold, split or export change.

## PR 0 — Baseline and UI evidence (no behavior change)

- Verify source commit and pinned dependencies; run existing test suite; report skips.
- Add a screenshot/layout inspection harness covering every page (ten since 0.3.0), both languages, target screen/work area and restored window.
- Save before screenshots and record actual clipping/accessibility defects by page and widget.
- Establish golden-vector preprocessing and exported-package regressions as baseline.
- **Gate:** no unintended behavior change; reproducible baseline and documented unsupported CI/hardware checks.

## PR 1 — Fix clipping and DPI without changing workflows

- `app/ui/main_window.py`: review `_create_page_scroll_area` so Preprocess page is not trapped in an inaccessible non-scrolling outer region. Retain intentional settings scrolling, but guarantee focus/keyboard scroll access and available preview minimum.
- `app/ui/pages/preprocess_images_page.py`: replace fragile vertical sizing with responsive `QSplitter` or split-panel layout; avoid `QSizePolicy.Ignored` squeezing the canvas to unusable dimensions; preserve ROI editor, live previews, profile save, zoom and pixel-inspection behavior.
- `app/ui/pages/inspection_region_page.py`: move excess actions to responsive toolbar/grid; preserve source-point interactions and transformations.
- `app/ui/pages/config_page.py`: wrap long forms, adjust field growth, prevent combo minimum width from squeezing labels; support long Japanese strings.
- `app/ui/pages/results_page.py` and `inference_page.py`: make button bars responsive and section content scrollable; let results table scroll horizontally, not the entire window.
- `app/ui/styles.py`: review QSS min-height/padding under scaling; do not globally shrink fonts to conceal clipping.
- **Gate:** all UI matrix cases pass or explicit physical Windows pending; before/after screenshots; core training/preprocessing/export test suite unchanged.

## PR 2 — Improve usability and information hierarchy

- Preserve navigation page IDs/settings serialization while building guided sections or tabs.
- Dataset page: explicit role description, source preview, counts and grouped warnings; status when valid for training but not sufficient for defect verification.
- Model page: beginner fields and collapsible Advanced options; display model registry support labels and target-export status clearly.
- Training page: frozen-config summary, preflight checklist, stage timeline, terminal state and failure details. No false ETA.
- Results page: summary cards (counts/confusion/NG escapes/false reject), evidence status and filterable gallery; advanced metrics in secondary tab.
- Inference page: separate single-image/folder inference, threshold preview, and benchmark, preserving semantics/signals.
- Add navigation `Continue`/`Back` actions based on project state, but don't silently prevent expert direct navigation.
- **Gate:** existing paths/signals and existing project loading remain compatible, keyboard accessible, UI matrix passes.

## PR 3 — Training correctness P0 (separate from UI overhaul)

- `training_worker.py`: fix GPU peak-memory function; make progress stage events honest.
- `training_controller.py`: explicit QProcess lifecycle machine; one terminal event; graceful cancel handling; process-start/crash/nonzero tests.
- `main_window.py::_save_training_config`: candidate-copy validation, atomic apply and correct retraining invalidation for **all** training-affecting fields, not just special SuperADD settings.
- `main_window.py::_training_completed`: never fabricate success if `results.json` is invalid; incomplete run remains diagnosable and unexportable.
- `project_manager.py::import_dataset_folder`: backup/swap/rollback and cancellable background import; only commit project path after successful copy.
- Worker launch freezes immutable run input snapshot to avoid editing project while running.
- **Gate:** failure/cancellation/import rollback tests and entire existing suite; regression artifacts match where unchanged.

## PR 4 — Better dataset and evaluation evidence

- Optional metadata CSV/manifest import for product, lot, capture session, camera, trigger, timestamps; sample `aigaikan` D207 saved image folders.
- Deterministic group-aware splits and leakage warnings. Keep backwards compatibility for simple folder-only datasets, displaying reduced confidence in split independence.
- Metrics: per-camera/per-defect labels when available, independent group counts, uncertainty estimates, reliable evidence statuses. No automated promotion to production qualified from 10/10 default test images.
- Improve threshold preview, but preserve the rule that repeated test-set tuning invalidates its qualification role.
- **Gate:** synthetic adjacent-frame leakage tests, group-level and score-semantic tests; explicit behavior diff in release note.

## PR 5 — Target deployment verification (not Anomalib migration yet)

- Add `AIGAIKAN target` compatibility report to export workflow. Collect package metadata, algorithm, runtime versions, SHA-256, input/ROI/normalization/threshold contract.
- State that current AIGaikan explicitly supports the SuperADD package route; EfficientAD trainer parity is not the same as AIGaikan runtime support.
- Invoke or document the opt-in cross-repo package parity test on actual reference package/raw frames. Keep invalid packages fail closed.
- Add real trigger-driven benchmark **requirements**, but do not label trainer's single-model benchmark as whole-line 4-camera proof.
- **Gate:** signed or recorded target-runtime test evidence, no legacy package regression.

## PR 6 — Separately scoped Anomalib 2.7 compatibility research

Only begin once PRs 1–5 have a stable baseline. Create another environment, verify dependency compatibility/weights/checkpoint formats, adapters, training and export parity. Do not migrate the production inference runtime by editing `requirements/base.txt` alone.

## Suggested code ownership extraction

Instead of rewriting `MainWindow`, progressively create:

- `app/ui/widgets/responsive_form.py`, `image_compare_view.py`, `status_panel.py`, `advanced_section.py`
- `app/ui/presenters/dataset_presenter.py`, `training_presenter.py`, `results_presenter.py`
- `app/core/training_preflight.py`, `run_state.py`, `dataset_grouping.py`
- `app/core/dataset_import_controller.py` (background/cancel/rollback)

Use these as conceptual names, not a mandate to introduce unnecessary abstraction. Favor small measurable functions and existing domain models. Keep all existing tests and objectName hooks stable until migrated deliberately.
