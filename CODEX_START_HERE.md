# Codex instructions — staged implementation

> **Status, 2026-12-15 (0.3.0, AIGAIKAN Trainer).** The prompts below are the original staged plan and are kept for reference. Since they were written the trainer was upgraded to Anomalib 2.9.1 / PyTorch 2.14.1, the primary layout target became 1920×1080, and the Home page gained the Quick Train panel with Simple/Advanced, theme-symbol and EN/日本語 header switches, 0.2.1 added the persistent project list, the Run on (Automatic / GPU / CPU) choice and the corrected GPU compatibility rule, and 0.3.0 renamed the application to AIGAIKAN Trainer and added the one-click installer, the self-updating shortcut with a loading page, the Results Graphs tab and the Image Explorer and Compare Models pages (ten pages in total; the prompts still say eight). Read `AGENTS.md`, `CHANGELOG.md` and `docs/ARCHITECTURE_MAP.md` for the current state before reusing a prompt; version numbers and the 1920×1280 priority inside the prompts are historical.

These prompts were designed for Codex to run **inside `stefanoKS/aigaikan_training`** (now `HiroshimaKasei/HKAI_GAIKAN_TRAINING`). Add the accompanying `AGENTS.md` and `docs/*.md` first. Each prompt is a separate reviewable change; do not submit all phases in one patch. No commits have been made by this document bundle.

## First prompt: baseline, high-DPI UI clipping and safe layout

```text
Read AGENTS.md, docs/ARCHITECTURE_MAP.md, docs/UI_UX_GUIDELINES.md,
docs/TEST_MATRIX.md, docs/IMPLEMENTATION_PLAN.md, and all affected Qt pages.

Task: implement PR 0 and PR 1 from docs/IMPLEMENTATION_PLAN.md
in stefanoKS/aigaikan_training. Prioritize 1920x1280 physical Windows
screen at 100%, 125%, and 150% scaling and English/Japanese languages.
The available Qt logical viewport is smaller than physical screen pixels
under scaling. Also support 1920x1080 and 1280x800 gracefully.

Before edits:
1. Inspect current code and layout tests.
2. Record a baseline of the test suite (actual pass/fail/skip values).
3. Create reproducible screenshot and widget-geometry test tooling,
   preferably tests/test_ui_layout_matrix.py and scripts/capture_ui_matrix.py.
4. Confirm whether each reported clipping risk is reproducible; do not
   assume that static source analysis proves a runtime defect.

Fix actual inaccessible/clipped controls in Preprocess Images, ROI,
Training Configuration, Dataset, Results and Inference. Prioritize the
Preprocess page's disabled outer scrolling, constrained preview/setting
split, and weak minimum-height behavior. Prefer responsive QSplitter,
wrap/adapt QFormLayout, compact/wrapping button rows, and accessible
scroll behavior; do not shrink all fonts to hide a bad layout.

Keep image-preprocessing arrays, ROI coordinates, output semantics,
thresholds, training configuration schema, deployment package and worker
protocol unchanged. Do not modify the aigaikan inference repository.
Do not upgrade PySide, Anomalib or Torch in this PR.

Acceptance: all eight pages usable at required sizes/scales, including
Japanese translation, and all primary buttons reachable via mouse and
keyboard; no intentional scroll area hides inaccessible buttons.
Generate before/after screenshots. Run full test suite if dependencies
are available and report exact command/pass/fail/skip counts. Clearly
mark real-Windows or GPU tests not executed. List code changes and any
remaining risks. Stop after this scoped PR and report results.
```

## Second prompt: training correctness and safe lifecycle

```text
Read AGENTS.md, docs/TRAINING_CORRECTNESS.md,
docs/AIGAIKAN_COMPATIBILITY.md and docs/TEST_MATRIX.md.

Task: implement only PR 3 from docs/IMPLEMENTATION_PLAN.md.

Fix _peak_gpu_memory_mb unreachable CUDA measurement, validate training
settings on a candidate copy before mutating in-memory project, reject
incomplete/corrupt results.json as a successful run, and implement an
explicit one-terminal-event process lifecycle including cancel, start
failure and process crash. Correct worker stage/progress reporting.

Make dataset copying transactional and rollback-safe; move expensive
copying/validation off the UI thread with cancellation and progress.
Freeze a run-local configuration/split snapshot at launch. Revisit
retraining-required marking for all model- or data-affecting changes.

Add targeted tests for every failure mode. Preserve all existing
preprocessing, scoring, threshold and portable deployment behavior;
do not change target inference code or dependency versions. Do not
rewrite unrelated UI. Report tests run and any remaining hardware gaps.
Stop and report after PR 3.
```

## Third prompt: scientific integrity and compatibility (after baseline passes)

```text
Read AGENTS.md, docs/TRAINING_CORRECTNESS.md,
docs/AIGAIKAN_COMPATIBILITY.md, docs/TEST_MATRIX.md and
PR 4/5 in docs/IMPLEMENTATION_PLAN.md.

Implement grouped capture-session/lot-aware train/calibration/test
partitioning with backward-compatible folder import, explicit leakage
warnings and dataset provenance. Add evidence-quality and per-camera
metrics where source metadata supports it. Do not overstate small-sample
zero-escape results. Build an AIGAIKAN deployment target report with
strict compatibility gates and real cross-repo parity test guidance.

SuperADD is the only verified package route in current aigaikan runtime.
Do not claim EfficientAD is production supported merely because trainer
export/reload parity is validated. Never change score semantics, ROI,
normalization, or package version checks without explicit cross-repo
compatibility plan and validation.

Keep Anomalib 2.7 migration separate. Run exact tests, record pass/fail/
skip and explicitly say whether Windows camera/PLC/GPU tests were run.
Stop after the scoped change, review and test report.
```

## Review report template for every prompt

```markdown
### Scope / source commit
### Changed files
### UI behavior before/after (screenshots and DPI)
### Model/preprocessing/threshold/deployment contracts changed: YES/NO each
### Validation performed (exact commands, passed/failed/skipped)
### Real hardware validation performed: YES/NO and evidence
### Backward compatibility tests
### Known limitations / next PR
```
