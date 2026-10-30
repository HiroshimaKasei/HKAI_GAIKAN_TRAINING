# Stage 4 review: workflow usability and fresh training validation

## Scope / source
UI-only PR 2 follow-through after commit 6118014. Training behavior, preprocessing,
thresholds, deployment contracts and dependencies are unchanged by this stage.

## Changes
- Back/Continue navigation preserves direct access to all eight existing pages.
- Advanced training controls collapse without changing their values or saved keys.
- Results separates overview and detailed results; Inference separates inference,
  threshold preview and benchmark. Tabs retain English/Japanese translation state.
- Training displays the frozen launch model/device/split counts and preflight status,
  measured elapsed time, stage timeline and existing explicit terminal/error states.
- Layout capture checks every tab and expanded advanced settings, not just defaults.
- Added workflow, language round-trip, retained-value and elapsed-timer regressions;
  updated SuperADD visibility test to expand advanced settings first.

## Validation
Environment: anomalib-trainer (Python 3.11.15, PySide6 6.7.2, Anomalib 2.6.0,
Torch 2.7.1+cu128), NVIDIA GeForce RTX 5080.

Command prefix: C:\ProgramData\miniconda3\Scripts\conda.exe run --no-capture-output -n anomalib-trainer

- python -m pytest -q -rs --disable-warnings: 374 passed, 7 skipped,
  16 warnings in 26.46s (work/usability-full-tests.txt).
- python -m pytest -q tests/test_workflow_sections.py tests/test_ui_layout_matrix.py
  --disable-warnings: 24 passed (work/sections-final-tests.txt), after tab styling.
- python -m scripts.capture_ui_matrix --output work/ui-usability: 144 page/language/
  logical-viewport cases, zero horizontal-overflow or unreachable-action findings,
  including expanded advanced controls and all tab states. English and Japanese
  screenshots visually inspected. Actual Windows display-scale switching is pending.
- Fresh isolated synthetic grouped-data PatchCore training ran through the actual
  QProcess worker and strict completion parser on the RTX 5080. Four final-test
  predictions accepted, GPU peak 141.23876953125 MB. Evidence:
  work/end-to-end-worker.txt and work/end-to-end/worker-20261030-141621.
- Earlier real SuperADD CUDA and EfficientAD CPU export/reload parity passed;
  combined suite at that stage: 373 passed, 5 skipped. See STAGE_3_REVIEW.md.

## Compatibility and remaining gates
Existing project serialization, page IDs, signals and model value semantics preserved.
The seven default-suite skips are opt-in training/constructor and real export tests;
real export checks were executed separately in stage 3. Fresh training above covers
PatchCore only; it does not establish all-model training or factory accuracy.
Target AIGAIKAN runtime replay, physical Windows DPI checks, camera/PLC integration
and factory qualification remain external validation gates. EfficientAD is not claimed
as supported by the target production runtime. Anomalib 2.7 migration remains separate.
