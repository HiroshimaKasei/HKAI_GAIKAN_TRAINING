# Stage 1 review — UI-only

Source: 2d714dbaec28aac21b509f49a301366f52ce780d.

Baseline: conda run --no-capture-output -n anomalib-trainer python -m pytest -q
316 passed, 7 skipped (32.65 seconds).

Changes: accessible outer preprocessing scrolling; draggable preview/settings split;
wrapping action bars; wrapping forms and dataset paths; Windows Japanese font fallback.
No model, preprocessing, threshold, deployment, dependency or worker-protocol changes.

Validation: python -m pytest -q --disable-warnings in anomalib-trainer:
337 passed, 7 skipped, 16 warnings. Layout regression: 21 passed.
Capture: python -m scripts.capture_ui_matrix --output work/ui-after.
144 page/language/size combinations; geometry.json records overflow/action reachability.
Before evidence: work/ui-before, work/ui-populated-before, work/preprocess-before.png.
After evidence: work/ui-after. Images are generated evidence, not committed binaries.

Observed defects: hidden preprocessing vertical scroll; long dataset paths expanding
page width; Results action row overflowing fresh windows; missing CJK fallback in
offscreen rendering. English/Japanese screenshots inspected after fixes.

Limits: logical viewport simulation does not certify physical Windows scaling.
Real GPU training, camera, PLC and factory tests were not executed. Existing
preprocessing/export regression tests remain in the full suite; opt-in model smoke
tests remain skipped. Busy/error/large-result visual scenarios need manual review.
