# Stage 3 review — capture isolation and target compatibility

Base: 4b55c4a. Training-behavior changes are opt-in through capture_metadata.csv;
folder-only projects retain their previous deterministic partitioning and now receive
an explicit independence warning. Metadata-enabled partitions keep entire connected
lot/session/group sets together across cameras, reject cross-role group leakage and
incomplete provenance, and persist metadata in hashed manifests and launch snapshots.

Evidence reports include camera/defect breakdowns where supplied, group counts and
conditional one-sided zero-escape bounds. DEVELOPMENT_PASS is not factory approval.
The Results page exposes evidence status/limitations. See CAPTURE_METADATA.md.

Each export writes a separate AIGAIKAN target report outside the two-file package.
SuperADD can pass static gates but remains pending actual target validation.
EfficientAD remains trainer-exportable but blocked for the reviewed AIGAIKAN route.
See TARGET_RUNTIME_VALIDATION.md. Pixel preparation, ROI, score/threshold semantics,
package versions and dependencies are unchanged; the inference repository is untouched.

Validation before final combined run: 371 passed, 7 skipped, 16 warnings (25.64s).
Targeted capture/evidence/export suite: 82 passed. UI capture matrix: 144 cases with
no whole-page horizontal overflow or unreachable action bounds. Final images and
geometry are in work/ui-final; Japanese rendering visually checked.

Real existing-run export/reload tests were run on isolated copies of run metadata:
- EfficientAD CPU: passed (18 saved final-test predictions).
- SuperADD: the initial test incorrectly selected CPU for an export validated on CUDA;
  a map difference of 0.00022953 exceeded its 0.0001 tolerance. Test now replays the
  recorded validation device and uses the declared map tolerance. CUDA replay passed.
  No tolerances, model outputs or production loaders were changed. CPU parity is not
  claimed; cross-device parity requires separate evidence.
Environment: Python 3.11.15, Anomalib 2.6.0, Torch 2.7.1+cu128, PySide6 6.7.2,
NVIDIA GeForce RTX 5080. This was GPU export/inference validation, not fresh GPU training.

Actual target-runtime replay, physical Windows DPI checks, four-camera/PLC line trials
and factory qualification remain pending. Group identifiers must reflect actual
capture provenance; software cannot establish statistical independence from labels.

Final combined validation (offline, copied SUPERADD_EXPORT_RUN and EFFICIENTAD_EXPORT_RUN
metadata enabled): conda run --no-capture-output -n anomalib-trainer python -m pytest
-q -rs --disable-warnings: 373 passed, 5 skipped, 19 warnings in 55.45 seconds.
The remaining skips are the opt-in stock-model training module and four SuperADD
backbone-constructor cases. Exact output: work/final-tests.txt.
