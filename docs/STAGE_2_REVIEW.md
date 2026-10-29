# Stage 2 review — training behavior and lifecycle

Base: b9c1efb. No inference-repository or dependency changes.

Implemented: CUDA memory measurement repair; candidate configuration validation;
rollback of project JSON/ROI/preprocessing bundle on write failure; strict new-run
completion checks; exactly one terminal outcome after worker exit; nonblocking
cancel with timed kill; complete stage sequence and unknown-duration progress;
verified staged dataset copy with retained backup on rollback failure; background
import/validation/preflight with cancellation; run-local launch config, source
membership and content hashes, verified again after staging; retraining invalidation
for training settings and dataset clear/import.

Validation: conda run --no-capture-output -n anomalib-trainer python -m pytest -vv
-o faulthandler_timeout=60 --disable-warnings: 363 passed, 7 skipped, 16 warnings,
118.79 seconds. Full output: work/stage2-diagnostic-tests.txt.
Safety-specific tests: 26 passed. Windows locked-path failures were simulated by
raising PermissionError; real lock-owner and process crash integration remains
manual. GPU measurement branches were mocked; no actual GPU training claim.

Model pixels, ROI transforms, scoring, thresholds and two-file deployment contract:
unchanged. Worker messages retain existing types and add stage metadata. Existing
summaries remain viewable; new worker success requires complete matching artifacts.

Limits: cooperative cancellation is checked between files/operations; some framework
or hashing calls may finish before cancellation is observed. Interrupted runs retain
partial artifacts for diagnosis. Source changes fail closed rather than silently
training different inputs. A recovery backup is retained if Windows prevents rollback.
Physical camera/PLC/runtime parity and real-model smoke tests remain pending.
