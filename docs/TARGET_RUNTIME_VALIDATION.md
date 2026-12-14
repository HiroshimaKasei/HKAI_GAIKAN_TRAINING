# AIGAIKAN target validation

Export produces exactly model.pt and deployment.json. The additional
`aigaikan_target_report.json` is saved in the training run directory, outside the
package. The package schema, pixel preparation, score semantics and thresholds are
unchanged.

The report checks the existing trainer contract/hash/parity validation, exact two
files, the reviewed SuperADD backend, Anomalib 2.6.0 and Torch 2.7.x. A passing static
report is PENDING_TARGET_RUNTIME_VALIDATION, never a target-runtime PASS. Unsupported
algorithms (including EfficientAD) or failed gates are BLOCKED_FOR_AIGAIKAN.
EfficientAD remains exportable for development/trainer parity testing.

Since trainer 0.2.0 the trainer itself runs Anomalib 2.9.1 and Torch 2.14.1, so the two
version gates fail for every new export and the report is BLOCKED_FOR_AIGAIKAN. The
report's `reason` for each failed gate names the installed and the required version.
This is the correct outcome until the AIGAIKAN runtime has been upgraded and
validated with a real package; do not edit the gates to obtain a pending status.

To complete physical validation, use the actual AIGAIKAN checkout and its documented
opt-in `tests/test_superadd_real_package_parity.py` setup. Inspect that test's required
environment variables in the target checkout; do not substitute trainer defaults.
Record target commit, Anomalib/Torch/Torchvision/CUDA versions, GPU, date, package
hashes and raw-image hashes. Compare the same Mono8/RGB captures in both repositories:

- Prepared pixel bytes, ROI coordinates, padding and transforms: exact equality.
- Threshold, comparator and final class decisions: exact equality.
- Native score and reconstructed maps: documented numeric tolerances and observed errors.
- Corrupt hashes, missing fields, incompatible versions and wrong input types: rejection.

Torchvision 0.22 and the reviewed CUDA 12.8 environment must be checked on the target;
these cannot be inferred from trainer export metadata. Test saved decision revisions
and representative defect boundaries. Do not alter package versions or normalizing/
scoring behavior to make a mismatched package pass.

A four-camera trigger/PLC line trial is separate: record trigger rate, frame/trigger
correlation, loss, queue depth, end-to-end latency distribution, sustained load and
failure recovery. Neither single-model throughput nor the 120 FPS camera capability
proves complete line performance. Factory qualification requires explicit approval.
