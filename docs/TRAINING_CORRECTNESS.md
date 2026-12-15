# Training correctness and evidence policy

This document is a coding and review gate, not a claim that the model has been physically validated. The current design has several good controls and several shortcomings that must be addressed without disrupting existing valid runs.

## Pipeline invariant

**Raw source captures → validate → explicit frozen partition → staged preprocessing → training-only model fitting → validation-only threshold selection → untouched final test → immutable run artifacts → verified export.**

The model must never read final-test pixels during fitting or calibration. Never use final-test NG images to improve the decision threshold, and never allow visualization/export code to silently modify a trained model.

## Already implemented; preserve

- Deterministic split from `build_effective_split` with seed.
- SHA-256 and file-path duplication checks across roles; source manifest and staged snapshot.
- Separate calibration and final-test manifest.
- User-visible threshold method including normal-only fallback without pretending defect performance is known.
- Final test based on the application-calibrated threshold, with per-image predictions and anomaly-map artifacts.
- Run-local environment, config, preprocessing, checkpoint and provenance records.
- Model registry distinguishing training validated vs export validated.

## Changed in 0.2.0 (Anomalib 2.9.1)

- **Labeled threshold margin (training behaviour change).** The labeled F1 and recall-priority methods used to return an observed calibration score, so the threshold sat exactly on the weakest calibration defect and any unseen defect scoring marginally lower escaped. `ThresholdCalibrator._center_in_score_gap` now moves the selected threshold to the midpoint between that score and the next lower calibration score. No calibration sample lies inside that gap, so calibration decisions, F1, recall and false-reject counts are unchanged; only the margin for unseen images changes. The threshold is left as it was when no lower score exists. Final-test data is still never read. Thresholds of existing runs are not rewritten; the change applies to new runs. Observed on a synthetic 60 OK / 14 NG set with SuperADD Small+: before, 6 of 7 final-test defects detected at AUROC 1.0; after, 7 of 7 with no false rejects. That is one toy data set, not evidence of a general improvement.
- **Dataset validation.** `Thumbs.db`, `ehthumbs.db`, `desktop.ini` and `.DS_Store` are ignored. Every other non-image file is still reported, and corrupt images still block training.
- **Quick Train** stores the selected folders by reference as `ok_train` and optional `ng_test`. Calibration and final-test partitions are then derived by the unchanged `build_effective_split`; the source folders are never modified. Without a defect folder the run is normal-only and is reported `NOT VERIFIED`.
- **Presets** set model, backbone and precision only (`max_epochs=1`, no step override); calibration method, seeds, acceptance policy and every other setting keep their saved values.
- **Result selection.** A completed run is shown for the open project when its inspection-region hash and the `project_policy_sha256` recorded in `run_manifest.json` match the project. Previously the resolved-plan hash stored in `results.json` was compared with the project policy hash, which can never be equal, so new runs disappeared from Results as soon as the project views refreshed.
- **Verified with real runs** on Anomalib 2.9.1 / PyTorch 2.14.1+cu130 (RTX 5060): PaDiM and SuperADD Small+ train, calibrate, evaluate and write complete run artifacts through the unchanged worker; a SuperADD Torch export reloads with score error 0.0 and decision match 1.0. The opt-in smoke tests also pass on this stack: PatchCore, PaDiM, Dinomaly-DINOv2 and Dinomaly-DINOv3 train, export, reload and keep score and decision parity (`tests/test_anomalib_smoke.py`), the SuperADD Small, Small+ and Base constructors build, and a real SuperADD run exports and reloads with trainer parity (`tests/test_superadd_two_file_smoke.py`). Not run on 2.9.1: EfficientAD, AnomalyDINO and SuperSimpleNet training, the SuperADD Huge+ backbone, the EfficientAD export smoke test, and the CPU and CUDA 12.6 builds. Exact commands and counts are in `docs/TEST_MATRIX.md`.

## Changed in 0.2.1 (device selection)

- **GPU compatibility rule (training behaviour fix).** `AnomalibService._cuda_architecture_is_supported` required the GPU's exact architecture name to appear in `torch.cuda.get_arch_list()`. An RTX 40-series card reports `sm_89`; the pinned CUDA 13.0 build lists `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120`. The card was therefore treated as unsupported: `auto` trained on the CPU with only a log line, and `cuda` raised. The rule is now `app/core/hardware.cuda_architecture_supported`: a build runs on a GPU of the same architecture generation when it was built for the same or an older revision (`sm_80`/`sm_86` code runs on `sm_89`), which is the rule PyTorch itself applies. Model weights, scores and thresholds are not changed by this; only which processor runs the same computation. RTX 20/30/50-series behaviour is unchanged. Not run on an RTX 40-series card; covered by unit tests against the measured architecture list.
- **Run on (Home).** Quick Train now writes `TrainingConfig.device` (`auto`, `cuda`, `cpu`) from the Home page. It is the existing project field and is recorded in the run configuration as before. Results trained on CPU and on GPU can differ in the last floating-point digits; compare runs on the same device.
- **Hardware check.** The start-up check (`app/workers/hardware_probe.py`) only informs the Home page. Training still resolves the device itself in the worker and fails closed when an explicitly selected GPU cannot be used.

## Changed in 0.3.0 (graphs, explorer, model comparison)

- **No training behaviour change.** Splits, preprocessing, thresholds, score semantics and export content are untouched. Graphs and the Image Explorer only read stored artifacts (`results.json`, threshold revisions, `dataset_manifest.json`, prediction image files).
- **Comparison queue.** Each compared model is trained through the unchanged `_start_training` path with `configure_for_model(project.training, model)`: model name, epochs/steps and backbone identity change; device, seeds, split settings, calibration method and acceptance policy do not. Because the split is derived deterministically from the same folders and seed, every model in one comparison gets the same training, calibration and final-test images. The project's saved training configuration is restored when the queue ends, is cancelled or fails.
- **Fair-comparison check.** `same_data_basis` compares dataset, calibration and final-test manifest hashes, the inspection-region hash and the project preprocessing policy hash of the selected runs. Runs with a missing or different basis are shown with a warning and are never silently mixed.
- **Final-test reuse is leakage for the choice.** The comparison numbers are final-test results. Picking the best of several models on them is model selection on the final test (invariant in `AGENTS.md` section 3): the winner's final-test figures are then optimistic. The page says so, and the chosen model must be confirmed on new, untouched images before the result is relied on. The application does not yet manage a second held-out set; that remains open.
- **Use This Model.** `ProjectConfig.selected_run` selects which completed run is shown, tested with and exported. It is accepted only for a run inside the project whose inspection-region hash and preprocessing policy match the project, and it is cleared when a new run completes. It changes no artifact of any run.
- **Ground truth in the explorer** is the folder role only (`ok_*` folders = OK, `ng_*` folders = NG). An image in the wrong folder is shown with the wrong label; the explorer makes such mistakes visible but does not correct them.
- **AUROC on the graphs tab** is computed from the displayed final-test scores by the trapezoid rule over `roc_points` and is not drawn unless both classes are present. It is a display value; the recorded metrics in `results.json` remain the reference.

## Required P0 corrections

1. **Measured GPU memory:** `training_worker.py::_peak_gpu_memory_mb` returns `None` on GPU because the intended `torch.cuda.max_memory_allocated()` block is unreachable after a `return` in `_memory_bank_metadata`. Move the block to the correct function; test GPU selection with mocking, CUDA available/unavailable and exception cases; preserve `None` where measurement genuinely fails.
2. **Atomic configuration update:** `MainWindow._save_training_config` currently mutates `project.training` *before* validation. Build a candidate/deep copy, validate model-specific settings and preprocessing together, then atomically replace persisted state. A failed save must leave in-memory and disk config unchanged.
3. **Invalid run artifacts:** `_training_completed` creates a synthetic `TrainingRun` when `results.json` cannot be parsed and can still mark the project `Completed`. Instead mark the run `Failed/Incomplete`, explain the artifact error, retain logs and never enable export.
4. **Worker lifecycle:** `TrainingController._handle_finished` only emits `running_changed(False)`; ensure unexpected QProcess errors, signal crash, nonzero exit, startup failure, cancellation and normal success produce exactly one terminal state. `Cancel` must not be interpreted as completed or as an uninformative silent exit.
5. **Progress validity:** eight stages are declared but notifications skip some and use ambiguous labels. Emit a stable stage key, progress counters and elapsed durations; use indeterminate progress for unknown model internals. Report no invented ETA.
6. **Safe dataset copy:** `ProjectManager.import_dataset_folder` currently deletes the destination before replacing it. Stage + validate + atomic rename with rollback. Run the long operation in a cancellable worker outside the UI thread; update project mapping only after commit.

## Required P1 improvements

### Capture-group leakage prevention

Existing SHA-256 detects identical image bytes. Adjacent frames on a continuously moving extrusion line may differ by one pixel yet contain essentially the same physical material. Introduce optional grouping metadata:

- `product_id`, `camera_id`, `capture_session_id`, `production_lot_id`, `trigger_id`, `timestamp`, optionally `profile_id`.
- A **group identifier** for split ownership (session/lot/physical part), with four views of the same trigger kept together where group-based evaluation requires it.
- Deterministic group-level split; **never split a group across fit/calibration/final-test**. If metadata missing, clearly show that leakage protection is incomplete; optionally warn on perceptually near-duplicate images.
- No assumption that `camera_1` image is interchangeable with `camera_2` for model training. Per-camera models and partition decisions must remain camera-aware.
- Report group counts as well as image counts. Test a case where distinct but near-identical adjacent captures otherwise leak across roles.

### Statistical evidence and quality status

Use separate statuses:

- `TRAINED`: canonical checkpoint and complete run artifacts available.
- `EVALUATED`: independent test metrics calculated.
- `DEVELOPMENT_PASS`: configured development thresholds met on an independent test set.
- `EXPORT_PARITY_PASS`: exported model reload matches reference predictions.
- `TARGET_RUNTIME_VERIFIED`: package passes tests on the actual AIGaikan environment.
- `PRODUCTION_QUALIFIED`: explicit factory approval, lot/camera coverage and line trial evidence. Not granted automatically by software tests.

Show true OK, false NG (false reject), true NG, false OK (escape), NG recall, false-reject rate, precision and image AUROC; use `NOT MEASURED` when genuine NG unavailable. For segmentation masks, add pixel-level/AUPRO only when genuine valid masks exist; do not substitute image metrics.

Add confidence intervals and per-defect/per-camera breakdown. With 0 missed NG out of `n` **independent representative** NG cases, the one-sided 95% upper bound is `1 - 0.05**(1/n)` (e.g., ~25.9% at n=10, ~3.0% at n=100). Correlated adjacent captures invalidate naive independent-trial confidence. Thus default minimum 10 OK/10 NG must not be marketed as production assurance.

### Preflight UX

Before Start, show grouped checks: dataset paths, valid source sizes/ROI, split group isolation, sample sufficiency, selected algorithm/required weights, CUDA architecture, storage free space, preprocessing output geometry, configured threshold objective, output directory writable, prior changes requiring retraining, and deployment compatibility expectations. Distinguish **blocking** errors from **non-blocking** warnings with an explainable reason. Preflight should be factored as testable domain service, not hardcoded QLabel text.

## Reproducibility and immutability

- Freeze training config, model/backbone/precision, seed, selected source paths + hashes, effective split and preprocessing into a run directory **before** child process begins. Do not let edits in the UI change an in-progress run's inputs.
- Record package/library versions, GPU identity and compute settings, calibration method and sample counts, checkpoint hash, input contract and all output-score semantics.
- Preserve calibration and final-test independence even across repeated threshold revisions. If a final-test set has been used for iterative threshold optimization, require a new locked evaluation set for release qualification.
- Never overwrite a previously verified export package in-place. Use temp directory, hash validation and atomic publish.

## Performance truthfulness

`mean_inference_latency_ms` is currently calculated from evaluation wall time divided by predictions; that is not single-image model latency. Keep aggregate prediction timing clearly labeled, and run dedicated warmup/batch-one benchmark on target hardware for latency claims. The four-camera triggered runtime is a separate whole-system benchmark and cannot be inferred from one model's FPS.

## Mandatory tests

1. Cross-role exact/path and grouped near-duplicate/session leakage tests.
2. No NG calibration and no NG final-test reporting tests.
3. Threshold score semantics, inclusive comparator (`score >= threshold -> NG`), pixel-threshold independence, and the labeled-threshold margin (`tests/test_threshold_calibrator.py`).
4. Bad/missing results artifact never completes or exports.
5. Cancel/start-failure/crash/nonzero exit exactly-one-terminal-event tests.
6. Failed config save doesn't mutate in-memory or on-disk state.
7. Dataset copy rollback and cancellation including Windows file-lock scenarios.
8. Checkpoint/manifest/preprocessing hashes remain stable across UI-only edits.
9. CUDA memory positive mock case and unavailable/CPU `NOT MEASURED` cases.
10. Per-camera/per-defect evaluation where labels exist; confidence annotation and small-sample warnings.
