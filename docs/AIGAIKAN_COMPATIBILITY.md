# Cross-repository deployment contract: training → AIGaikan

## Status after the 0.2.0 trainer upgrade (2026-12-14)

The trainer now pins **Anomalib 2.9.1, Torch 2.14.1, Torchvision 0.29.1**. The inference repository was not changed and is still reviewed at Anomalib 2.6.0 / Torch 2.7.x / Torchvision 0.22.x.

- The package schema, the nine protected preprocessing/decision/deployment modules, pixel preparation, score semantics and comparator are unchanged.
- `app/core/target_compatibility.py` still requires Anomalib 2.6.0 and Torch 2.7.x for the target. A real SuperADD export from the upgraded trainer therefore passes the trainer's own validation (score error 0.0, decision match 1.0 on 13 images) and is reported **`BLOCKED_FOR_AIGAIKAN`** with the `anomalib_2_6` and `torch_2_7` gates failing. The gate logic was not changed; each failing gate now states the installed and the required version.
- **Packages exported by trainer 0.2.0 must not be deployed to the current production runtime.** `model.pt` is a pickled Torch module tied to the library versions that wrote it.
- To restore the deployment path, either upgrade and re-validate `aigaikan` on Anomalib 2.9.1 / Torch 2.14.1 (real package, target GPU, parity test) and then update the gates with that evidence, or keep a separate Anomalib 2.6.0 trainer environment for production exports. Both are cross-repository work and outside the trainer UI scope.
- Packages exported earlier by the 2.6.0 trainer remain valid for the current production runtime and are not affected.
- The labeled-threshold margin (see `docs/TRAINING_CORRECTNESS.md`) changes the threshold *value* written for new runs, not its meaning or the comparator.

## Contract at the original review (2026-10-29)

Training repository: `stefanoKS/aigaikan_training` at `2d714dba...`; inference repository: `stefanoKS/aigaikan` at `3faf80f...`. Both pinned to Anomalib 2.6.0. Inference's checked-in SuperADD runtime requires Torch 2.7.x and Torchvision 0.22.x, and checked-in CUDA requirements use CUDA 12.8 wheels. Do **not** upgrade them as a side effect of UI fixes.

Production camera acquisition in the checked config is 640×480 Mono8, four hardware-triggered cameras, not generic 540×480 continuous 30 FPS. Trigger capability up to 120 FPS does **not** imply 120 complete four-camera inspections per second. Product-specific ROI/preprocessing and measured trigger frequency determine the actual workload.

## Two-file deployment is authoritative

Directory contains **exactly**:

```
deployment/
  model.pt
  deployment.json
```

The JSON binds the model hash, algorithm identity, input dtype/layout/color order, ROI geometry, image operations, tiling/padding, model-owned transform, precision, score semantic, `>=` decision threshold, pixel-mask threshold, export parity status and runtime dependency versions. Never infer missing values from current UI defaults or local product YAML.

Production `DeploymentPackage.predict(raw_uint8_frame)` converts declared Mono8 to RGB, executes saved ROI/image preprocessing, model transform and model inference, reconstructs anomaly map, and compares the exported native score with the exported threshold. For a SuperADD run, retaining the **native top-quantile score** is essential; replacing with anomaly-map max or mean changes its decision meaning.

### Optional section `runtime` (since trainer 0.7.1, contract version stays 1)

```json
"runtime": {
  "float32_matmul_precision": "high",
  "library_versions": {"anomalib": "2.9.1", "torch": "2.14.1+cu130", "torchvision": "0.29.1+cu130", "timm": "1.0.32", "numpy": "2.4.6", "opencv": "5.1.0.95"}
}
```

- **Why:** the trainer predicts on the GPU with `torch.set_float32_matmul_precision("high")`. The package did not say so. Measured on an RTX 5060 with one SuperADD Small+ package and 13 images: score error 0.0 with `high`, 3.1e-4 with PyTorch's default `highest` (allowed: 1e-4), same decisions. `model.pt` also refers to classes of timm and torchvision, whose versions were not recorded.
- **Meaning:** `float32_matmul_precision` is a requirement; it is the value under which the parity validation of the export passed. `library_versions` are the installed versions that wrote `model.pt`; `model.anomalib_version` remains the constant the trainer requires. Since 0.7.2 all of them are fixed in `requirements/`; before, timm was whatever was newest when a PC was installed, so an older package may have been written by another timm version.
- **Compatibility:** additive. Older packages have no such section and stay valid, and nothing is assumed for them. Readers that do not know it ignore it (checked with the reader of the new inspection application). A section that is present but malformed is refused.
- **Reader duty:** apply the precision while the model runs. It is a setting of the whole process: a program that runs several cameras in threads sets it once at its start, and must not load two packages that need different values.
- `app/core/deployment_runtime.py` holds the rules and belongs to the shared contract.

## Current model compatibility matrix

| Model | Training support | Trainer Torch parity | Current AIGaikan package route | Status |
| --- | --- | --- | --- | --- |
| SuperADD | Yes | Verified in project's implementation | `superadd_package` | Existing route, needs physical runtime validation |
| EfficientAD | Yes | Verified in trainer implementation | No explicit `efficientad_package` route | **Do not claim AIGaikan compatible** |
| PatchCore / PaDiM / Dinomaly | Training validated | No enabled portable export | Legacy `anomalib` loader is not equivalent to validated package | Development only |
| Other experimental models | Depends | Not verified | Not supported | Experimental |

Do not add package support just by changing a combobox or enabling an export flag. A new backend requires exact input/output contract, exact score semantics, actual model reload parity and tests in both repositories.

## Shared source parity

At the reviewed Git commits, Git blob SHA hashes were identical for these eight files:

- `app/core/image_preprocessor.py`
- `app/core/inspection_region.py`
- `app/core/preprocessing_pipeline.py`
- `app/models/preprocessing_config.py`
- `app/models/image_preprocessing.py`
- `app/core/decision_score.py`
- `app/core/prediction_contract.py`
- `app/core/threshold_contract.py`

Do not treat file duplication as a durable dependency management strategy. For short term, maintain a cross-repository SHA + golden-vector regression check. For longer term, consider extracting a pinned `aigaikan-contracts` package used in both repos, but only after the existing contracts are frozen and replay tests succeed.

`deployment_package.py` and `superadd_deployment.py` intentionally differ in some inference-specific runtime checks and timing. Do not blindly overwrite the production copies with training copies.

## Mandatory compatibility checklist for every proposed export change

1. Describe exact proposed contract changes and whether schema version increments.
2. Preserve readability of previous valid deployment packages; introduce migrations or a separate versioned loader as needed.
3. Compare raw Mono8/RGB input adaptation and source camera dimensions.
4. Compare source ROI points, interpolation, rectification, image operations, tile partition, padding, valid-pixel mask, and final prepared tensor pixel values.
5. Compare model-owned normalization/resize, score semantics, threshold comparison, continuous anomaly map, and reconstructed overlays.
6. Test on the **same raw images** using training's deployment reference loader and production's loader; require exact prepared bytes, threshold and class decision equality, with explicit numerical tolerances for score/map variation.
7. Test model hash modification, missing JSON keys, wrong library version, mismatched sizes, wrong data type and corrupt artifact: production must reject them.
8. Validate a genuinely exported package in `aigaikan` on actual target GPU; mocked tests are necessary but insufficient.
9. Do not label an algorithm `AIGAIKAN Compatibility: PASS` just because export succeeded inside trainer; record production application commit, runtime versions, hardware, timestamp and parity result.

## Runtime boundaries to preserve

Trainer does not program PLC, acquire IC4 camera frames, or publish production inspection results. Inference app's trigger correlation, production queues, product selection, DIO and PLC interface are explicitly outside the first trainer UI improvement scope. A change to deployment schema must be coordinated; a training UX change should not require touching inference.

## Anomalib migration gate

The trainer side of the migration was done in 0.2.0 (to 2.9.1); the target-runtime side is still open. For the target runtime: create a separate branch and matching target-runtime experiment. Validate new model APIs, Torch/Torchvision dependencies, checkpoint loading, transforms and safe unpickling. Do **not** replace `anomalib==2.6.0` in the production (`aigaikan`) baseline without that evidence, bypass strict version checks, or silently reinterpret older packages. Introduce version-aware adapters only after cross-repo parity and real GPU tests pass.
