# Anomalib Trainer

## Application purpose

Anomalib Trainer is a Windows desktop application for creating reproducible anomaly-detection training runs from inspection images. PatchCore, PaDiM, Dinomaly-DINOv2, and Dinomaly-DINOv3 have validated training paths; AnomalyDINO and SuperSimpleNet remain explicitly experimental. SuperADD and EfficientAD have passed real-checkpoint Torch export, reload, score, map, and decision-parity validation. Promotion requires that real integration evidence for the exact configuration; unit tests alone are not production evidence.

## Quick start: train a model in three steps

The **Home / Projects** page opens on a three-step Quick Train panel. Nothing else has to be configured.

1. **Good images** – click **Select Folder** and choose a folder of normal, defect-free images. At least 4 are required; 50 or more are recommended. The folder is counted in the background and the count is shown under the path.
2. **Defect images (optional)** – choose a folder of real defect images when you have them. They are never used to fit the model; they let the application measure detection and choose a better decision threshold. Without them the result is reported as `NOT VERIFIED`.
3. **Model** – keep **Standard (recommended)**, or pick another preset:

| Preset | Model | Use it for | Torch export |
| --- | --- | --- | --- |
| Standard (recommended) | SuperADD, DINOv3 Small+ backbone, float32 | Balanced speed and accuracy | Yes |
| High accuracy | SuperADD, DINOv3 Base backbone, float32 | Slower training and inspection | Yes |
| Quick check | PaDiM | A first look in seconds; also runs on CPU | No |

Below the three steps, **Run on** chooses the processor: **Automatic (recommended)** uses the NVIDIA GPU when one is usable and the CPU otherwise, **GPU** always uses the GPU (training stops with an error if it cannot), and **CPU** always uses the CPU. The line under the choice shows what was found on this PC and, when a GPU is present but cannot be used, why (see [CPU or GPU, and supported graphics cards](#cpu-or-gpu-and-supported-graphics-cards)).

Then click **Start Training**. The application creates a project named after the image folder (a generic folder name such as `good` or `ok` uses its parent folder's name; `_2`, `_3`, … is appended when the name is taken), references the folders in place without copying or modifying them, validates the images, freezes the split, starts the worker and opens the **Training** page. When training completes, the **Results** page opens with a one-line verdict, and the same verdict appears on the Home page next to **View Results** and **Test New Images**.

A dataset problem (too few images, a corrupt file) is reported with the offending file name instead of starting a run. Windows housekeeping files (`Thumbs.db`, `desktop.ini`) inside an image folder are ignored; any other non-image file is still reported.

Quick Train only fills in the same project settings the detailed pages edit. **Open Advanced Settings** switches to Advanced mode on the Training Configuration page; a model chosen there appears on the Home page as **Custom settings** and is kept when training is started from Home.

## Simple and Advanced mode, theme and language

Three one-click switches sit in the application header:

- **Simple / Advanced** – Simple (the default) shows only Home / Projects, Training, Results and Inference, and hides the Deployment Decision Revision group and the Threshold Preview and Benchmark tabs. Advanced shows all eight pages and every setting. Switching never changes project data.
- **☀ / ☾ symbol** – one button that switches the colour theme of the whole application, including dialogs and (on Windows) title bars. It shows a sun while the dark theme is active and a moon while the light theme is active; the tooltip names the theme a click switches to.
- **EN / 日本語** – switches the display language immediately. Project data, model identifiers and file contents are not translated.

The three choices are saved per Windows user in `%LOCALAPPDATA%\AnomalibTrainer\ui_preferences.json` and restored on the next start. A missing or damaged file falls back to English, Dark, Simple.

The layout target is a 1920×1080 display. 1920×1280, 1600×900 and 1280×800 windows and 100/125/150% display scaling are covered by the automated layout matrix.

## Screenshots

- `[placeholder]` Home / Projects
- `[placeholder]` Dataset import and validation
- `[placeholder]` Training progress and logs
- `[placeholder]` Results gallery and metrics
- `[placeholder]` Inference page

## Supported Windows versions

- Windows 10
- Windows 11

## Environment requirements

- Miniconda or Anaconda. The setup and run scripts use Conda from `PATH`, and otherwise look in the usual install locations (`%ProgramData%\miniconda3`, `%UserProfile%\miniconda3`, the Anaconda equivalents).
- PowerShell 5.1+ or PowerShell 7+
- Python 3.11 (created by the setup script)

Pinned runtime, as installed by `requirements/`:

| Package | Version |
| --- | --- |
| anomalib | 2.9.1 |
| torch / torchvision | 2.14.1 / 0.29.1 (CUDA 13.0, CUDA 12.6 or CPU build) |
| PySide6 | 6.7.2 |
| numpy / pandas / Pillow | 2.4.6 / 3.1.2 / 13.0.0 |
| opencv-python-headless | 5.1.0.95 |
| matplotlib | 3.11.2 |

The application refuses to train with any other Anomalib version. This combination was verified on Windows 11 with an NVIDIA GeForce RTX 5060 (see `docs/TEST_MATRIX.md`); the CPU and CUDA 12.6 builds install from the same pins but have not been run on hardware.

## Conda installation

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Without `-Backend` the script detects the hardware: a PC with an NVIDIA GPU gets the matching CUDA build, any other PC gets the CPU build. To force one:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cuda
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cpu
```

The setup script installs the PyTorch 2.14.1 CUDA 13.0 build (`requirements/cuda.txt`),
which supports RTX 20-series and newer GPUs including the RTX 30-, 40- and 50-series. GTX 900/1000-series
and older Quadro cards are not supported by CUDA 13.0 builds; for those the script
selects `requirements/cuda-legacy.txt` (CUDA 12.6). The script warns when the installed NVIDIA
driver is older than the selected build needs (580 for CUDA 13.0, 525 for CUDA 12.6), and CUDA setup verifies that the
installed PyTorch supports the active GPU architecture before it completes. The
first training run of a model downloads its pretrained backbone weights unless
they are already cached.

EfficientAD uses a fixed training batch size of one and defaults to 100 trainable epochs in the UI. Its first training run also needs Anomalib's pretrained teacher weights and ImageNette reference images. A source checkout reuses `datasets\imagenette` when present; an installed build downloads ImageNette into `%LOCALAPPDATA%\AIGAIKAN Trainer\datasets\imagenette`. Set `AIGAIKAN_EFFICIENTAD_IMAGENETTE_DIR` to use a prepared offline copy in another location.

## GitHub installation

```powershell
git clone https://github.com/HiroshimaKasei/HKAI_GAIKAN_TRAINING.git
cd HKAI_GAIKAN_TRAINING
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

## Running from source

```powershell
conda run --live-stream -n anomalib-trainer python -m app.main
```

or

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
```

## Managing projects

Quick Train creates a project automatically. Everything else about projects is on the right side of **Home / Projects**:

- **Current Project** – the open project's name with a coloured status badge (`Not trained`, `Completed`, `Retraining required`, `Cancelled`, `Failed`), its model, its good/defect image counts (`OK n | NG n`), when it was last opened and created (local time), and its folder. **Save Project** saves its current state; **Open Folder** shows the folder in File Explorer.
- **Latest Result** – the plain-language verdict of the newest run, with **View Results** and **Test New Images**.
- **Projects** – every project on this PC, newest first, one row each: name, model, image counts, last-opened time, folder and status badge. Click **Open** on a row (or double-click it) to switch projects; the open project is outlined and marked **Open now**. Type in **Search projects** to filter by name or folder.
  - **New Project** creates an empty project under `Documents\AnomalibProjects\<ProjectName>`.
  - **Open From Folder...** opens a project stored anywhere else; it is then remembered in the list.
  - A remembered project whose folder has been moved or deleted is shown as **Missing** with a **Remove** button. Remove only takes the entry off the list; no files are deleted.

The list is built from the projects folder (`Documents\AnomalibProjects`) plus the projects opened from other locations, which are remembered per Windows user in `%LOCALAPPDATA%\AnomalibTrainer\recent_projects.json`. Listing projects only reads each `project.json`; it never changes a project.

## CPU or GPU, and supported graphics cards

Training can run on an NVIDIA GPU or on the CPU. Choose it with **Run on** on the Home page (Simple mode) or **Device** on the Training Configuration page (Advanced mode); both edit the same project setting. The Training page shows the processor the run actually uses. Testing images on the Inference page uses the device setting stored with the trained run.

| Graphics card | PyTorch build installed by `scripts\setup.ps1` | NVIDIA driver needed |
| --- | --- | --- |
| RTX 50-series | CUDA 13.0 (`requirements\cuda.txt`) | 580 or newer |
| RTX 40-series | CUDA 13.0 (`requirements\cuda.txt`) | 580 or newer |
| RTX 30-series | CUDA 13.0 (`requirements\cuda.txt`) | 580 or newer |
| RTX 20-series, GTX 16-series | CUDA 13.0 (`requirements\cuda.txt`) | 580 or newer |
| GTX 900/1000-series, older Quadro | CUDA 12.6 (`requirements\cuda-legacy.txt`) | 525 or newer |
| No NVIDIA GPU | CPU (`requirements\cpu.txt`) | – |

One installation therefore covers the RTX 30-, 40- and 50-series. What has actually been run on hardware is the RTX 5060; the other rows follow from the GPU architectures the installed PyTorch build reports (`sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100`, `sm_120`) and NVIDIA's rule that a build runs on later GPUs of the same architecture generation. The most likely problem on an older PC is an **old NVIDIA driver**: the CUDA 13.0 build needs driver 580 or newer. When the driver is too old the application says so on the Home page and trains on the CPU until the driver is updated; `scripts\setup.ps1` prints the same warning before installing.

CPU training works for every model but is much slower; **Quick check** (PaDiM) is the practical choice on a PC without a GPU. SuperADD FP16 precision requires a GPU.

## Dataset folder meanings

- `ok_train`: required normal images used to train the model.
- `ok_validation` and `ng_validation`: optional explicit calibration images. When absent, the application derives a deterministic calibration partition from the available held-out images.
- `ok_test` and `ng_test`: final held-out test images. If `ok_test` is absent, the application reserves a deterministic normal holdout from `ok_train` before training. `ng_test` is optional for normal-only operation.
- `masks`: optional pixel-level masks for anomalous images. A missing or unselected mask folder never blocks training; pixel-level metrics are simply unavailable.

The application hashes every selected source image and rejects duplicates across training, calibration, and final-test partitions. Each run copies its exact deterministic split into `dataset_snapshot`; source folders are never moved, renamed, or modified.

## Fixed inspection region

The Inspection Region page can define one fixed four-point perspective quadrilateral on the original camera resolution. Its pixel corners are canonicalized as top-left, top-right, bottom-right, bottom-left; the natural rectified width and height come from the quadrilateral edge lengths. The application does not resize this region to an application-defined fixed size.

When enabled, every training, calibration, final-test, inference, reevaluation, and deployment-parity image follows the same contract:

```text
decode RGB camera frame
	-> InspectionRegionProcessor four-point perspective rectification
	-> deterministic image preprocessing profile
	-> model-specific alignment/padding
	-> Anomalib preprocessing and normalization
```

## Preprocess Images

The **Preprocess Images** tab configures the deterministic profile that runs after the four-point ROI and before model-specific padding. It opens on **Project Good Images** by default; these images are preview-only and never estimate learned preprocessing parameters. A preview may instead use exactly one **Custom Image** or a deterministic non-recursive **Custom Folder**. Custom preview paths are saved only as project draft UI state and never enter run or deployment metadata. The tab provides Previous, Next, Random, and Reset-to-Project-Good navigation.

Custom raw camera frames must match the saved ROI source resolution. Mismatched inputs are displayed with a warning and are never stretched. A custom image can be explicitly declared already rectified; this is never inferred automatically and must match the saved rectified ROI size.

Profiles use RGB `uint8` input/output in the fixed $[0,255]$ range, preserve rectified dimensions, and serialize a strict ordered operation list:

```json
{
	"schema_version": 1,
	"profile_id": "custom_v1",
	"input_color_order": "RGB",
	"input_dtype": "uint8",
	"input_range": "0_255",
	"operation_order": "roi_then_image_operations_then_padding",
	"operations": [
		{"type": "grayscale", "luminance_standard": "itu_r_bt601_full_range", "output_channels": 3, "channel_replication": true},
		{"type": "gaussian_blur", "sigma": 1.0, "kernel_size": "automatic", "border_mode": "reflect"},
		{"type": "disk_morphological_opening", "radius": 2, "diameter": 5, "iterations": 1, "border_mode": "reflect"}
	]
}
```

Available color modes are Preserve RGB and BT.601 grayscale replicated to three identical channels. Smoothing supports None, Box Blur, Gaussian Blur, and Median Blur with curated Reflect or Replicate borders. Gaussian is the recommended interactive choice, but None remains the compatibility default; blur can suppress fine texture and weaken defects below its scale. Disk opening is grayscale erosion followed by grayscale dilation using an elliptical kernel with diameter $2r+1$. Select a disk larger than expected fiber thickness but smaller than the smallest important defect. Optional operator-supplied fiber, defect, and pixels-per-millimetre values produce only evidence-based warnings and physical disk metadata; the application never estimates them from Good images.

Convenience presets populate the same explicit controls: No Additional Preprocessing, Grayscale Only, Grayscale + Gaussian, Grayscale + Median, Grayscale + Disk Opening, and Grayscale + Gaussian + Disk Opening. The preview shows raw image plus ROI overlay, rectified ROI, final preprocessed ROI, and a fixed-range absolute difference. It uses the same `PreprocessingPipeline` as staging and inference; it does not use per-image display normalization.

Saving changed operations or parameters updates the preprocessing hash, marks prior results stale, and requires training plus recalibration. Changing only the preview source never changes a dataset split, model profile, hash, manifest, or result. Projects and historic runs without profile metadata resolve to `legacy_none_v1`, reproducing the prior RGB no-op behavior exactly.

New runs record the full profile in `config.json`, `preprocessing_plan.json` when non-legacy, `image_preprocessing.json`, `results.json`, `run_manifest.json`, and model provenance. These are internal training/audit records; a current deployment export does not copy them as sidecars. The repository preprocessing runner and golden vectors remain internal verification tools. Run the checker from the repository with:

```powershell
python scripts\preprocessing_reference_runner.py --golden path\to\golden_vectors.json
```

For exact raw-frame model inputs, give the runner `--input`, `--output`, `--inspection-region inspection_region.json`, and `--resolved-plan preprocessing_plan.json`. The golden vectors verify both the profile and the full ROI-to-model-input route before a completed run is accepted.

The project and every run persist canonical `inspection_region.json` metadata. Runs store its SHA-256 hash, source resolution, and rectified dimensions in `run_manifest.json`. Inputs at another resolution are rejected; the source files remain unchanged. A changed ROI requires retraining and prevents stale result/inference-run selection.

## Training

The three-step Quick Train panel on the Home page (see above) is the shortest path. The detailed path below is available in Advanced mode and gives control over every folder role and setting.

1. Select the OK folders and, when available, genuine NG folders from the Dataset page.
2. Optionally select the NG mask folder.
3. Validate the dataset from the Dataset page.
4. Choose a model with a lifecycle status appropriate for the work. Training-validated models are preferred; experimental models require local acceptance evidence.
5. Start training from the Training page.

The supported profiles are fixed and use Anomalib-native preprocessing: PatchCore uses `wide_resnet50_2`, `layer2`/`layer3`, coreset ratio `0.1`, nine neighbors, batch size 8, and one epoch; PaDiM uses `resnet18` with `layer1`/`layer2`/`layer3` and one epoch; Dinomaly-DINOv2 uses `vit_base_patch14_reg4_dinov2`; and Dinomaly-DINOv3 uses `vit_base_patch16_dinov3.lvd1689m`. Both Dinomaly profiles use decoder depth 8, bottleneck dropout 0.2, context recentering disabled, and an automatic budget of $\max(5000, \lceil \text{training images} / \text{batch size} \rceil)$ optimizer steps unless an explicit advanced override is saved. Dinomaly-DINOv3 uses Anomalib's `448x448` resize with a `384x384` center crop, because its $16$-pixel patch grid requires dimensions divisible by $16$. The application does not impose a global image-size preprocessor override.

### SuperADD backbones and precision

SuperADD has a dedicated **SuperADD Settings** group. It exposes only the installed, curated DINOv3 `timm` backbones: Small, Small+, Base, Large, and Huge+. New selections persist their exact `timm` identifier and SuperADD precision (`float32` or CUDA-only `float16`) in the project and every completed run. Historical configurations that do not contain SuperADD fields continue to use the existing Huge+ `float32` profile, automatic feature layers, patch size `448`, overlap `16`, score quantile `0.001`, and the unchanged Anomalib memory-bank default.

Small is the fastest candidate, Small+ is the recommended real-time candidate, Base is a balanced quality/latency candidate, Large is slow, and Huge+ is the current/reference configuration and is expected to be very slow. Changing the SuperADD backbone or precision requires retraining and recalibration. Never copy a threshold between different backbone or precision runs: its score distribution is run-specific. SuperADD external tiling remains disabled and native top-$0.1\%$ anomaly-map aggregation remains unchanged.

Use this controlled experiment on the same inputs, ROI, preprocessing profile, padding, automatic feature layers, patch size, overlap, memory-bank default, and seeds:

1. Huge+ FP32 reference.
2. Base FP32.
3. Small+ FP32.
4. Base FP16 on CUDA.
5. Small+ FP16 on CUDA.

Retrain and recalibrate each run before comparison.

Threshold calibration always uses held-out calibration predictions, never final-test predictions. Automatic calibration uses labeled F1 when genuine held-out OK and NG samples exist; otherwise it uses normal-only conformal calibration at the selected normal false-reject target (default $0.5\%$). When labeled calibration selects a threshold, the threshold is placed halfway into the empty score gap directly below it rather than exactly on the lowest calibration defect score. The calibration decisions and calibration metrics are identical; the change only gives unseen defects that score slightly lower than the weakest calibration defect a margin. Normal-only calibration establishes an operating point, not universal defect detection. The legacy maximum-score method is explicitly marked as conservative; synthetic anomaly calibration is unavailable until a dedicated generator can provide honest provenance.

Every prediction records its raw model score separately from its Anomalib-postprocessed score and map. Calibration and operational image thresholds apply only to the declared postprocessed score semantic and use `score >= threshold`. Raw scores are preserved for provenance and are not clamped into the postprocessed $[0, 1]$ domain.
Every prediction records its raw model score separately from its Anomalib-postprocessed score and map. Calibration and operational image thresholds apply only to the declared decision-score semantic and use `score >= threshold`. Raw scores are preserved for provenance and are not clamped into the postprocessed $[0, 1]$ domain. SuperADD retains its native top-$0.1\%$ score aggregation and internal patching; its operational score semantic is recorded explicitly and its native normalized values remain provenance only.

For preprocessing contract v3, overlapping external tiles are feather-blended and the image decision score is calculated from the reconstructed valid-ROI map. Legacy v2 keeps its original maximum-overlap reconstruction behavior. SuperADD does not allow external tiling: its native patching and top-$0.1\%$ mean score aggregation are retained. Its native normalization and percentile thresholds are fitted from held-out OK validation images only; the application still performs its own post-fit calibration on all held-out evidence.

Every completed run records `dataset_manifest.json`, `calibration_manifest.json`, `final_test_manifest.json`, `config.json`, `environment.json`, `inspection_region.json`, `run_manifest.json`, `results.json`, final-test `predictions.csv`, and an immutable `evaluation_revisions` record. The run manifest identifies the Anomalib-selected checkpoint by path and SHA-256 hash and stores threshold method, value, revision, calibration manifest hash, sample counts, operating target, observed false-reject rate, score-distribution evidence, and fixed-ROI provenance. Inference and export reject runs whose canonical checkpoint, threshold, or inspection ROI metadata is missing, mismatched, or changed.

Before staging a run snapshot, deterministic model-ready image tiles are cached under the project `prepared_data_cache` directory. Each immutable entry is keyed by source SHA-256 and the resolved preprocessing-plan SHA-256, and records tile checksums and expected RGB dimensions. Invalid or corrupt entries are discarded and rebuilt before use; each run records cache hit, miss, and rebuild counts in its metrics and manifest. Run snapshots remain independent copied files for reproducibility. Delete `prepared_data_cache` while no training job is active to reclaim its storage; it will be rebuilt on the next run.

## Reading the results

The Results page shows:

- a one-line verdict at the top (`PASS`, `FAIL`, `NOT VERIFIED` or needs review) with the number of defects detected and good images passed in the final test. The same text is shown on the Home page. It summarises the recorded quality status; it is not a factory qualification.
- final-test predictions with source path, dataset role, ground truth, prediction, score, threshold, and correctness
- factory quality metrics including NG tested/detected/missed, NG detection rate, escape rate, false-reject count/rate, and the complete OK/NG confusion matrix when genuine NG test data exists
- threshold method, revision, calibration counts, normal false-reject target/observation, and observed score quantiles
- an active, immutable image/pixel threshold revision. Creating a revision regenerates labels, masks, contours, and visual artifacts from saved postprocessed continuous maps without running a model. Original `results.json` and final-test artifacts remain unchanged. `active_threshold_revision.json` selects a checksummed revision; the revision CSV and artifact directory are stored under `threshold_revisions`.
- anomaly maps rendered with a fixed unit-interval color transform. The continuous map is retained unchanged, valid-ROI masks are saved with it, and padded or invalid pixels remain transparent in heatmaps and unchanged in overlays.
- `NOT VERIFIED` and the prominent warning `NO GENUINE NG TEST DATA. DEFECT-DETECTION PERFORMANCE HAS NOT BEEN VERIFIED.` when no genuine NG final-test data exists. NG detection, escape, AUROC, precision, recall, and F1 are then `NOT MEASURED`.
- filterable result rows plus CSV/JSON export, result-folder access, and multi-run comparison. Direct quality comparisons require identical complete source split manifests and inspection ROI hashes.

AUROC and F1 are supplementary ranking metrics. An escaped NG is always treated as the primary quality failure.

## Model export

Export remains blocked until a model reaches `TORCH_EXPORT_VALIDATED`; the interface does not treat an unverified export as deployable. SuperADD and EfficientAD currently meet that gate. PatchCore, PaDiM, and both Dinomaly profiles are training-validated only; AnomalyDINO and SuperSimpleNet remain experimental.

For both validated models, the exporter reads the manifest-verified canonical checkpoint rather than the newest file in a folder and emits exactly `model.pt` and `deployment.json`. The JSON document binds the model SHA-256 and embeds the frozen ROI, preprocessing plan, decision policy, and export/reload parity evidence. SuperADD uses its native-score deployment adapter; EfficientAD uses Anomalib's postprocessed Torch model contract. Other models remain export-disabled. Historical v2/v3 multi-file manifests remain readable only for migration and audit; they are not current production export outputs.

The evidence gate is the real-checkpoint integration test, not a mocked exporter: set `SUPERADD_EXPORT_RUN` to a completed SuperADD run that has an active saved decision revision and retained final-test raw-map artifacts, then run:

```powershell
$env:SUPERADD_EXPORT_RUN = "path\to\completed_superadd_run"
python -m pytest tests\test_superadd_two_file_smoke.py -m anomalib_smoke -q
```

It exports the real checkpoint, reloads only the staged local `model.pt` with network access disabled, compares native scores, raw continuous maps, and decisions against the trainer artifacts, and verifies the saved active threshold/revision/note in `deployment.json`.

EfficientAD has an equivalent real-checkpoint gate using its postprocessed scores and continuous maps:

```powershell
$env:EFFICIENTAD_EXPORT_RUN = "path\to\completed_efficient_ad_run"
python -m pytest tests\test_efficientad_two_file_smoke.py -m anomalib_smoke -q
```

The validated run matched all 10 final-test decisions on the CPU deployment baseline. Cross-device comparison against its GPU-produced trainer evidence had a maximum absolute score error of `0.00351` (tolerance `0.005`) and maximum absolute continuous-map error of `0.000340` (tolerance `0.001`). The exported metadata records the validation device and both tolerances. The loader also supports checkpoints produced by older workers that accidentally serialized progress callback names under `__main__`; new checkpoints use a stable callback module and omit the worker output callable from serialized state.

The embedded `decision` object is authoritative for the image decision. It is independent from Anomalib's embedded thresholds and uses the unchanged rule `score >= threshold -> NG`. Thresholds are finite but are not restricted to $[0,1]$ because SuperADD distance scores may legitimately exceed one:

```json
{
	"score_semantic": "superadd_native_top_quantile_score_v1",
	"threshold": 1.7,
	"comparator": ">=",
	"above_or_equal_label": "NG",
	"below_label": "OK",
	"threshold_source": "operator_override",
	"base_calibrated_threshold": 0.7,
	"threshold_revision_id": "threshold-003",
	"operator_note": "line trial"
}
```

Creating a deployment policy revision copies the verified model and its export/reload validation snapshot, then freezes only the new embedded decision threshold and revision metadata. It never reads a later active run revision while loading an existing deployment package. Export reads only the persisted calibration threshold or persisted active revision; an unsaved inference-page preview is never an exportable threshold.

The Results page keeps calibrated and active deployment thresholds separate from the proposed operator value. Preview uses persisted validation/final-test scores only, reports OK-to-NG and NG-to-OK changes plus measurable false-reject/recall values, and warns when an operator threshold lies beyond calibration observations. Saving creates and atomically activates an immutable `threshold-NNN` revision with the operator note; it preserves continuous maps and heatmaps. A pixel threshold remains independent and changes only binary masks and contour overlays.

### Inference decision preview

Inference results preserve their **inference-time prediction** and **inference-time threshold** as historical record columns. The Inference page also shows the active deployment threshold separately and offers an unsaved **Image Decision Threshold Preview**. Enabling preview mode and editing the proposed score change only a lightweight draft; the operator then selects **Apply Preview** to recalculate the results table once. Its displayed decision is calculated only as `anomaly_score >= displayed threshold -> NG`; equality is NG. The preview never reruns the model and never mutates a prediction record, score, continuous map, heatmap, overlay, binary mask, contour overlay, timing record, checkpoint, or canonical `results.json`. Applying the image decision threshold changes only displayed OK/NG decisions; it does not change a heatmap.

The preview summary reports inference-time and displayed OK/NG counts and both transition directions. **Save and Activate Decision Revision** confirms the persisted final-test effect before calling the immutable threshold-revision service. The active revision then drives later trainer inference, deployment export, `active_threshold_revision.json`, and the embedded `deployment.json` decision object, including its score semantic, comparator, revision ID, and operator note.

The **NG image copy filter** is strictly export-only. An unsaved image decision preview never changes this filter or raw NG-image copying. After a saved revision, the default copy threshold follows the newly active threshold; an enabled custom copy filter still overrides it only for copying. Pixel-mask generation remains controlled exclusively by its independent pixel threshold.

## Two-file deployment contract

A successful deployment export contains exactly two files:

```text
deployment/
	model.pt
	deployment.json
```

`model.pt` is the executable Torch deployment model and contains its required model tensors/state. SuperADD serializes the `superadd_native_v1` adapter, which applies the saved Anomalib preprocessor and calls the trained `SuperADDModel` directly without Anomalib score normalization or postprocessing. Its output contract is the native top-quantile `decision_score` (`superadd_native_top_quantile_score_v1`) and a continuous, unthresholded `anomaly_map`. EfficientAD serializes Anomalib's full Torch module, including its saved preprocessor and postprocessor, and exposes `anomalib_postprocessed_pred_score_v1` plus the postprocessed continuous anomaly map. `deployment.json` is the versioned non-tensor contract: raw pixel input adaptation, saved four-point ROI, deterministic image preprocessing operations, resolved padding/alignment plan, model metadata, score semantic, active immutable image threshold, independent pixel policy, model SHA-256 binding, and export/reload parity evidence. No training-run file, checkpoint, preprocessing sidecar, ROI sidecar, policy sidecar, or internet lookup is required by the package loader.

The raw input boundary is explicit: a `numpy.uint8` Mono8 frame uses `HW` layout and is converted with `cv2.COLOR_GRAY2RGB`; color uses `HWC` with exactly three channels in declared `RGB` order. The canonical internal representation before ROI/preprocessing is always RGB `uint8` in $[0,255]$. The loader never infers BGR/RGB from array shape, normalizes raw input outside the saved contract, or accepts floating tensors from a camera caller.

The required runtime flow is:

```text
raw numpy uint8 frame
	-> input adaptation to RGB uint8
	-> saved perspective ROI
	-> saved deterministic image preprocessing
	-> saved padding/alignment/tiling plan
	-> model.pt-owned Anomalib transform
	-> model.pt inference
	-> decision_score
	-> decision_score >= deployment threshold
	-> NG / OK
```

The two-file reference API is `DeploymentPackage.load(path)` followed by `deployment.predict(raw_uint8_frame)`. It verifies the SHA-256 binding before loading `model.pt`, and its result exposes `decision_score`, `threshold`, `is_ng`, `score_semantic`, and `anomaly_map`. Loading either Torch artifact uses PyTorch pickle and requires `TRUST_REMOTE_CODE=1`; set it only in a trusted environment for a `model.pt` exported by this toolchain. During export validation, the newly generated local staged artifact is reloaded through an explicit local-artifact trust path without modifying that environment setting. SuperADD packages additionally require a finite explicit `decision_score` from the exported adapter and verified non-empty registered memory-bank state; raw alias fields such as `raw_pred_score` are not accepted.

Use the standalone reference loader with only the two deployment files available:

```powershell
python scripts\deployment_reference_inference.py --package path\to\deployment --input frame.png --output result.json --device cpu
```

`result.json` contains the decision score, threshold, NG/OK decision, semantic, and anomaly-map shape. The existing multi-file reference runner and its batch-one benchmark remain available for historical v3 audit packages only; they are not required by, and do not validate, a new two-file package. That benchmark excludes artifact saving from model latency and reports P50/P95/P99/maximum/throughput after 10 warm-ups and 100 measured frames by default:

```powershell
python scripts\benchmark_deployment_reference.py --package path\to\deployment --input frames --output benchmark.json
```

Example timing payload:

```json
{
	"timing_record_version": 2,
	"preprocess_total_ms": 1.42,
	"anomalib_transform_ms": 0.28,
	"host_to_device_ms": 0.14,
	"model_forward_ms": 4.83,
	"native_postprocess_ms": 0.31,
	"decision_postprocess_ms": 0.03,
	"model_pipeline_ms": 5.31,
	"end_to_end_compute_ms": 7.01,
	"artifact_io_ms": 0.0,
	"batch_size": 1,
	"tile_count": 1,
	"warmup_status": "not_warmed"
}
```

The existing temporary-PNG trainer inference path remains available for compatibility and records `staging_io_ms` separately. It reports batch wall time and amortized per-image time; true batch-one timing is recorded only when a real batch contains one image. CUDA reference timing uses synchronized CUDA events when a CUDA runner is selected. This is Anomalib deployment evidence only; it is not compatibility evidence for the separate AIGAIKAN runtime or defect-detection evidence when genuine NG test data is absent.

## Industrial checkpoint benchmark

The **Industrial Inference Benchmark** section on the Inference page launches a separate process, so the GUI remains responsive. It loads a completed SuperADD checkpoint once, keeps it resident, uses `model.eval()` and eager `torch.inference_mode()`, and measures batch size one. This is a checkpoint benchmark only, **not** a validated deployment export and it does not change any export-support status.

`camera-equivalent` preloads sorted source images as RGB `uint8` arrays before warmup. It measures from an available camera frame in RAM and explicitly excludes file decode, camera exposure/transport, PLC, and actuator latency. `file-end-to-end` decodes each source once per measured frame, reports decode separately, and includes it in file-source end-to-end latency. Neither mode saves PNGs, masks, heatmaps, overlays, NPZ files, or CSV rows in its timed production path.

The result reports P50/P95/P99, mean, standard deviation, min, and max for each measured phase. Industrial pass/fail uses P95 end-to-end compute latency with the selected reserve, not model-forward timing alone:

$$
	ext{allowed compute budget} = \frac{1000}{\text{target FPS}} \left(1 - \frac{\text{reserve percent}}{100}\right)
$$

Run the same benchmark from PowerShell for each completed training run:

```powershell
python scripts\benchmark_run_inference.py --run-dir "C:\runs\superadd-huge-fp32" --input "C:\benchmark-images" --device cuda --mode camera-equivalent --warmup 20 --iterations 200 --target-fps 10 --reserve-percent 20 --output "C:\benchmarks\huge-fp32.json" --csv-output "C:\benchmarks\huge-fp32.csv"
python scripts\benchmark_run_inference.py --run-dir "C:\runs\superadd-base-fp32" --input "C:\benchmark-images" --device cuda --mode camera-equivalent --warmup 20 --iterations 200 --target-fps 10 --reserve-percent 20 --output "C:\benchmarks\base-fp32.json"
python scripts\benchmark_run_inference.py --run-dir "C:\runs\superadd-small-plus-fp32" --input "C:\benchmark-images" --device cuda --mode camera-equivalent --warmup 20 --iterations 200 --target-fps 10 --reserve-percent 20 --output "C:\benchmarks\small-plus-fp32.json"
python scripts\benchmark_run_inference.py --run-dir "C:\runs\superadd-base-fp16" --input "C:\benchmark-images" --device cuda --mode camera-equivalent --warmup 20 --iterations 200 --target-fps 10 --reserve-percent 20 --output "C:\benchmarks\base-fp16.json"
python scripts\benchmark_run_inference.py --run-dir "C:\runs\superadd-small-plus-fp16" --input "C:\benchmark-images" --device cuda --mode camera-equivalent --warmup 20 --iterations 200 --target-fps 10 --reserve-percent 20 --output "C:\benchmarks\small-plus-fp16.json"
python scripts\compare_inference_benchmarks.py C:\benchmarks\base-fp32.json C:\benchmarks\base-fp16.json C:\benchmarks\small-plus-fp32.json C:\benchmarks\small-plus-fp16.json --output C:\benchmarks\comparison.csv
```

The comparison script warns when benchmark documents differ in input manifest, ROI, preprocessing profile, prepared canvas size, warmup count, measured count, or target FPS.

## Reevaluation without retraining

`EvaluationRevisionService` supports later evaluation using the original manifest-verified canonical checkpoint plus new calibration and final-test folders. It never calls model fitting. Each recalibration writes a new immutable revision with the unchanged checkpoint hash, new threshold metadata, new data-manifest hashes, quality evidence, and prediction CSV.

Torch `.pt` inference uses Anomalib's legacy `TorchInferencer`, which requires `TRUST_REMOTE_CODE=1` because PyTorch model loading can execute serialized Python code. Enable it only for artifacts from a trusted source. Exporting an artifact is not a substitute for acceptance testing it in the exact target runtime.

## Building the executable

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -EnvironmentName anomalib-trainer
```

## Creating the installer

```powershell
iscc installer\AnomalibTrainer.iss
```

## Offline installation

Use the weight download step before packaging:

```powershell
conda run --live-stream -n anomalib-trainer python scripts\download_weights.py
```

Then copy the built `release\` artifacts to the target PC.

## Common errors

### CUDA out of memory

- reduce batch size for PaDiM or Dinomaly
- switch device to CPU if necessary

### The GPU is present but training runs on the CPU

The **Run on** card on the Home page states the reason. The usual ones:

- **The NVIDIA driver is too old.** The CUDA 13.0 build needs driver 580 or newer. Install the current driver from NVIDIA, then restart the application.
- **The CPU build of PyTorch is installed.** Rerun `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cuda`.
- **CPU is selected** in **Run on** (or **Device** in Advanced mode). Choose **Automatic**.

### GPU architecture is unsupported

- rerun `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cuda`
- RTX 20-series and newer GPUs use the CUDA 13.0 build; GTX 900/1000-series cards need `requirements\cuda-legacy.txt`, which setup selects automatically
- versions before 0.2.1 wrongly reported RTX 40-series cards as unsupported and trained on the CPU; update to 0.2.1 or newer

### Missing model weights

- run `conda run --live-stream -n anomalib-trainer python scripts\download_weights.py`
- verify that `weights\wide_resnet50_2-default.pth` exists
- if internet access is blocked, download the weights on a connected PC and copy them into the `weights` folder

### PyTorch DLL issues

- confirm the `anomalib-trainer` Conda environment uses Python 3.11
- rerun `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cpu` or replace `cpu` with `cuda`
- verify VC++ runtime availability on the target machine
- do not mix CPU and CUDA PyTorch builds in one environment; uninstall `torch` and `torchvision` before switching backends
- PySide6 6.7.2 ships an older `msvcp140.dll` than PyTorch 2.14 needs. `app/runtime_libraries.py` loads the newest installed copy when the `app` package is imported, so always start the application through `python -m app.main` or `scripts\run.ps1`. A script that imports PySide6 before `app` can fail with `WinError 1114` on `c10.dll`.

## Developer architecture

- `app/models`: typed dataclasses for project, dataset, config, predictions, and runs
- `app/core`: project management, validation, parsing, settings, environment inspection
- `app/services`: Anomalib, export, image, and visualization abstractions
- `app/workers`: separate worker entrypoints for training and inference
- `app/ui`: Qt Widgets pages inside a `QMainWindow` shell
- `app/ui/styles.py`: dark and light themes (the light sheet is derived from the dark one); `app/ui/window_chrome.py`: Windows title-bar theming
- `app/core/training_presets.py`: the Quick Train presets; `app/core/settings_manager.py`: saved UI preferences
- `app/runtime_libraries.py`: C++ runtime preload required by PyTorch on Windows
- `app/core/project_library.py`: read-only project summaries for the Home page list; `app/core/hardware.py` and `app/workers/hardware_probe.py`: GPU compatibility rule and the start-up hardware check
- `app/ui/theme_icons.py`: the sun and moon theme symbols; `app/ui/elided_label.py`: path labels that shorten instead of clipping

See `docs/ARCHITECTURE_MAP.md` for the full module map.

## Model support policy

Lifecycle status is evidence-based. Training-validated models have automated training-path coverage; experimental models have not met that bar. `TORCH_EXPORT_VALIDATED` requires real train/export/reload numerical and decision-parity evidence, and is the only status permitted to export. SuperADD and EfficientAD currently have that status.

## Production runtime compatibility after the Anomalib upgrade

This trainer now runs on Anomalib 2.9.1 and PyTorch 2.14.1. The reviewed production `aigaikan` runtime is pinned to Anomalib 2.6.0 and PyTorch 2.7.x. A Torch package exported by this version still passes the trainer's own export/reload parity validation, but its target report is `BLOCKED_FOR_AIGAIKAN` until the production runtime is upgraded and re-validated against it. The gate is deliberate and has not been loosened. See `docs/AIGAIKAN_COMPATIBILITY.md`.

## Capture provenance and deployment evidence

For related captures from cameras, sessions or lots, see [capture metadata](docs/CAPTURE_METADATA.md).
Existing folder-only datasets still work, with an explicit independence warning.
Results distinguish development evidence from production qualification.

Torch exports produce a separate AIGAIKAN target report in the run folder; the
portable package remains exactly two files. See [target runtime validation](docs/TARGET_RUNTIME_VALIDATION.md)
for the checks needed in the production application. EfficientAD trainer export
parity does not establish AIGAIKAN runtime support.
