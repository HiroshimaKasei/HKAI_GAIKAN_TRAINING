# AIGAIKAN Trainer

<!-- manual:skip -->
[日本語](README.md) | **English**

An illustrated manual with a language switch is in the application folder: open [`docs/manual.html`](docs/manual.html) in a browser.
<!-- /manual:skip -->

## Application purpose

AIGAIKAN Trainer is a Windows desktop application for creating reproducible anomaly-detection training runs from inspection images with Anomalib. It is installed with one double-click, updates itself every time it is started from its shortcut, and lets an operator train a model, look at every image and its result, read the outcome as graphs and compare different models side by side. PatchCore, PaDiM, Dinomaly-DINOv2, and Dinomaly-DINOv3 have validated training paths; AnomalyDINO and SuperSimpleNet remain explicitly experimental. SuperADD and EfficientAD have passed real-checkpoint Torch export, reload, score, map, and decision-parity validation. Promotion requires that real integration evidence for the exact configuration; unit tests alone are not production evidence.

## Quick start: train a model in three steps

The **Home / Projects** page opens on a three-step Quick Train panel. Nothing else has to be configured.

![The Home page with the three-step Quick Train panel](docs/images/en/home.png)

1. **Good images** – click **Select Folder** and choose a folder of normal, defect-free images, or take them with the [camera](#taking-images-with-a-camera). At least 4 are required; 50 or more are recommended. The folder is counted in the background and the count is shown under the path.
2. **Defect images (optional)** – choose a folder of real defect images when you have them. They are never used to fit the model; they let the application measure detection and choose a better decision threshold. Without them the result is reported as `NOT VERIFIED`.
3. **Model** – keep **Standard (recommended)**, or pick another preset:

| Preset | Model | Use it for | Torch export |
| --- | --- | --- | --- |
| Standard (recommended) | SuperADD, DINOv3 Small+ backbone, float32 | Balanced speed and accuracy | Yes |
| High accuracy | SuperADD, DINOv3 Base backbone, float32 | Slower training and inspection | Yes |
| Quick check | PaDiM | A first look in seconds; also runs on CPU | No |

Below the three steps, **Run on** chooses the processor: **Automatic (recommended)** uses the NVIDIA GPU when one is usable and the CPU otherwise, **GPU** always uses the GPU (training stops with an error if it cannot), and **CPU** always uses the CPU. The line under the choice shows what was found on this PC and, when a GPU is present but cannot be used, why (see [CPU or GPU, and supported graphics cards](#cpu-or-gpu-and-supported-graphics-cards)).

Then click **Start Training**. The application creates a project named after the image folder (a generic folder name such as `good` or `ok` uses its parent folder's name; `_2`, `_3`, … is appended when the name is taken), references the folders in place without copying or modifying them, validates the images, freezes the split, starts the worker and opens the **Training** page. When training completes, the **Results** page opens with a one-line verdict, and the same verdict appears on the Home page next to **View Results** and **Test New Images**. Beside the graphs on the Results page, **Check Images** shows how the model judged each final-test image and tests new images with the trained model, without leaving the page (see [Checking images and testing new ones](#checking-images-and-testing-new-ones)).

A dataset problem (too few images, a corrupt file) is reported with the offending file name instead of starting a run. Windows housekeeping files (`Thumbs.db`, `desktop.ini`) inside an image folder are ignored; any other non-image file is still reported.

Quick Train only fills in the same project settings the detailed pages edit. **Open Advanced Settings** switches to Advanced mode on the Training Configuration page; a model chosen there appears on the Home page as **Custom settings** and is kept when training is started from Home.

## Simple and Advanced mode, theme and language

Three one-click switches sit in the application header:

- **Simple / Advanced** – Simple (the default) shows Home / Projects, Camera, Training, Results, Image Explorer, Compare Models and Inference, and hides the Deployment Decision Revision group and the Threshold Preview and Benchmark tabs. Advanced shows all eleven pages and every setting. Switching never changes project data.
- **☀ / ☾ symbol** – one button that switches the colour theme of the whole application, including dialogs and (on Windows) title bars. It shows a sun while the dark theme is active and a moon while the light theme is active; the tooltip names the theme a click switches to.
- **EN / 日本語** – switches the display language immediately. Project data, model identifiers and file contents are not translated.

The three choices are saved per Windows user in `%LOCALAPPDATA%\AnomalibTrainer\ui_preferences.json` and restored on the next start. A missing or damaged file falls back to English, Dark, Simple.

The layout target is a 1920×1080 display. 1920×1280, 1600×900 and 1280×800 windows and 100/125/150% display scaling are covered by the automated layout matrix.

## Supported Windows versions

- Windows 10
- Windows 11

## Environment requirements

- Windows 10 or 11, 64-bit, about 15 GB of free disk space for the GPU build
- Git for Windows (needed for the automatic update)
- Python 3.11 (64-bit) from python.org; the installer offers to install it when it is missing. Conda is not needed and not used: everything is installed in a `.venv` folder inside the application folder.
- Microsoft Visual C++ runtime (part of most PCs; the installer checks it and offers to install it)
- PowerShell 5.1+ (part of Windows) or PowerShell 7+
- For GPU training: an NVIDIA graphics card and a current NVIDIA driver (see [CPU or GPU, and supported graphics cards](#cpu-or-gpu-and-supported-graphics-cards))

Pinned runtime, as installed by `requirements/`:

| Package | Version |
| --- | --- |
| anomalib | 2.9.1 (the newest release on PyPI when 0.3.0 was prepared, 2026-12-15) |
| torch / torchvision | 2.14.1 / 0.29.1 (CUDA 13.0, CUDA 12.6 or CPU build) |
| timm | 1.0.32 (exported models depend on it) |
| PySide6 | 6.7.2 |
| numpy / pandas / Pillow | 2.4.6 / 3.1.2 / 13.0.0 |
| opencv-python-headless | 5.1.0.95 |
| imagingcontrol4 / comtypes | 1.6.0.3579 / 1.5.0 (cameras only) |
| matplotlib | 3.11.2 |

The application refuses to train with any other Anomalib version. This combination was verified on Windows 11 with an NVIDIA GeForce RTX 5060 (see `docs/TEST_MATRIX.md`); the CPU and CUDA 12.6 builds install from the same pins but have not been run on hardware.

## Installation

1. Get the application folder with Git (this is what makes the automatic update possible):

```powershell
git clone https://github.com/HiroshimaKasei/HKAI_GAIKAN_TRAINING.git
```

2. Open the folder and double-click **`Install AIGAIKAN Trainer.bat`**.

The installer explains each step in its window and ends with `INSTALLATION COMPLETE` and a list of anything that needs attention. It:

| Step | What it does |
| --- | --- |
| Checks this PC | 64-bit Windows, free disk space, a warning when the installation folder path is very long |
| Checks Git | finds Git (offers to install it with `winget` when that is available), confirms the folder is a checkout of this repository and signs in to GitHub once so later updates need no password |
| Checks the Visual C++ runtime | PyTorch needs it; offers to install it with `winget` when it is missing or too old |
| Prepares Python | creates the `.venv` folder in the application folder with Python 3.11 (offers to install Python 3.11 with `winget` when it is missing) |
| Chooses the PyTorch build | GPU build when an NVIDIA GPU is present (CUDA 13.0, or CUDA 12.6 for GTX 900/1000-series cards), CPU build otherwise; warns when the NVIDIA driver is too old (580 for CUDA 13.0, 525 for CUDA 12.6) |
| Installs the packages | the exact versions pinned in `requirements/` (several GB the first time) |
| Verifies the installation | imports every package, checks that the GPU can really be used and says which cameras were found |
| Downloads pretrained weights | for the Standard (recommended) and Quick check models, so the first training does not wait for a download |
| Records the installation | `.aigaikan\install_state.json` (which Python is used, which packages were installed) |
| Creates the shortcuts | **AIGAIKAN Trainer** on the desktop and in the Start menu, and checks that the desktop shortcut is really there |

Running the installer again is safe: it repairs or completes an existing installation and never deletes projects.

The same installer from a terminal, with its options:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

| Option | Meaning |
| --- | --- |
| `-Backend auto` / `cuda` / `cpu` | choose the PyTorch build instead of detecting it |
| `-PythonPath <python.exe>` | the Python 3.11 to use when it is not found automatically |
| `-Recreate` | delete the `.venv` folder and build it again |
| `-AllWeights` | also download the weights of the High accuracy and PatchCore models |
| `-NoWeights` | do not download weights now |
| `-NoShortcut` | do not create shortcuts |
| `-AssumeYes` | answer yes to every question (unattended installation) |

The desktop shortcut is also created without the installer: **`Start AIGAIKAN Trainer.bat`** puts it on the desktop (and in the Start menu) whenever it is missing, for example on a PC that was installed before 0.3.0 or after the shortcut was deleted. A shortcut that works is never rewritten; one that points to a Python that no longer exists is repaired. To write the shortcuts again in any case, double-click **`Create AIGAIKAN Trainer Shortcut.bat`**.

### Moving a PC from Conda to .venv

Up to version 0.7.2 the application could also be installed in a Conda environment. Such a PC has to be moved **once**; nothing has to be uninstalled first.

1. Start the application as usual. It updates itself and then asks whether to move this PC to the new environment. **Move Now** does everything; **Later** starts the program as before and asks again in a week. Double-clicking `Install AIGAIKAN Trainer.bat` does the same as **Move Now**.
2. When Python 3.11 is missing, the installer asks whether to install it. The packages are downloaded again (several GB), so plan some minutes, more on a slow connection.
3. At the end the installer replaces the shortcuts and names the old Conda environment. Once the application starts from the new one, the old one can be deleted with the command the installer shows; it is never deleted automatically.

Projects, trained models, exported packages and settings stay as they are. If the move is interrupted, the old environment keeps working and the installer continues where it stopped.

EfficientAD uses a fixed training batch size of one and defaults to 100 trainable epochs in the UI. Its first training run also needs Anomalib's pretrained teacher weights and ImageNette reference images. A source checkout reuses `datasets\imagenette` when present; an installed build downloads ImageNette into `%LOCALAPPDATA%\AIGAIKAN Trainer\datasets\imagenette`. Set `AIGAIKAN_EFFICIENTAD_IMAGENETTE_DIR` to use a prepared offline copy in another location.

## Starting the application and automatic updates

Double-click the **AIGAIKAN Trainer** shortcut on the desktop (or `Start AIGAIKAN Trainer.bat` in the application folder). A loading page appears at once and shows four steps:

| Step | What happens |
| --- | --- |
| Checking for updates | asks GitHub whether a newer version exists |
| Installing the update | downloads it and restarts the application on the new version; when the update changed the pinned packages, a console window installs them first and then starts the application |
| Loading the application | loads the program (the slow part of every start) |
| Opening the screen | shows the main window and closes the loading page |

![The loading page while the application starts](docs/images/en/loading.png)

**Loading the application** takes the longest (around ten seconds, more on a slow disk or right after an update) because the AI libraries are large. The circle, the bar and the seconds counter keep moving while it works, and the step says what it is doing.

The update is deliberately cautious. It only ever moves forward to the newest version of the branch that was installed; it never resets, overwrites or deletes anything. If it cannot update, the loading page says why and the **installed version starts anyway**:

| Loading page says | Meaning | What to do |
| --- | --- | --- |
| Up to date | the newest version is installed | nothing |
| Updated (old → new) | a newer version was installed just now | nothing |
| Offline: starting the installed version | GitHub could not be reached | check the network; the next start tries again |
| Files changed on this PC: not updated | program files in the application folder were edited | call an engineer; projects and settings are not program files and never cause this |
| Not updated (call an engineer) | this PC has program changes of its own that GitHub does not have | call an engineer |
| Git is not installed: not updated | Git is missing | run `Install AIGAIKAN Trainer.bat` |
| No update source | the folder is not a Git checkout of this repository | install by `git clone` as described above |
| Automatic update is off | updates were switched off on this PC | see below |

To switch the automatic update off on one PC, create an empty file `.aigaikan\no_update` in the application folder (delete it to switch updates on again), or set the environment variable `AIGAIKAN_TRAINER_NO_UPDATE=1`.

Only one copy of the application runs at a time; a second double-click says so instead of starting a second update. If the application cannot start at all, the loading page shows the reason; the log of a start from the shortcut is `%LOCALAPPDATA%\AnomalibTrainer\logs\launcher.log`.

`%LOCALAPPDATA%\AnomalibTrainer` and `Documents\AnomalibProjects` keep their original names so that existing settings and projects are found after the rename to AIGAIKAN Trainer.

## Running from source

For development or troubleshooting, with the console and its log visible:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Console
```

Add `-NoUpdate` to skip the update check and `-NoShortcut` to start without creating a missing shortcut. Without the launcher (no loading page, no update):

```powershell
.venv\Scripts\python.exe -m app.main
```

## Managing projects

Quick Train creates a project automatically. Everything else about projects is on the right side of **Home / Projects**:

- **Current Project** – the open project's name with a coloured status badge (`Not trained`, `Completed`, `Retraining required`, `Cancelled`, `Failed`), its model, its good/defect image counts (`OK n | NG n`), when it was last opened and created (local time), and its folder. **Save Project** saves its current state; **Open Folder** shows the folder in File Explorer.
- **Latest Result** – the plain-language verdict of the newest run, with **View Results** and **Test New Images**. **Test New Images** opens the Results page ready to test new images.
- **Projects** – every project on this PC, newest first, one row each: name, model, image counts, last-opened time, folder and status badge. Click **Open** on a row (or double-click it) to switch projects; the open project is outlined and marked **Open now**. Type in **Search projects** to filter by name or folder.
  - **New Project** creates an empty project under `Documents\AnomalibProjects\<ProjectName>`.
  - **Open From Folder...** opens a project stored anywhere else; it is then remembered in the list.
  - A remembered project whose folder has been moved or deleted is shown as **Missing** with a **Remove** button. Remove only takes the entry off the list; no files are deleted.

The list is built from the projects folder (`Documents\AnomalibProjects`) plus the projects opened from other locations, which are remembered per Windows user in `%LOCALAPPDATA%\AnomalibTrainer\recent_projects.json`. Listing projects only reads each `project.json`; it never changes a project.

## CPU or GPU, and supported graphics cards

Training can run on an NVIDIA GPU or on the CPU. Choose it with **Run on** on the Home page (Simple mode) or **Device** on the Training Configuration page (Advanced mode); both edit the same project setting. The Training page shows the processor the run actually uses. Testing images (with **Check Images** on the Results page or on the Inference page) uses the device setting stored with the trained run. A run trained with **Automatic** on a PC with a GPU can also be tested on a PC without a usable GPU: the CPU does the work, more slowly, and the scores can differ slightly from those on the GPU. A run trained with **GPU** selected, or a SuperADD run with FP16 precision, needs a GPU for testing too.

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

## Taking images with a camera

The **Camera** page fills a project with OK and NG images without another program. It works with cameras of The Imaging Source and with every camera Windows offers to programs (USB webcams, capture cards, virtual cameras).

![Camera page: live picture, the two save buttons and the camera settings](docs/images/en/camera.png)

1. Open **Camera**. The page connects to the camera used last, or to the first one it finds, and shows the live picture. Another one can be chosen under **Connected camera**; **Search Again** looks for cameras plugged in later.
2. Without an open project, type the name of the part and click **Create Project**.
3. Set the picture size, and exposure and gain if necessary. Click the picture to see that spot in real size and check the focus; click again to see everything.
4. Put a good part under the camera and press **Save as OK** or the **F8** key. For a defective part press **Save as NG** or **F9**. The number of images is counted under the buttons.
5. **Train with These Images** opens the Home page with both folders already filled in. At least 4 good images are needed; 50 or more are recommended.

The last pictures are listed under the buttons. **Delete Picture** moves the selected one to the Windows recycle bin; **Paint Defect Area** opens it for [painting](#painting-defect-masks). Pictures are saved in full size without loss (PNG) in the project's folders for good training images and defect test images, with the time in the name. When the project uses a folder of yours in its place, the new pictures are added there.

**Camera settings.** Connecting never changes the camera: the values it already has stay until you change one. The important ones (exposure, gain, white balance, brightness, frame rate) are always visible; **More Settings** lists everything else the camera offers, with a search field, and **Show expert settings** adds the rarely needed ones. The settings of the newest picture are stored with the project. When they differ later, the page says which ones, and **Use the Earlier Settings** puts them back: OK and NG pictures taken with different settings teach the model the difference in brightness instead of the defect. For the same reason the page warns while an automatic function (exposure, gain, white balance) is on.

**Which pictures.** Use another part for every picture, or at least place the part again: almost identical pictures make the test result look better than it is, and the model then calls the smallest change NG, even slightly different daylight. Keep camera, light and settings the same for OK and NG.

**Which picture size.** Training uses the pictures in the size they were taken. More pixels show smaller defects but need more memory and time. Choose the smallest size in which the defect is still clearly visible; the page suggests one when the pictures are large. Measured with 50 good and 6 defect images on a PC with an 8 GB graphics card and 32 GB of memory:

| Picture size | Standard | Quick check |
| --- | --- | --- |
| 1024 x 682 | not measured | 44 seconds |
| 1536 x 1024 | 2.5 minutes | not enough memory |
| 3072 x 2048 | not finished after 9 minutes | not enough memory |

Many Imaging Source cameras offer the full view in half the size (**full view, half size**), which keeps everything in the picture. When memory runs out, the training stops with a message that says so.

**Imaging Source cameras** need the manufacturer's driver once per PC: *IC4 GenTL Driver for USB3Vision Devices*. IC Capture itself is not needed, and must not use the same camera at the same time. The camera is released as soon as another page is opened.

### Checking the live picture with the trained model

After training, the model can judge what the camera sees now: put a part under the camera and read the answer on the picture.

1. Click **Test with the Camera** beside the pictures on the Results page, or **Start Live Check** below the live picture on the Camera page.
2. The model is loaded; the live picture goes on meanwhile. This took 20 to 30 seconds on the development PC.
3. Every picture then carries **OK** or **NG** and a frame in the same colour. The coloured spots are the heat map: they show where the model sees something unusual (**Show heat map** hides them). The bar below shows how close the score is to the threshold, which is always in the middle.

![Live check: verdict, heat map and score on the picture of the camera](docs/images/en/live_check.png)

- The run shown on the Results page is used, with its threshold, inspection region and preprocessing. To try another one, open that run first.
- The verdict always belongs to the picture it is shown on. A slow model therefore shows fewer pictures per second; the line below the picture says how many (measured on the development PC: about 2 per second with **Standard** at 1536 x 1024, about 30 with **Quick check** at 256 x 256). The exact time per image: [Speed Test](#testing-the-speed-on-this-pc).
- The camera has to deliver the picture size the model was trained with. When it does not, the page names the size; the check starts by itself once it is chosen. Use the same light and camera settings as for the training pictures.
- The model knows only good parts in the place where they were photographed. A hand, an empty table or a shifted part is NG as well.
- Pictures can be saved during the check. A good part that was judged NG by mistake is worth keeping: press **Save as OK** and train again.

This is for trying a model, not for inspecting production: nothing is counted, sorted out or sent to a PLC. Training and other tests cannot use the model at the same time; the check ends when another page is opened.

## Dataset page

The Dataset page (Advanced mode) has one tab per group of images and a **Check** tab:

| Tab | Folder | Needed |
| --- | --- | --- |
| Good · Training | `ok_train` | Required |
| Good · Threshold | `ok_validation` | Optional |
| Defect · Threshold | `ng_validation` | Optional |
| Good · Final test | `ok_test` | Optional |
| Defect · Final test | `ng_test` | Recommended |
| Defect masks | `masks` | Optional |

![Dataset page: a folder tab with its folder card and the image explorer](docs/images/en/dataset.png)

Every tab shows an OK or NG mark and what its folder holds (`60 images`, or `Optional · Not selected`). Click a tab, then:

1. Read the sentence that says what the folder is used for.
2. Click **Select Folder**. **Import Mode** above the card decides whether the images are copied into the project or used where they are.
3. Look at the images in the explorer under the card: thumbnails on the left, the selected image large on the right with its file name and size. On the defect tabs the detail also says whether a mask was found for the image, and **Paint Defect Area** opens it for painting. Type in the search box to find a file; **Refresh** reads the folder again.

**Validate Dataset** checks all folders and opens the **Check** tab: one sentence with the number of errors and warnings, how many images go to training, to threshold calibration and to the final test, and the list of problems. The Check tab itself shows `No problems`, `3 warning(s)` or `2 error(s)`. **Clear Dataset Selection** removes every folder choice from the project (the image files are not deleted).

![Dataset page: the Check tab after Validate Dataset](docs/images/en/dataset_check.png)

## Dataset folder meanings

- `ok_train`: required normal images used to train the model.
- `ok_validation` and `ng_validation`: optional explicit calibration images. When absent, the application derives a deterministic calibration partition from the available held-out images.
- `ok_test` and `ng_test`: final held-out test images. If `ok_test` is absent, the application reserves a deterministic normal holdout from `ok_train` before training. `ng_test` is optional for normal-only operation.
- `masks`: optional pixel-level masks for anomalous images. A missing or unselected mask folder never blocks training, and neither does a folder with masks for only some of the images.

The application hashes every selected source image and rejects duplicates across training, calibration, and final-test partitions. Each run copies its exact deterministic split into `dataset_snapshot`; source folders are never moved, renamed, or modified.

### Painting defect masks

A mask marks where the defect is. Masks can be imported (the **Defect masks** tab) or painted: **Paint Defect Area** on the Camera page, the Image Explorer and the defect tabs of the Dataset page, or **Paint Masks** on the **Defect masks** tab.

![Painting the defect area of an NG image](docs/images/en/mask_painter.png)

- **Brush** (B) paints with the left mouse button, **Outline and Fill** (O) fills the area you draw a line around, **Eraser** (E) removes. The wheel zooms, the right button moves the picture, Ctrl + wheel changes the brush size.
- **Next** goes to the next NG image. Every picture is saved when you leave it; a tick in the list marks the pictures that have a mask. **Clear All** removes the mask of a picture.
- Masks are stored as `<image name>_mask.png` in the project's mask folder, black with a white defect, in the size of the image. An imported mask is copied to the project's `mask_backups` folder before it is changed.

**What masks are for.** The models learn from good images only, so masks do not change the training. They answer another question: does the model look at the right place? The Results page shows **Right place found: 7 of 7 painted defects** under the final-test outcome: the strongest point of the heat map lies on the painted area, or at most 2 % of the picture beside it. Hover over the sentence for the pixel AUROC. Masks can be painted after training too; the result appears at once, without training again. NG images without a mask are left out of this count and named.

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

Profiles use RGB `uint8` input/output in the fixed [0, 255] range, preserve rectified dimensions, and serialize a strict ordered operation list:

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

Available color modes are Preserve RGB and BT.601 grayscale replicated to three identical channels. Smoothing supports None, Box Blur, Gaussian Blur, and Median Blur with curated Reflect or Replicate borders. Gaussian is the recommended interactive choice, but None remains the compatibility default; blur can suppress fine texture and weaken defects below its scale. Disk opening is grayscale erosion followed by grayscale dilation using an elliptical kernel with diameter 2r + 1. Select a disk larger than expected fiber thickness but smaller than the smallest important defect. Optional operator-supplied fiber, defect, and pixels-per-millimetre values produce only evidence-based warnings and physical disk metadata; the application never estimates them from Good images.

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

1. Select the good-image folder and, when available, genuine defect folders on the tabs of the Dataset page.
2. Optionally select the mask folder on the **Defect masks** tab.
3. Click **Validate Dataset** and read the **Check** tab.
4. Choose a model with a lifecycle status appropriate for the work. Training-validated models are preferred; experimental models require local acceptance evidence.
5. Start training from the Training page.

![The Training page during a run](docs/images/en/training.png)

The supported profiles are fixed and use Anomalib-native preprocessing: PatchCore uses `wide_resnet50_2`, `layer2`/`layer3`, coreset ratio `0.1`, nine neighbors, batch size 8, and one epoch; PaDiM uses `resnet18` with `layer1`/`layer2`/`layer3` and one epoch; Dinomaly-DINOv2 uses `vit_base_patch14_reg4_dinov2`; and Dinomaly-DINOv3 uses `vit_base_patch16_dinov3.lvd1689m`. Both Dinomaly profiles use decoder depth 8, bottleneck dropout 0.2, context recentering disabled, and an automatic budget of max(5000, ⌈training images / batch size⌉) optimizer steps unless an explicit advanced override is saved. Dinomaly-DINOv3 uses Anomalib's `448x448` resize with a `384x384` center crop, because its 16-pixel patch grid requires dimensions divisible by 16. The application does not impose a global image-size preprocessor override.

### SuperADD backbones and precision

SuperADD has a dedicated **SuperADD Settings** group. It exposes only the installed, curated DINOv3 `timm` backbones: Small, Small+, Base, Large, and Huge+. New selections persist their exact `timm` identifier and SuperADD precision (`float32` or CUDA-only `float16`) in the project and every completed run. Historical configurations that do not contain SuperADD fields continue to use the existing Huge+ `float32` profile, automatic feature layers, patch size `448`, overlap `16`, score quantile `0.001`, and the unchanged Anomalib memory-bank default.

Small is the fastest candidate, Small+ is the recommended real-time candidate, Base is a balanced quality/latency candidate, Large is slow, and Huge+ is the current/reference configuration and is expected to be very slow. Changing the SuperADD backbone or precision requires retraining and recalibration. Never copy a threshold between different backbone or precision runs: its score distribution is run-specific. SuperADD external tiling remains disabled and native top-0.1% anomaly-map aggregation remains unchanged.

Use this controlled experiment on the same inputs, ROI, preprocessing profile, padding, automatic feature layers, patch size, overlap, memory-bank default, and seeds:

1. Huge+ FP32 reference.
2. Base FP32.
3. Small+ FP32.
4. Base FP16 on CUDA.
5. Small+ FP16 on CUDA.

Retrain and recalibrate each run before comparison.

Threshold calibration always uses held-out calibration predictions, never final-test predictions. Automatic calibration uses labeled F1 when genuine held-out OK and NG samples exist; otherwise it uses normal-only conformal calibration at the selected normal false-reject target (default 0.5%). When labeled calibration selects a threshold, the threshold is placed halfway into the empty score gap directly below it rather than exactly on the lowest calibration defect score. The calibration decisions and calibration metrics are identical; the change only gives unseen defects that score slightly lower than the weakest calibration defect a margin. Normal-only calibration establishes an operating point, not universal defect detection. The legacy maximum-score method is explicitly marked as conservative; synthetic anomaly calibration is unavailable until a dedicated generator can provide honest provenance.

Every prediction records its raw model score separately from its Anomalib-postprocessed score and map. Calibration and operational image thresholds apply only to the declared decision-score semantic and use `score >= threshold`. Raw scores are preserved for provenance and are not clamped into the postprocessed [0, 1] domain. SuperADD retains its native top-0.1% score aggregation and internal patching; its operational score semantic is recorded explicitly and its native normalized values remain provenance only.

For preprocessing contract v3, overlapping external tiles are feather-blended and the image decision score is calculated from the reconstructed valid-ROI map. Legacy v2 keeps its original maximum-overlap reconstruction behavior. SuperADD does not allow external tiling: its native patching and top-0.1% mean score aggregation are retained. Its native normalization and percentile thresholds are fitted from held-out OK validation images only; the application still performs its own post-fit calibration on all held-out evidence.

Every completed run records `dataset_manifest.json`, `calibration_manifest.json`, `final_test_manifest.json`, `config.json`, `environment.json`, `inspection_region.json`, `run_manifest.json`, `results.json`, final-test `predictions.csv`, and an immutable `evaluation_revisions` record. The run manifest identifies the Anomalib-selected checkpoint by path and SHA-256 hash and stores threshold method, value, revision, calibration manifest hash, sample counts, operating target, observed false-reject rate, score-distribution evidence, and fixed-ROI provenance. Inference and export reject runs whose canonical checkpoint, threshold, or inspection ROI metadata is missing, mismatched, or changed.

Before staging a run snapshot, deterministic model-ready image tiles are cached under the project `prepared_data_cache` directory. Each immutable entry is keyed by source SHA-256 and the resolved preprocessing-plan SHA-256, and records tile checksums and expected RGB dimensions. Invalid or corrupt entries are discarded and rebuilt before use; each run records cache hit, miss, and rebuild counts in its metrics and manifest. Run snapshots remain independent copied files for reproducibility. Delete `prepared_data_cache` while no training job is active to reclaim its storage; it will be rebuilt on the next run.

## Reading the results

The Results page opens on the **Graphs** tab, directly under the one-line verdict:

![Results page: the graphs on the left, Check Images on the right](docs/images/en/results.png)

- **Final-Test Scores** – a histogram of the anomaly scores of the final-test images, good images in teal and defect images in red, with the decision threshold as a dashed line. Everything right of the line is judged NG. The model separates well when the two colours do not overlap; a good bar right of the line is a false alarm and a defect bar left of it is a missed defect. Hover a bar for its score range and counts.
- **Final-Test Outcome** – four tiles: good images passed, defects detected, false alarms and missed defects, each as `count / total`. A tick means that number is as good as it can be; a cross marks a real problem.
- **Right place found** – for final-test NG images with a [defect mask](#painting-defect-masks): on how many of them the strongest point of the heat map lies on the painted defect.
- **Detection Curve (ROC)** – detection rate against false-alarm rate over every possible threshold, with AUROC (1.0 = fully separated, 0.5 = chance) and a dot at the current threshold.

The graphs are drawn from the predictions stored with the run (or with the selected threshold revision); nothing is re-evaluated. Without defect images in the final test the defect tiles stay empty, the ROC curve is replaced by an explanation, and the page says that defect detection is not measured.

The **Overview** and **Detailed Results** tabs show:

- a one-line verdict at the top (`PASS`, `FAIL`, `NOT VERIFIED` or needs review) with the number of defects detected and good images passed in the final test. The same text is shown on the Home page. It summarises the recorded quality status; it is not a factory qualification.
- final-test predictions with source path, dataset role, ground truth, prediction, score, threshold, and correctness
- factory quality metrics including NG tested/detected/missed, NG detection rate, escape rate, false-reject count/rate, and the complete OK/NG confusion matrix when genuine NG test data exists
- threshold method, revision, calibration counts, normal false-reject target/observation, and observed score quantiles
- an active, immutable image/pixel threshold revision. Creating a revision regenerates labels, masks, contours, and visual artifacts from saved postprocessed continuous maps without running a model. Original `results.json` and final-test artifacts remain unchanged. `active_threshold_revision.json` selects a checksummed revision; the revision CSV and artifact directory are stored under `threshold_revisions`.
- anomaly maps rendered with a fixed unit-interval color transform. The continuous map is retained unchanged, valid-ROI masks are saved with it, and padded or invalid pixels remain transparent in heatmaps and unchanged in overlays.
- `NOT VERIFIED` and the prominent warning `NO GENUINE NG TEST DATA. DEFECT-DETECTION PERFORMANCE HAS NOT BEEN VERIFIED.` when no genuine NG final-test data exists. NG detection, escape, AUROC, precision, recall, and F1 are then `NOT MEASURED`.
- filterable result rows plus CSV/JSON export and result-folder access. **Explore Images** opens the [Image Explorer](#image-explorer) on the final-test images, and **Compare Models** opens the [comparison page](#comparing-models).

AUROC and F1 are supplementary ranking metrics. An escaped NG is always treated as the primary quality failure.

### Checking images and testing new ones

**Check Images**, beside the graphs, shows what the trained model said about each image, so the result can be checked and the model tried on new parts without leaving the Results page.

- **Final-test images** – the images the run was tested with. Mistakes (false alarms and missed defects) come first, then the other images from the highest anomaly score down. Each thumbnail shows the model's decision (OK or NG) and a ✓ or ✕ for whether it matched the ground truth.
- **Original**, **Heat map**, **Overlay** – what the large picture shows. The chosen view is kept when another image is selected. Below the picture are the decision, the score and the threshold, and for a final-test image whether it was **Correct**.
- **Test an Image...** and **Test a Folder...** – run the trained model on new images. An image or a folder can also be dropped on the viewer. The list switches to **New images** and fills as the model judges each image; the line under the buttons shows the progress and ends with the number of OK and NG images. Loading the model takes some seconds before the first image (about 10 seconds on the development PC). **Stop Test** stops a test.
- **Test with the Camera** – opens the Camera page and judges the [live picture](#checking-the-live-picture-with-the-trained-model).

![Check Images after testing a folder of new images](docs/images/en/viewer.png)

New images have no ground truth, so only the model's decision is shown, never right or wrong. They are judged with the model, threshold, inspection region and preprocessing of the displayed run, and the results are saved in the run folder under `inference\YYYY-MM-DD_hh-mm-ss`, as a test on the Inference page is. They stay in the list until another run is displayed. A test is refused while a model is being trained, when the inspection region was changed after training, or when the run folder is incomplete; the reason is shown under the buttons. Starting a training run stops a running test. The Inference page is still there for exporting test results (CSV, NG images), the threshold preview and the benchmark.

### Testing the speed on this PC

The **Speed Test** tab of the Results page answers one question: is this model fast enough on this PC? It uses the displayed run, its final-test images and the processor the run is set to, so there is nothing else to select.

1. Enter the **Target speed**: how many images per second your line needs. The text beside it shows how much time that leaves for one image (10 FPS = 100 ms).
2. Choose the **Test length**. 30 seconds answer the question; 2 or 10 minutes also show whether the PC stays fast when it gets warm or other programs run.
3. Click **Start Speed Test**. The test first measures the time per image without pauses, then hands over images at the target speed, one at a time as a camera does, and counts how many are judged before the next one arrives.

![Speed Test: the answer, four numbers and the time needed for each image](docs/images/en/speed_test.png)

| Answer | Meaning | What to do |
| --- | --- | --- |
| Fast enough | every image was judged in time, with at least 20 % of the time to spare | nothing |
| Just fast enough | every image was judged in time, but with almost no reserve | use the lower speed the answer names, or a faster model |
| Not steady | a few images (up to 5 %) were late or skipped | close other programs and test again; a line must not lose images |
| Too slow | the model cannot keep this speed | use the speed the answer names, or try a faster model on [Compare Models](#comparing-models) |

- **Time per image (typical)** and **Slowest image** – how long the model worked on one image, from the image in memory to the decision.
- **Judged in time** – images finished before the next one arrived. An image is late when it was not, and skipped when newer images were already waiting.
- **Highest steady speed (estimate)** – what this PC can probably keep with 20 % of the time to spare. It changes a little from test to test; confirm a speed by testing at it.
- **Time needed for each image** – one bar per image (or per short stretch, showing its slowest image). The dashed line is the time available; red bars are late or skipped images.

Camera exposure, image transfer, PLC and saving files are not included, and the production application has its own overhead: plan a reserve for them. Close other programs before testing. The newest result is stored with the run (`benchmarks` folder) and shown again when the run is opened, with the processor and date it was measured with; a result from another graphics card is marked. Training, testing images and the speed test exclude each other, because sharing the GPU would make the times wrong. On a PC without a usable GPU the test measures the speed of the CPU, also for a model that was trained on a GPU with **Automatic**.

## Image Explorer

The **Image Explorer** page shows every image of the open project as a thumbnail.

![Image Explorer: thumbnails with OK/NG badges and the selected image as an overlay](docs/images/en/explorer.png)

- **OK / NG badge** – the ground truth: the folder the image was put in (good folders are OK, defect folders are NG).
- **✓ / ✕ mark** – for images in the final test of the displayed run: whether the model's decision matched the ground truth.
- **Filters** – ground truth (good / defect), how the displayed run used the image (training, threshold calibration, final test, not used) and result (correct, false alarm, missed defect, not tested), plus a file-name search. The line above the thumbnails counts good, defect, tested, false-alarm and missed images.
- **Selected Image** – the large preview with **Original**, **Heat map**, **Overlay** and **Defect mask** views (a view is disabled when the image has no such file), and below it the file, folder, ground truth, use, model decision with score and threshold, result and image size. **Open Image Folder** shows the file's folder in File Explorer.

A defect mask is matched by name: `image.png` or `image_mask.png` in the masks folder. Use and results come from the run shown on the Results page (its frozen `dataset_manifest.json` and stored predictions); before any training only the ground truth is known. Thumbnails are loaded in the background, so large folders stay responsive. The page only reads files; it never changes or moves an image.

## Comparing models

The **Compare Models** page answers "which model works best on my parts?".

![Compare Models: bar charts and the list of runs](docs/images/en/compare.png)

1. **Train Models to Compare** – tick the models and click **Train Selected Models**. They are trained one after another on the project's images with the same split, threshold settings and acceptance limits; only the model changes. **Stop After Current Model** drops the models that have not started. A model that cannot be trained is skipped and named at the end. When the comparison finishes, the project's own model setting is put back.

| Model | Notes |
| --- | --- |
| PaDiM | trains in seconds, also on CPU; a good baseline |
| PatchCore | strong accuracy, needs more memory |
| SuperADD (DINOv3 Small+) | the Standard Quick Train model; Torch export |
| SuperADD (DINOv3 Base) | the High accuracy Quick Train model; slower |
| AnomalyDINO | experimental in this application |
| EfficientAD | trained over many epochs: much slower; downloads reference data the first time |
| Dinomaly (DINOv2) | thousands of training steps: expect a long run |

2. **Compare Results** – the ticked runs (by default the newest run of each model) are drawn as four bar charts: defects detected, false alarms on good images, training time and inspection time per image. Below the charts every completed run of the project is listed with its defects detected, false alarms, AUROC, training time, inspection time and verdict; tick or untick a row to change what is compared. The inspection time shown here is a rough value from the final test that includes loading and saving files; the exact time comes from the [Speed Test](#testing-the-speed-on-this-pc).

A banner states whether the comparison is fair: the ticked runs must have used the same images, the same split, the same inspection region and the same project preprocessing settings (compared through the hashes stored with each run). Runs that differ are still shown, with a warning. A value that was not measured (for example defect detection without defect images) is shown as **Not measured**, never as zero.

**Use This Model** makes the selected run the project's model: it is shown on the Results page, used by Test New Images and export, remembered when the project is reopened, and its model becomes the one trained next time. A run trained with a different inspection region or preprocessing than the project has now cannot be chosen. Training a model again afterwards shows the new run.

The numbers come from each run's final-test images. Choosing a model because it scored best on them uses the final test for a development decision, so confirm the chosen model on new images that no model has seen before relying on it (see `docs/TRAINING_CORRECTNESS.md`).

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

The embedded `decision` object is authoritative for the image decision. It is independent from Anomalib's embedded thresholds and uses the unchanged rule `score >= threshold -> NG`. Thresholds are finite but are not restricted to [0, 1] because SuperADD distance scores may legitimately exceed one:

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

The raw input boundary is explicit: a `numpy.uint8` Mono8 frame uses `HW` layout and is converted with `cv2.COLOR_GRAY2RGB`; color uses `HWC` with exactly three channels in declared `RGB` order. The canonical internal representation before ROI/preprocessing is always RGB `uint8` in [0, 255]. The loader never infers BGR/RGB from array shape, normalizes raw input outside the saved contract, or accepts floating tensors from a camera caller.

Since version 0.7.1 the section `runtime` of `deployment.json` records what else the model depends on: the PyTorch setting `float32_matmul_precision` that was active when the export was checked, and the versions of anomalib, torch, torchvision, timm, numpy and opencv that wrote `model.pt`. The loader runs the model with this setting and then restores the setting of the program. Without it a SuperADD package gave scores that differed by 0.0003 on the same GPU. Packages exported earlier do not have this section and stay valid; for them a program must set `torch.set_float32_matmul_precision("high")` itself when it runs a SuperADD model on a GPU, or the model is exported again. The versions are information: the loader does not refuse a package because of them.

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

This is a tool for engineers who need the time of every processing step of a SuperADD model. To find out whether a model is fast enough for a line, use [Speed Test](#testing-the-speed-on-this-pc) on the Results page; it works for every model.

The **Industrial Inference Benchmark** section on the Inference page launches a separate process, so the GUI remains responsive. It loads a completed SuperADD checkpoint once, keeps it resident, uses `model.eval()` and eager `torch.inference_mode()`, and measures batch size one. This is a checkpoint benchmark only, **not** a validated deployment export and it does not change any export-support status.

`camera-equivalent` preloads sorted source images as RGB `uint8` arrays before warmup. It measures from an available camera frame in RAM and explicitly excludes file decode, camera exposure/transport, PLC, and actuator latency. `file-end-to-end` decodes each source once per measured frame, reports decode separately, and includes it in file-source end-to-end latency. Neither mode saves PNGs, masks, heatmaps, overlays, NPZ files, or CSV rows in its timed production path.

The result reports P50/P95/P99, mean, standard deviation, min, and max for each measured phase. Industrial pass/fail uses P95 end-to-end compute latency with the selected reserve, not model-forward timing alone:

```text
allowed compute budget [ms] = (1000 / target FPS) x (1 - reserve percent / 100)
```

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
powershell -ExecutionPolicy Bypass -File scripts\build.ps1
```

## Creating the installer

```powershell
iscc installer\AnomalibTrainer.iss
```

## Offline installation

Pretrained backbone weights are downloaded from the Hugging Face hub into the user's cache (`%USERPROFILE%\.cache\huggingface\hub`). The installer fetches the weights of the Standard and Quick check models; to fetch every model offered by Quick Train and PatchCore as well:

```powershell
.venv\Scripts\python.exe scripts\download_weights.py --all
```

For a PC without internet access, run this on a connected PC with the same installation and copy the cache folder to the same location on the target PC. A PC that is offline also cannot update itself; it starts the installed version.

## Common errors

### The camera is not found or cannot be opened

- close IC Capture and every other program that uses the camera, then click **Search Again**
- Imaging Source: install *IC4 GenTL Driver for USB3Vision Devices* from the manufacturer and plug the camera in again
- a virtual camera (for example OBS) offers a picture only while its program sends one
- no picture although the camera is connected: set **Trigger Mode** to Off under **More Settings**

### There is not enough memory to train with large pictures

- see the table in [Taking images with a camera](#taking-images-with-a-camera): choose a smaller picture size, or the **Standard** model
- a smaller [inspection region](#fixed-inspection-region) needs less memory as well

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

- run `.venv\Scripts\python.exe scripts\download_weights.py --all`; it lists each model and whether its weights are ready
- if internet access is blocked, download the weights on a connected PC and copy `%USERPROFILE%\.cache\huggingface\hub` to the same location on this PC

### The application does not start from the shortcut

- read the reason on the loading page, then `%LOCALAPPDATA%\AnomalibTrainer\logs\launcher.log`
- run `powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Console` to see the log while it starts
- double-click `Install AIGAIKAN Trainer.bat` to repair the installation; projects are not touched
- if the desktop shortcut is missing or points to a Python that no longer exists, double-click `Start AIGAIKAN Trainer.bat` (it recreates the shortcut and starts the application) or `Create AIGAIKAN Trainer Shortcut.bat`

### PyTorch DLL issues

- double-click `Install AIGAIKAN Trainer.bat`: it checks the Visual C++ runtime and repairs the packages
- rerun `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Backend cpu` or replace `cpu` with `cuda`
- a damaged `.venv` folder is built again by `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Recreate`
- do not mix CPU and CUDA PyTorch builds in one environment; uninstall `torch` and `torchvision` before switching backends
- PySide6 6.7.2 ships an older `msvcp140.dll` than PyTorch 2.14 needs. `app/runtime_libraries.py` loads the newest installed copy when the `app` package is imported, so always start the application through the shortcut, `scripts\run.ps1`, `python -m app.launcher` or `python -m app.main`. A script that imports PySide6 before `app` can fail with `WinError 1114` on `c10.dll`.

## Developer architecture

- `app/models`: typed dataclasses for project, dataset, config, predictions, and runs
- `app/core`: project management, validation, parsing, settings, environment inspection
- `app/services`: Anomalib, export, image, and visualization abstractions
- `app/workers`: separate worker entrypoints for training and inference
- `app/ui`: Qt Widgets pages inside a `QMainWindow` shell
- `app/ui/styles.py`: dark and light themes in the visual language of the HKAI AIKENSA trainer (the light sheet is derived from the dark one); `app/ui/window_chrome.py`: Windows title-bar theming
- `app/ui/pages/dataset_page.py`: the Dataset page (folder tabs, folder card, image explorer, Check tab); it shows what `MainWindow` gives it and never reads a folder itself
- `app/core/training_presets.py`: the Quick Train presets; `app/core/settings_manager.py`: saved UI preferences
- `app/runtime_libraries.py`: C++ runtime preload required by PyTorch on Windows
- `app/core/project_library.py`: read-only project summaries for the Home page list; `app/core/hardware.py` and `app/workers/hardware_probe.py`: GPU compatibility rule and the start-up hardware check
- `app/ui/theme_icons.py`: the sun and moon theme symbols; `app/ui/elided_label.py`: path labels that shorten instead of clipping
- `app/launcher.py`: what the shortcut starts (loading page, update, hand-over to `app/main.py`); `app/core/updater.py`: the fast-forward-only self-update; `app/core/environment.py`: `.venv` and the move from Conda; `app/ui/loading_page.py`: the loading page
- `scripts/setup.ps1`, `scripts/run.ps1`, `scripts/create_shortcut.ps1`, `scripts/common.ps1`: installer, starter and shortcut scripts behind the three `.bat` files
- `app/core/result_charts.py` and `app/ui/charts.py`: the numbers behind the result graphs and the chart widgets
- `app/core/image_explorer.py` and `app/ui/pages/explorer_page.py`: the Image Explorer
- `app/camera/`: cameras for collecting images (`imaging_source.py`, `directshow.py`, the thread `worker.py`, saving in `capture.py`); `app/ui/pages/camera_page.py`: the Camera page
- `app/core/live_check.py` and `app/workers/live_check_worker.py`: the live picture judged by a trained model in a process of its own (pictures and heat maps in shared memory)
- `app/core/mask_store.py`, `app/core/mask_evaluation.py` and `app/ui/mask_editor.py`: storing and painting defect masks, and checking that the model looks at the right place
- `app/core/result_viewer.py` and `app/ui/result_viewer.py`: Check Images on the Results page; `MainWindow` runs the model for it with its own `InferenceController`
- `app/core/speed_test.py`, `app/core/frame_inference.py`, `app/workers/speed_test_worker.py` and `app/ui/speed_test_panel.py`: Speed Test on the Results page (rules and clock, judging one frame in memory, the worker process, the tab)
- `app/core/model_comparison.py` and `app/ui/pages/compare_page.py`: the model list, fairness check and page for comparing models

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
