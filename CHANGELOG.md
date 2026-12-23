# Changelog

## 0.8.0

### Live check: the trained model judges the picture of the camera

- **Start Live Check** below the live picture on the Camera page, or **Test with the Camera** beside the images on the Results page: every picture gets OK or NG, a frame in that colour, the heat map and the score against the threshold. The model, threshold, inspection region and preprocessing are those of the run shown on the Results page
- a verdict is only ever shown on the picture it was given for. The model runs in a process of its own, so the window and the camera do not wait for it
- the model is checked with a picture of the camera before the first verdict: the score has to agree with the normal inference route, otherwise the check refuses to start
- when the camera delivers another picture size than the model was trained with, the page names the size and continues by itself once it is chosen
- for trying a model, not for inspecting production: nothing is counted or sent anywhere. Training and the other tests exclude it; leaving the page ends it

### Installation in .venv; Conda is not used any more

- the installer always creates the `.venv` folder in the application folder, from a standard Python 3.11. It offers to install Python 3.11 and Microsoft's Visual C++ runtime when they are missing (Conda brought its own copies)
- a PC installed with Conda has to be moved once. The application asks at the start (**Move Now** / **Later**); `Install AIGAIKAN Trainer.bat` does the same. Projects, trained models and settings stay. The Conda environment keeps working until then and is never deleted automatically; the installer shows the command
- an interrupted installation is continued by the next one, and an unfinished `.venv` is never used to start the application
- removed: the installer options `-EnvironmentName` and `-EnvironmentType`, and `environment.yml`. `-PythonPath` names the Python 3.11 to use

### Fixed

- closing the application after a generic camera (webcam, virtual camera) had been searched for could end in a crash (access violation), and the installer could report INSTALLATION FAILED after everything had been installed for the same reason. The library for generic cameras closed Windows' COM on the wrong thread

## 0.7.2

### timm has a fixed version

- `timm==1.0.32` is now part of the fixed packages. Exported models refer to classes of timm, but Anomalib asks for it without a version, so PCs installed on different days could have different ones and export models that do not fit the inspection application. 1.0.32 is the version used on the development PC so far; the inspection application fixes the same one
- a PC set up with the installer checks its packages once at the next start and changes timm if it has another version. Trained models, scores and settings are not touched
- a test makes sure that every library an exported model depends on has a fixed version in all installation variants

## 0.7.1

### Exported models bring their GPU setting and library versions along

- `deployment.json` has a new, optional section `runtime`: the PyTorch precision setting under which the export was checked, and the versions of anomalib, torch, torchvision, timm, numpy and opencv that wrote `model.pt`
- **fix:** another program that opened an exported SuperADD model on the GPU got scores that differed by 0.0003 from the trainer, three times the allowed difference, because the trainer uses a precision setting the package did not mention. The package loader now applies the recorded setting while the model runs and restores the program's own setting afterwards; the scores are then identical
- packages exported earlier stay valid and are read as before. Export a model again to give it the record; `model.pt` itself does not change
- contract version, thresholds, score meaning, preprocessing and the AIGAIKAN target gates are unchanged

## 0.7.0

### Camera page: take OK and NG images in the application

- new **Camera** page, also in Simple mode, right after Home. Live picture, **Save as OK** (F8) and **Save as NG** (F9), the number of images taken and the last pictures; **Train with These Images** leads to Quick Train with both folders filled in. Without a project it asks for the name of the part and creates one
- cameras of The Imaging Source through the manufacturer's library (IC Imaging Control 4): picture size, exposure, gain, white balance and every other setting the camera offers, with a search and an expert level
- generic cameras (USB webcams, capture cards, virtual cameras) through DirectShow: every picture format and every control the driver offers
- connecting never changes a camera. The settings of the newest picture are stored with the project (`camera.json`); the page points out settings that differ from the earlier pictures and can put them back, and warns about automatic functions that are on and about pictures too large to train quickly
- pictures are saved in full size without loss and never overwritten; a folder that uses `capture_metadata.csv` gets a row for each new picture
- the camera is held only while the page is on screen

### Paint defect masks

- **Paint Defect Area** (Camera page, Image Explorer, defect tabs of the Dataset page) and **Paint Masks** (Defect masks tab) open a painter for all NG images: brush, outline and fill, eraser, zoom, undo. Every picture is saved when it is left. Imported masks can be changed; the original is kept in `mask_backups`
- the Results page says whether the model looks at the right place: **Right place found: 7 of 7 painted defects**. It compares the stored heat maps with the masks, so masks can be painted after training, without training again. Masks change neither the training nor the threshold

### Fixed

- masks for only some of the NG images stopped training with an error from Anomalib. They are now accepted; Anomalib gets masks only for groups in which every NG image has one
- the dataset check matched masks by part of the name, so `part_1` could be given the mask of `part_10`. It now uses the same exact names as training
- **Quick check** (PaDiM) needed far more memory than necessary: pictures of 768 x 512 used up the 16 GB that were free. Its statistics are now computed in portions; the trained model and all scores are identical, bit for bit
- when training fails because memory ran out, the message says so and what to do, instead of only "Training failed"

### New packages

- `imagingcontrol4` 1.6.0.3579 (The Imaging Source, under the manufacturer's licence) and `comtypes` 1.5.0. They are installed by the update at the next start. Imaging Source cameras also need the manufacturer's driver once per PC

### Models trained on a GPU open on a PC without one

- **fix:** a run trained on an NVIDIA GPU with **Automatic** could not be opened on a PC without a usable GPU ("Attempting to deserialize object on a CUDA device..."). Anomalib's checkpoint loader puts every tensor back on the device it was saved from; when the run is opened on the CPU, the tensors are now restored there. This covers testing images (Results and Inference pages), the speed test and reevaluating a run on new images
- unchanged: scores on the GPU, thresholds, the SHA-256 check of the checkpoint and safe (weights-only) loading
- scores on the CPU can differ slightly from those on the GPU: at most 0.0006 for the PaDiM, PatchCore and SuperADD runs of the demo project, with the same decisions
- still needs a GPU: a run trained with **GPU** selected, and SuperADD with FP16 precision. Exporting a SuperADD run that was scored on a GPU can still fail without one (as before): the model loads, but the export check allows a score difference of only 0.0001

## 0.6.0

### Speed Test: is the model fast enough on this PC, and does it stay fast enough?

- new **Speed Test** tab on the Results page, right after Graphs, for every model and in Simple mode. Enter a target FPS, choose a test length (30 seconds, 2 or 10 minutes), press one button. The model, its images and the processor come from the displayed run
- two measurements in one test: the time per image without pauses, then images arriving on a fixed clock at the target rate, as from a triggered camera. Counted are the images judged before the next one arrives; later ones are late, and images overtaken by newer ones are skipped
- one sentence as the answer (fast enough / just fast enough / not steady / too slow, with the speed this PC can keep), four numbers and a graph of the time for each image against the time available. A single late image is never called steady
- the timed computation is checked at every start: it must reproduce the score of the normal inference route for a reference image, otherwise the test refuses to give a time
- the result is stored with the run and shown again with its processor and date; a result from another graphics card is marked. Speed test, training, image tests and the benchmark exclude each other, because sharing the GPU would falsify the times

### Fixed

- the **Benchmark** tab of the Inference page (Advanced mode) stopped with an error since the update to Anomalib 2.9.1 (0.2.0): it ran the model's preprocessing and normalization twice. It now uses the same one-frame computation as the speed test and reproduces the stored scores. It also uses the same GPU setting as training and inference; without it its times were about 20 % too long
- **Compare Models** says that its inspection time per image is a rough value that includes loading and saving files (104 ms for a model that needs 42 ms), and where to get the exact one

### Known limitation (not new; fixed after 0.6.0, see above)

- a model trained on a GPU could not be loaded on a PC without a usable GPU. This concerned testing images as well

## 0.5.0

### Check Images: see the result and test new images on the Results page

- the Results page has a small viewer, **Check Images**, beside the graphs. It shows each final-test image as the model judged it (original, heat map, overlay; decision, score, threshold, correct or not), with the mistakes first. Nothing is recomputed: it shows the predictions stored with the run (or with its active threshold revision)
- **Test an Image...** and **Test a Folder...** run the trained model on new images right there, also by dropping an image or folder on the viewer. Each image appears as soon as it is judged, with a progress line and, at the end, the number of OK and NG images. The model runs in a worker process, as on the Inference page, so the window stays responsive; it uses the model, threshold, inspection region and preprocessing of the displayed run and stores the results in the run folder under `inference\`. Tested images have no ground truth, so only the decision is shown
- **Test New Images** on the Home page now opens the Results page ready for this, instead of the Inference page. The Inference page stays for CSV and NG-image export, the threshold preview and the benchmark
- a test is refused, with the reason under the buttons, while a model is being trained, when the inspection region was changed after training or when the run folder is incomplete; starting a training run stops a running test. A worker that ends without its completion message is shown as failed, never as finished
- on a window narrower than about 1140 px (for example 1280 x 800) the viewer moves below the graphs instead of squeezing both
- measured on the development PC (RTX 5060) with the demo project: 5 images tested in 14 to 20 s, of which about 11 to 15 s is loading the model
- documentation: new section "Checking images and testing new ones" in both READMEs, new pictures `results.png` and `viewer.png`

## 0.4.2

### Documentation in Japanese and English

- the GitHub front page (`README.md`) is now in Japanese; the English page is `README.en.md`. Each has a link to the other language at the top
- new illustrated manual `docs/manual.html`: opens in Japanese, switches to English with one click (staying in the section being read), has a table of contents, light and dark display, pictures that enlarge on click, and prints cleanly (use the browser's **Print → Save as PDF** for a PDF). It needs no internet access. It is generated from the two front pages by `scripts/build_manual.py`, so the manual and the front pages always say the same thing; `python scripts/build_manual.py --single-file manual.html` writes one file with the pictures inside, to send by e-mail
- the placeholder screenshot list is replaced by real pictures of the application, in both languages (`docs/images/ja`, `docs/images/en`): loading page, Home with Quick Train, Dataset tabs and Check tab, Training, Results graphs, Image Explorer and Compare Models. They come from a demo project with synthetic images
- formulas in the front page are written as plain text so they read the same on GitHub and in the manual; the benchmark formula, which was displayed broken, and a paragraph that was there twice are fixed
- `tests/test_documentation.py` checks that both languages have the same sections, tables, commands and pictures, that every link and picture exists, and that the manual is up to date
- no change to the application itself

## 0.4.1

### Loading page no longer looks frozen

- while **Loading the application** was running, the loading page stood still for several seconds and Windows greyed it out as "not responding". The application's own code (PyTorch, Anomalib: about 8 s on the development PC) was being imported on the screen thread. It is now imported on a worker thread (`app.main._import_in_background`) while the screen thread keeps running, so the spinner, the progress bar and the seconds counter keep moving. Only modules are imported there; every window is still created on the screen thread
- the step now says what it is doing: **Loading the AI libraries...**, then **Preparing the screen...**
- measured through the real launcher on the development PC: the loading page's timer fired 192 times between appearing and the main window opening (10.6 s); the longest pause was 1.3 s, while the main window is built. Before, it was one pause of the whole import
- if the background import fails, the import is repeated on the screen thread, so the reason still reaches the loading page as before

## 0.4.0

### Look

- the application takes the visual language of the HKAI AIKENSA trainer: neutral dark greys with a blue-grey accent (white surfaces with a slate-blue accent in the light theme), Segoe UI / Yu Gothic UI instead of Bahnschrift, and rounder cards, buttons and tabs. It is still a Qt (PySide6) desktop application; only `app/ui/styles.py` changed, so every page follows
- good images stay teal and defect images red in charts, badges and tabs
- the inspection-region editor takes its background and placeholder text from the theme (it used fixed dark colours in the light theme)

### Dataset page

- rebuilt as **tabs**: one tab per group of images (Good · Training, Good · Threshold, Defect · Threshold, Good · Final test, Defect · Final test, Defect masks) and a **Check** tab. Each tab shows an OK/NG mark, what the folder holds (`60 images`, `Optional · Not selected`, `Required: choose a folder`) and wraps onto a second row on a small window
- each folder tab has one card that says in plain words what the folder is for, whether it is required, the folder path with **Select Folder** / **Open Folder**, and four figures (images, invalid images, resolution, colour mode)
- an **image explorer** under the card lists every image of the shown folder as thumbnails with a large preview, file name, image size and, for defect images, whether a mask was found; a search box filters by file name and **Refresh** reads the folder again. Folders are listed on a worker thread and thumbnails are decoded in the background
- the **Check** tab shows the result of **Validate Dataset** as one coloured sentence, how many images go to training, threshold calibration and the final test, and the list of problems with the message column given the room. The tab itself shows `No problems`, `3 warning(s)` or `2 error(s)`
- a check result is cleared when another project is opened (it used to stay on screen)
- no dataset, split, validation or training behaviour changed

## 0.3.1

### Desktop shortcut

- `Start AIGAIKAN Trainer.bat` (`scripts/run.ps1`) now also creates the **AIGAIKAN Trainer** desktop and Start-menu shortcut when it is missing. Before, only the installer created it, so a PC installed before 0.3.0 that was updated with Git, or a PC whose shortcut had been deleted, had none. A shortcut that works is left untouched; one whose program is gone is repaired. `scripts\run.ps1 -NoShortcut` switches this off
- the installer checks that the desktop shortcut exists after creating it. A shortcut that cannot be created is reported as a warning in the installer summary (with `Start AIGAIKAN Trainer.bat` as the way to start) instead of stopping an otherwise complete installation
- `scripts/create_shortcut.ps1 -IfMissing` is the switch behind this

## 0.3.0

### Name

- the application is now called **AIGAIKAN Trainer** (window title, header, installer, shortcut, documentation). The settings folder `%LOCALAPPDATA%\AnomalibTrainer`, the `anomalib-trainer` Conda environment and the projects folder `Documents\AnomalibProjects` keep their names, so existing settings and projects are found unchanged

### Installation, shortcut and automatic update

- **`Install AIGAIKAN Trainer.bat`**: one double-click installs everything. `scripts/setup.ps1` now checks the PC (64-bit Windows, disk space, long paths), Git and the GitHub sign-in, creates the Python environment (Conda, or a `.venv` folder from Python 3.11 when Conda is not installed), chooses the PyTorch build for the graphics card, installs and verifies the pinned packages, downloads the pretrained weights of the Standard and Quick check models, records the installation in `.aigaikan\install_state.json` and creates the shortcuts. It ends with a summary of anything that needs attention and can be run again to repair an installation
- **desktop and Start-menu shortcut** (`scripts/create_shortcut.ps1`, `Create AIGAIKAN Trainer Shortcut.bat`): starts `pythonw -m app.launcher` without a console window
- **automatic update on every start** (`app/launcher.py`, `app/core/updater.py`): the shortcut fetches the newest version from GitHub and fast-forwards to it before the application loads. It never resets, overwrites or deletes: with edited program files, local commits, no network, no Git or a different repository it explains why and starts the installed version. When an update changes the pinned packages, `scripts/setup.ps1 -UpdatePackages` installs them and restarts the application. Switch it off per PC with a `.aigaikan\no_update` file or `AIGAIKAN_TRAINER_NO_UPDATE=1`
- **loading page** (`app/ui/loading_page.py`): shown immediately on start with four steps (checking for updates, installing the update, loading the application, opening the screen), in the saved language and theme; a start-up failure is shown there instead of a silent exit
- only one copy of the application starts at a time
- `Start AIGAIKAN Trainer.bat` starts the application from the folder and runs the installer first when nothing is installed
- `scripts/download_weights.py` now downloads the backbones the application actually uses into the Hugging Face cache (it used to fetch a file no model read) and reports each model; `--all` covers every Quick Train model and PatchCore

### Result graphs

- the Results page opens on a new **Graphs** tab placed directly under the verdict: a final-test score histogram (good and defect images, decision threshold as a dashed line), four outcome tiles (good passed, defects detected, false alarms, defects missed) and the ROC curve with AUROC and the current operating point. The graphs follow the selected threshold revision and are drawn from stored predictions only
- without defect images the defect tiles and the ROC curve say "not measured" instead of showing zeros

### Image Explorer

- new **Image Explorer** page: thumbnails of every project image with the ground truth (OK / NG, from the folder), how the displayed run used the image (training, threshold calibration, final test, not used), and for tested images the model's decision, score, threshold and whether it was correct. Filters for ground truth, use, result and file name; original, heat-map, overlay and defect-mask views of the selected image
- **Explore Images** on the Results page opens it on the final-test images
- thumbnails and image lists are read in the background; the page never changes an image

### Comparing models

- new **Compare Models** page: tick models (PaDiM, PatchCore, SuperADD Small+ / Base, AnomalyDINO, EfficientAD, Dinomaly-DINOv2) and train them one after another on the same images and split, then compare defects detected, false alarms, AUROC, training time and inspection time per image as bar charts and a table
- the page states whether the compared runs used the same images, split, inspection region and preprocessing, and warns when they did not
- **Use This Model** makes a compared run the project's model for Results, Test New Images and export. The choice is stored in the new optional `selected_run` field of `project.json`; projects without it behave as before (newest matching run)
- the old **Compare Runs** dialog (a file picker over `results.json` files) is replaced by this page

### Compatibility

- Anomalib 2.9.1 is still the newest release on PyPI (checked 2026-12-15); the pins are unchanged
- no change to preprocessing, thresholds, scores, splits or export content. The comparison queue trains through the unchanged training path and changes only the model identity; the project's own model setting is restored afterwards
- page indices changed: Image Explorer and Compare Models sit between Results and Inference (Inference moved from index 7 to 9)

## 0.2.1

### Project management

- redesigned the project side of the Home page: a **Current Project** card with a coloured status badge, model, image counts, local-time dates and an eliding folder path, and a **Projects** list with one row per project (name, model, image counts, last-opened time, folder, status) with a one-click **Open** button and a search box
- the project list now shows every project in `Documents\AnomalibProjects` at start-up and remembers projects opened from other folders in `%LOCALAPPDATA%\AnomalibTrainer\recent_projects.json`; before, the list was empty after every restart
- a remembered project whose folder is gone is shown as **Missing** and can be removed from the list without touching any file
- added **Open Folder** for the current project; **Open Project** is now **Open From Folder...**

### Appearance

- the theme switch is now a single symbol button (sun while dark is active, moon while light is active) instead of the words Dark / Light

### CPU / GPU

- added a **Run on** choice (Automatic / GPU / CPU) to the Home page; it edits the existing project device setting, which was previously reachable only in Advanced mode
- the application checks the PC's hardware at start-up in a separate short-lived process and states on the Home page whether the GPU is usable and, if not, why (no NVIDIA GPU, CPU-only PyTorch, NVIDIA driver older than the build needs, unsupported card)
- the Training page names the processor the worker actually resolved instead of the stored setting
- **fix (training behaviour):** RTX 40-series GPUs were rejected by the application's own GPU check, because they report architecture `sm_89`, which no PyTorch build lists by name. Automatic silently trained on the CPU and an explicit GPU selection failed. The check now follows NVIDIA's compatibility rule (same architecture generation, built for the same or an older revision); `scripts/verify_installation.py --require-cuda` had the same fault
- `scripts/setup.ps1` defaults to `-Backend auto` (GPU build when an NVIDIA GPU is present, CPU build otherwise; the default used to be `cpu`) and warns when the NVIDIA driver is older than the selected build needs
- **fix:** the Run on choice made before a project existed is no longer reset when Quick Train creates the project

## 0.2.0

### Simpler workflow

- added a three-step **Quick Train** panel to the Home page: choose a good-image folder, optionally a defect-image folder, pick a model preset and click **Start Training**; the project is created, the folders are referenced in place, the dataset is validated and the run is started automatically
- added model presets (`app/core/training_presets.py`): Standard (SuperADD, DINOv3 Small+), High accuracy (SuperADD, DINOv3 Base) and Quick check (PaDiM)
- added **Simple / Advanced** mode; Simple shows only Home / Projects, Training, Results and Inference and hides expert-only groups and tabs
- added a plain-language verdict line to the Results page and the Home page

### Appearance and language

- added a one-click **Dark / Light** theme switch; the light theme is derived from the dark style sheet and both are checked for text contrast
- replaced the language drop-down with a one-click **EN / 日本語** switch
- mode, theme and language are saved per user in `%LOCALAPPDATA%\AnomalibTrainer\ui_preferences.json`
- Windows title bars of the main window and dialogs follow the selected theme

### Dependencies

- upgraded to `anomalib==2.9.1` with `torch==2.14.1` / `torchvision==0.29.1` (CUDA 13.0 by default, CUDA 12.6 for older GPUs, CPU) and refreshed the other pins; `PySide6` stays at 6.7.2
- `scripts/setup.ps1` and `scripts/run.ps1` find Conda in its usual install locations when it is not on `PATH`
- **compatibility:** packages exported by this version are reported `BLOCKED_FOR_AIGAIKAN` because the reviewed production runtime is pinned to Anomalib 2.6.0 / PyTorch 2.7.x; the gate now states the installed and required versions

### Behaviour changes and fixes

- **training behaviour:** a threshold selected by labeled calibration is now centred in the empty score gap below it instead of sitting exactly on the lowest calibration defect score; calibration decisions and metrics are unchanged
- fixed a completed run not being shown on the Results page after training: runs are now matched to the project through the preprocessing policy hash recorded in the run manifest (the run summary stores the resolved-plan hash, which never equals the policy hash)
- fixed PyTorch failing to load (`WinError 1114` on `c10.dll`) when PySide6 was imported first, by preloading the newest installed MSVC runtime (`app/runtime_libraries.py`)
- starting training no longer fails silently when the configuration cannot be saved, and dataset errors name the offending file
- the dataset validator ignores `Thumbs.db`, `ehthumbs.db`, `desktop.ini` and `.DS_Store`; other non-image files are still reported
- the Home page counts images for a project that was never validated instead of showing zero
- the header page name may be clipped on a very narrow window so the header never forces the window wider than the screen

## 0.1.0

- created the requested application package structure
- added typed configuration and project persistence models
- added dataset validation and worker result parsing
- added a Qt Widgets main window with the requested navigation pages
- added setup, build, and installer scaffolding
- added CPU-safe pytest coverage for foundational behavior
