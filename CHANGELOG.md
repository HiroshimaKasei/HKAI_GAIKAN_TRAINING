# Changelog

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
