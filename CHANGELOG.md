# Changelog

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
