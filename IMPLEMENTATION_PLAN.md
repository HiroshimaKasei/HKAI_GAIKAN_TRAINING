# Implementation Plan

## Phase 1: Foundation
- Create the application package structure and packaging files.
- Implement typed configuration models and project persistence.
- Implement logging, settings, and a modular `QMainWindow` shell.
- Add CPU-safe unit tests for the foundational services.

## Phase 2: Dataset
- Implement dataset import/copy-reference behavior and thumbnail/statistics support.
- Implement dataset validation with separate warnings and errors.
- Add tests for empty folders, unsupported files, corrupt images, Unicode paths, and duplicate detection.

## Phase 3: Training
- Implement the model registry and Anomalib service abstraction.
- Implement the training worker with JSON Lines progress events.
- Control training from the UI via `QProcess`, including cancellation and logging.

## Phase 4: Results
- Parse worker metrics and predictions into internal result models.
- Render metrics, confusion matrix, histogram, and result galleries in the UI.
- Support CSV/JSON export and persisted run metadata.

## Phase 5: Inference
- Implement model loading and image/folder inference in a separate worker process.
- Display inference results and export them to CSV.

## Phase 6: Deployment
- Pin dependencies and add setup/build/installer scripts.
- Add a PyInstaller spec and Inno Setup script.
- Expand README instructions for source usage, offline setup, and packaging.

## Phase 7: Simple workflow (0.2.0)
- Upgrade to Anomalib 2.9.1 / PyTorch 2.14.1 and verify real training and export.
- Add the Home page Quick Train panel, model presets and Simple/Advanced mode.
- Add one-click Dark/Light theme and EN/日本語 switches with saved preferences.
- Add a plain-language result verdict and fix result selection after training.
- Open: re-validate the production runtime against packages from the upgraded trainer (see `docs/AIGAIKAN_COMPATIBILITY.md`).

## Phase 8: Project management and hardware choice (0.2.1)
- Redesign the Home project area: current-project card, persistent project list with status badges, search and one-click open.
- Replace the Dark/Light words with a sun/moon symbol button.
- Add the Run on (Automatic / GPU / CPU) choice to Home and a start-up hardware check with plain reasons.
- Fix the GPU compatibility rule so RTX 40-series cards are used; make `scripts/setup.ps1` detect the backend and check the NVIDIA driver.
- Open: run on RTX 30- and 40-series hardware and on a CPU-only PC; add a device choice for inference.

## Phase 9: AIGAIKAN Trainer (0.3.0)
- Rename the application to AIGAIKAN Trainer; keep settings, environment and project folder names.
- One-click installer (`Install AIGAIKAN Trainer.bat`), desktop shortcut, loading page and fast-forward-only automatic update on every start.
- Results Graphs tab: score histogram with threshold, outcome tiles, ROC curve.
- Image Explorer page: every image with ground truth, use and model result.
- Compare Models page: train several models in a queue on the same split, compare them with charts, choose one with Use This Model.
- Open: run the installer on a second PC (since 0.8.0 it always uses `.venv`), on a CPU-only PC and on RTX 30/40-series hardware; a second untouched test set for confirming a model chosen by comparison; device choice for inference.
