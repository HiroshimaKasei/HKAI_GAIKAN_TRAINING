# UI, training and deployment test / release gates

## UI matrix

The first column is **physical monitor size** and may not equal Qt logical size under display scaling. Test both maximized and a restored/resized window, with Windows taskbar visible. Offscreen Qt tests are useful but cannot replace at least one real Windows pass.

| Physical monitor / window | Scale | Languages | Main focus |
| --- | --- | --- | --- |
| 1920×1080 | 100%, 125% | EN, JA | Primary target since 0.2.0; all ten pages, header toggles, Quick Train panel, bottom toolbar, scrolling |
| 1920×1280 | 100% | EN, JA | All ten pages |
| 1920×1280 | 125% | EN, JA | Labels, controls, preview minimum height |
| 1920×1280 | 150% | EN, JA | Small logical work area; accessibility |
| 1600×900 | 100%, 125% | EN, JA | Fallback responsive layout |
| 1280×800 | 100% | EN, JA | Minimum reasonable window, controls scrollable |
| 2560×1440 | 150% | EN | Scaling and saved splitter restoration |

Run the matrix in Advanced mode (all ten pages) and check Home, Training, Results, Image Explorer, Compare Models and Inference in Simple mode. Check both the Dark and the Light theme; `scripts/capture_ui_matrix.py --theme dark|light` captures either.

Test long paths with Japanese characters and spaces, long error strings, no project, sparse/huge dataset, zero NG, finished run, failed run, busy training, cancelled training and missing dependent runtime.

### What counts as a pass

- No top-level form/button/header is visually cut off or inaccessible; no unintentional main-page horizontal scrollbar.
- Intentional table horizontal scrolling is permitted with header and row accessibility.
- Scrolling reveals *all* form fields and actions. `ensureWidgetVisible` or equivalent is supported where applicable.
- Navigation names, tooltips, dynamic warnings and buttons are readable in Japanese and English.
- Image previews keep original aspect ratio; overlay coordinates and source pixels remain unchanged by widget resizing.
- Dialogs stay within the available screen area; no clipped confirmation buttons at 150% scale.
- Main-window normal/maximized transition and splitter persistence do not lose controls.
- The Qt UI thread remains responsive during staged dataset imports and validation.

### Suggested automated test mechanics (adapt, do not copy blindly)

- Add `tests/test_ui_layout_matrix.py` and a `scripts/capture_ui_matrix.py` harness.
- Build synthetic test project data and run in `QT_QPA_PLATFORM=offscreen` for automated checks.
- Exercise each page at logical viewport sizes corresponding to each target. `QT_SCALE_FACTOR` can help emulate scaling, but actual high-DPI Windows metrics must be independently checked.
- Assert scrollbars/reachability, control widget `isVisible()`, nonzero geometry, viewport intersections and `QWidget.grab()` screenshot outputs.
- For a child in a scroll area, first scroll it into view, then check its mapped bounds intersect the viewport. Simply checking a hidden off-screen child `isVisible()` is insufficient.
- Verify `QAbstractScrollArea` geometry and scroll range after calling `QApplication.processEvents()`; avoid brittle hard-coded pixel comparisons across fonts/platforms.
- Generate human-review screenshots in an output folder (not committed binary test artifacts unless intentionally selected).

## Regression test groups

### UI-only gate

`python -m pytest -q tests/test_main_window.py tests/test_preprocess_images_page.py tests/test_results_page.py tests/test_inference_page.py tests/test_inspection_region_page.py tests/test_ui_localization.py tests/test_quick_train.py tests/test_projects_and_hardware.py tests/test_workflow_sections.py tests/test_application_entrypoint.py tests/test_ui_layout_matrix.py tests/test_result_graphs.py tests/test_image_explorer.py tests/test_model_comparison.py tests/test_updater_and_launcher.py tests/test_dataset_page.py tests/test_result_viewer.py tests/test_speed_test.py tests/test_camera.py tests/test_live_check.py tests/test_masks.py`

`tests/test_camera.py` covers the picture formats of generic cameras (colours, orientation, row padding), their controls through a stand-in behind the real Windows interface, limits and steps of settings, storing and restoring settings, the camera thread (pictures, captures, refused values, a lost camera, everything on one thread), saving without loss or overwriting, capture metadata, and the page from an empty program to a project with OK and NG images. It uses a simulated camera and never opens one of the PC.

`tests/test_live_check.py` covers the live check with a simulated camera and a stand-in for the model process: every verdict shown on the picture it was given for, a wrong picture size (paused, named, continued), stopping, leaving the page, a failing or missing model, exclusion of training and other tests, the heat map colours and the score bar. No camera of the PC is opened and no model is loaded.

`tests/test_masks.py` covers which mask belongs to which image, saving, backup of imported masks, what Anomalib is given, the location check (hits, misses, inspection region, ties), the painter (tools in picture pixels, zoom, undo, saving when leaving, failing to save), and the message when memory runs out.

`tests/test_speed_test.py` covers the speed test with an artificial clock (arrivals on a fixed grid, skipping instead of falling behind, the chosen duration, cancelling), every verdict and its recommended rate, stored results (round trip, damaged, foreign and inconsistent files), the graph never hiding a late image, one frame being preprocessed and normalized exactly once, tiled frames against the worker's own tile handling, the tab (question, progress, answers, stopped, failed, other graphics card), mutual exclusion with training, image tests and the benchmark, and the real worker process reporting why it cannot run.

`tests/test_result_viewer.py` covers the order of the final-test images (mistakes first), right/wrong only with a ground truth, the order of a running test ahead of earlier tests, what can be dropped, the viewer on the Results page (views, decision, counts, a run folder that is missing), a test from start to finish, stopped and failed tests, new images kept per run, translation, the two-column or stacked arrangement, Home **Test New Images**, and the refusals of `MainWindow._start_viewer_test`.

`tests/test_dataset_page.py` covers the per-folder listing (folders kept apart, masks matched by name, read-only, cancellable), the tabs (one per folder plus Check, keyboard, what each tab says, equal widths), the explorer of the shown folder with every empty state, the Check tab (errors, warnings, no problems, split figures, split error, clearing), Japanese and back, tab painting in both themes, the window listing folders on a worker thread without writing `project.json`, the check being forgotten for another project, and every tab at 1920×1000, 1280×720 and 853×480 in both languages with long paths (no horizontal scrolling, every action reachable).

`tests/test_result_graphs.py` covers the numbers behind the graphs (outcome counts, histogram bins with the threshold on a bin edge, a hand-computed ROC curve and AUROC, no curve without both classes), the chart widgets in both themes, their empty states, and the Results page (graphs built from stored predictions only, no invented defect evidence, tab area as tall as the shown tab). `tests/test_image_explorer.py` covers ground truth from folders, manifest roles, outcomes, filters and the page with background thumbnails. `tests/test_model_comparison.py` covers the model list, `configure_for_model`, run summaries, the fairness check, the page, the training queue (order, a failed model is skipped, cancel, the project setting is restored) and **Use This Model** including `selected_run` persistence. `tests/test_updater_and_launcher.py` covers the updater against real local Git repositories (up to date, fast-forward, local changes, diverged history, offline, wrong remote, switched off), the launcher's restart and package-update commands, the loading page in both languages and themes with the real style sheet, and that nothing slow is imported before the loading page.

`tests/test_projects_and_hardware.py` covers the GPU compatibility rule for RTX 20/30/40/50-series and pre-RTX cards against the architecture list of the pinned CUDA 13.0 build, the RTX 40-series regression in `AnomalibService.resolve_device`, hardware classification and its translated sentences, the read-only project list, remembered projects, the Home project rows (open, remove, search, Japanese), and the Run on choice being written to the project.

`tests/test_quick_train.py` covers saved preferences, theme derivation and contrast, the one-click theme/language/mode switches, the presets, the Quick Train flow from folder selection to a frozen launch snapshot, the result verdicts and the PySide6-before-PyTorch import order. During an intentional visual rearrangement, adjust tests that encode the old structure to assert **user behavior**, not obsolete widget ancestry.

### Training and metrics gate

`python -m pytest -q tests/test_dataset_manifest.py tests/test_dataset_validator.py tests/test_training_worker.py tests/test_training_controller.py tests/test_quality_metrics.py tests/test_threshold_calibrator.py tests/test_project_manager.py`

Plus new config-immutability, cancel/crash, grouped-split, rollback and artifact-validation tests.

### Preprocessing/export compatibility gate

`python -m pytest -q tests/test_preprocessing_reference.py tests/test_preprocessing_config.py tests/test_deployment_package.py tests/test_export_service.py tests/test_superadd_two_file_smoke.py tests/test_efficientad_two_file_smoke.py`

Check current test names/markers and whether relevant smoke tests skip. Never equate a skipped real-model test with a pass on the production GPU. Run trainer-vs-inference parity via production repository's opt-in `tests/test_superadd_real_package_parity.py` with an actual exported package and raw image, after compatibility review.

### Entire suite

`python -m pytest -q`

All commands must be executed in an environment satisfying the repository's pinned requirements. Do not auto-upgrade dependencies just to make unrelated tests run.

## Recorded evidence for 0.2.0 (2026-12-14)

Environment: Windows 11, Python 3.11, Anomalib 2.9.1, Torch 2.14.1+cu130, Torchvision 0.29.1+cu130, PySide6 6.7.2, NVIDIA GeForce RTX 5060 (8 GB). UI tests ran on the Qt `offscreen` platform.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 400 passed, 7 skipped (the 7 are the opt-in smoke tests below) |
| Same suite on the unmodified sources with only the Anomalib pin changed, before the work started | 373 passed, 7 skipped, 1 deselected (the test asserting the old pin) |
| `RUN_ANOMALIB_SMOKE=1 TRUST_REMOTE_CODE=1 python -m pytest tests/test_anomalib_smoke.py` | 4 passed: PatchCore, PaDiM, Dinomaly-DINOv2, Dinomaly-DINOv3 train/export/reload parity. Without `TRUST_REMOTE_CODE=1` all four fail at Anomalib's pickle trust gate when reloading the file the test itself exported |
| `RUN_ANOMALIB_SMOKE=1 SUPERADD_EXPORT_RUN=<completed run> python -m pytest tests/test_superadd_two_file_smoke.py tests/test_superadd_anomalib_smoke.py -k "not huge"` | 4 passed, 1 deselected (Huge+ constructor not run) |

Real runs through the application: Quick Train driven through the real main window (offscreen) from two folders of synthetic 256×256 images (60 good, 14 defect) completed SuperADD Small+ in about 40 s and opened Results with 7/7 defects detected and 6/6 good images passed, status `WARNING` because the final test is below the 10/10 minimum. PaDiM completed through the worker in about 49 s. A SuperADD Torch export validated with score error 0.0 and decision match 1.0, and its target report was `BLOCKED_FOR_AIGAIKAN` (see `docs/AIGAIKAN_COMPATIBILITY.md`).

Not verified: a physical Windows display at 125%/150% scaling, light-theme title bars on real windows (title-bar theming is inactive on the offscreen platform), the CPU and CUDA 12.6 builds, EfficientAD/AnomalyDINO/SuperSimpleNet and SuperADD Huge+ on 2.9.1, the PyInstaller build and installer, real factory images, and any production-runtime or four-camera check.

## Recorded evidence for 0.2.1 (2026-12-15)

Same environment as 0.2.0 (RTX 5060, NVIDIA driver 621.47, Torch 2.14.1+cu130). UI tests ran on the Qt `offscreen` platform.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 424 passed, 7 skipped (the opt-in smoke tests; not rerun for 0.2.1) |
| UI gate in `AGENTS.md` section 8 | 121 passed |
| `python scripts/verify_installation.py --require-cuda` | `CUDA GPU OK: NVIDIA GeForce RTX 5060 (sm_120)` |
| `python -m app.workers.hardware_probe` | GPU usable, architectures `sm_75, sm_80, sm_86, sm_90, sm_100, sm_120` |

Real runs through the main window (offscreen, real worker, 60 good / 14 defect synthetic images, Quick check preset): with **Run on = CPU** the worker logged `Using cpu device` and completed in about 32 s; with **Automatic** it logged `Using gpu device` and completed in about 43 s; both gave 7/7 defects and 6/6 good. The start-up hardware check took about 4 s in its own process. The Home page was reviewed as screenshots at 1920×1009 and 1280×800, dark and light, English and Japanese.

Not verified: any RTX 30- or 40-series card, any GTX card, a CPU-only PC, an NVIDIA driver older than 580 (the too-old-driver message is covered by unit tests only), `scripts/setup.ps1` end to end with the new `auto` default (its new functions were run on this PC; no environment was reinstalled), and the items listed for 0.2.0.

## Recorded evidence for 0.3.0 (2026-12-15)

Same environment as 0.2.1 (Windows 11, RTX 5060, Anomalib 2.9.1, Torch 2.14.1+cu130, PySide6 6.7.2). UI tests ran on the Qt `offscreen` platform. Other training jobs of the user were running on the same PC during the timed runs, so the timings are upper bounds.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 488 passed, 7 skipped (the opt-in smoke tests; not rerun for 0.3.0) |
| UI gate in `AGENTS.md` section 8 | 161 passed |
| Training-safety and deployment gates plus `tests/test_updater_and_launcher.py tests/test_application_entrypoint.py` | 97 passed |
| `pip index versions anomalib` | 2.9.1 is the newest release and the installed one |
| `scripts\setup.ps1 -EnvironmentName aigaikan-installtest -AssumeYes -NoShortcut` in a scratch clone | exit 0: Conda environment created, RTX 5060 detected, `requirements/cuda.txt` installed, verification OK including CUDA, weights downloaded, `.aigaikan\install_state.json` written; the only warning was the expected one (the scratch clone's `origin` is not the real repository). The scratch environment was removed afterwards |
| `scripts\create_shortcut.ps1` | desktop and Start-menu `AIGAIKAN Trainer.lnk`: target `pythonw.exe`, arguments `-m app.launcher`, start-in the repository, application icon |
| `python -m app.launcher` on the real Windows desktop (auto-closed by a script) | loading page visible 0.5 s after start (it was 5.9 s before `app.main` stopped importing PyTorch at module level); update step reported `Files changed on this PC: not updated` because the working tree had uncommitted changes; main window `AIGAIKAN Trainer` shown after about 10 s. With `--no-update`: `Not checked`, same result |

Real runs through the main window (offscreen, real workers on the GPU, 60 good / 14 defect synthetic 256×256 images): Quick Train (PaDiM) completed in 33 s. The comparison queue then trained PaDiM, PatchCore and SuperADD (DINOv3 Small+) one after another in 75 s without a dialog, restored the project's model setting and returned to Compare Models. The four runs were listed with 7/7 defects, 0/6 false alarms, AUROC 1.0, 4-15 s training and 40-100 ms per image, each `Needs review` (final test below the 10/10 minimum), and the banner reported a fair comparison (same manifests, region and preprocessing). Results graphs: 17 histogram bins, threshold line at 0.138, 14 ROC points, tiles 6/6, 0/6, 7/7, 0/7. Image Explorer: 74 images (60 good, 14 defect), 13 tested, the final-test filter showed 13, original / heat map / overlay views. **Use This Model** on the PaDiM run stored `selected_run` in `project.json` and switched Results and the inference run. Results, Compare Models and Image Explorer were reviewed as screenshots at 1920×1009 and 1280×760, dark/English and light/Japanese; no horizontal overflow.

Found and fixed by these checks: the loading page was narrower than its widest row once the application style sheet was applied (now 780 px, tested with the real sheet); `app.main` imported PyTorch before the loading page could appear; the Overview tab stretched the Graphs tab in Japanese (the tab area now follows the shown tab); run times were shown in UTC.

Not verified: a real update pulled from GitHub through the shortcut (the update logic is covered by the Git-based unit tests; on this PC the working tree was not clean), the `-UpdatePackages` path after an update that changes the pins, the `.venv` / python.org installation path, a PC without Conda or without Git, `winget` offers, a CPU-only PC, RTX 30/40-series and GTX cards, a private-repository sign-in on a fresh PC, EfficientAD / AnomalyDINO / Dinomaly / SuperADD Base in the comparison queue (only PaDiM, PatchCore and SuperADD Small+ were trained), defect-mask view with real masks, folders with thousands of images in the Image Explorer, real Windows display scaling at 125/150 %, and the items listed for 0.2.0 and 0.2.1.

## Recorded evidence for 0.3.1 (2026-12-15, desktop shortcut)

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 490 passed, 7 skipped (the opt-in smoke tests) |
| `python -m pytest -q tests/test_updater_and_launcher.py` | 26 passed; the new test runs the real `create_shortcut.ps1` against a temporary folder: created when missing, a working shortcut left byte-identical, a broken one repaired, always rewritten without `-IfMissing` |
| `scripts\create_shortcut.ps1 -IfMissing` on this PC's real desktop | existing shortcut untouched (same modification time, no output); after moving the shortcut away it was created again with target `pythonw.exe -m app.launcher` |
| `scripts\setup.ps1 -EnvironmentName aigaikan-installtest2 -AssumeYes -NoWeights` in a scratch clone | exit 0 through all seven steps including "Creating the desktop and Start menu shortcuts" and the new check that the desktop shortcut exists; the shortcuts were then pointed back at the real installation and the scratch environment removed |

Not verified: `Start AIGAIKAN Trainer.bat` itself was not double-clicked (it would leave the application open); its shortcut step is the `create_shortcut.ps1 -IfMissing` call checked above. A desktop redirected to OneDrive or a desktop the user may not write to (the installer then warns instead of failing) was not available to test.

## Recorded evidence for 0.4.0 (2026-12-16, AIKENSA-style look and tabbed Dataset page)

Category: `UI`. Preprocessing contract changed: NO. Deployment artifact changed: NO. No dataset, split, validation or training code changed; `app/core/image_explorer.py` gained a read-only folder listing.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 507 passed, 7 skipped (the opt-in smoke tests) |
| UI gate of `AGENTS.md` section 8 (twelve files, now with `tests/test_dataset_page.py`) | 178 passed |
| `python -m pytest -q tests/test_dataset_page.py` | 17 passed, 0 skipped (the keyboard test ran) |
| Screenshots with the real Windows fonts (`windows` platform, window not shown on screen) at 1920×1009 and 1280×760, dark English and light Japanese | Dataset page: every folder tab, an empty tab, the Check tab after a real validation of a 60 good / 14 defect project (0 errors, 3 warnings; split 48 / 6+7 / 6+7); no horizontal scrolling. Home, Results and the other pages reviewed in the new palette |
| Loading page with the real fonts, English and Japanese | minimum width 553 px and 551 px inside the fixed 780 px |

Found and fixed by these checks: a word-wrapped description got the height of a narrow column when the folder cards were stacked (the cards are now shown and hidden instead); tabs did not follow the arrow keys (they listen to `toggled`, not `clicked`); the light theme drew warning text in the low-contrast warning accent (now the warning text colour).

Not verified: the page on a real 125 % / 150 % Windows display scale (the layout tests emulate the smaller client sizes only); folders with thousands of images or very large images; a mask folder with real masks on the Dataset page (the unit test uses synthetic masks); choosing a folder through the Windows folder dialog (the import code is unchanged and was not re-run by hand); a screen reader reading the custom-painted tabs (they set an accessible name).

## Recorded evidence for 0.4.1 (2026-12-16, loading page kept alive)

Category: `UI` (start-up). Preprocessing contract changed: NO. Deployment artifact changed: NO.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 511 passed, 7 skipped (the opt-in smoke tests) |
| `python -m pytest -q tests/test_updater_and_launcher.py tests/test_application_entrypoint.py` | 31 passed; new: a slow module is imported off the UI thread while a UI timer keeps firing, a failing background import is left to the normal import, the real `app.ui.main_window` import (PyTorch, Anomalib) in a subprocess with a UI timer whose longest pause must stay far below the import time, the step sentences in Japanese |
| Timing before the change (development PC, RTX 5060, SSD) | `import app.ui.main_window` on the UI thread: 8.3 s and 9.4 s in two runs, during which the loading page could not repaint; `MainWindow()` 1.1 s; first show 0.2 s |
| Real launcher (`python -m app.launcher --no-update`, closed automatically) after the change | loading page shown after 0.75 s, main window open after 11.4 s; the page's own 45 ms timer fired 192 times in between; longest pause 1.26 s (building the main window); a screenshot taken by a timer 3 s into the import shows the running spinner and "Loading the AI libraries..." |

Not verified: a slow PC or a hard disk where building the main window alone could exceed the five seconds after which Windows greys a window out; the first start after an installation or update, when Python compiles its cache and imports take longer (the import still runs off the UI thread); a start with the update check enabled was not timed again (that step already ran on a worker thread).

## Recorded evidence for 0.8.0 (2026-12-23, live check and installation in .venv)

Category: `UI-only` for the live check (the model is judged by the existing `RunFrameJudge`), `dependency` for the installation (same pinned versions, other Python). Preprocessing contract, thresholds, score semantics and deployment artifacts changed: NO. No protected module was edited.

| Check | Result |
| --- | --- |
| Whole test suite with the Python of a new `.venv`, parallel groups, timing-sensitive files alone | 655 passed, 7 skipped (the opt-in smoke tests) |
| `scripts\setup.ps1 -AssumeYes -NoShortcut` in a scratch clone, Python 3.11.18 without Conda | first run (13 min on a busy PC): every package installed, but reported as failed because of the crash described below; second run after the fix: continued the unfinished `.venv` in 68 s, INSTALLATION COMPLETE, GPU usable |
| Crash when a program ends after a generic camera was searched for | reproduced before the fix (access violation, also in the Conda environment), gone after it in both |
| Installer given Conda's Python with `-PythonPath` | refused with the reason, no `.venv` created |
| Launcher started from the Conda environment, no `.venv` | asks; **Move Now** starts the installer (stand-in that records its arguments) and ends the program; **Later** opens the main window and is not asked again the same day |
| Launcher started from the Conda environment, finished `.venv` present | continues with the Python of `.venv` |
| Imaging Source DFK 33UX178, 1536x1024, 12 OK and 2 NG pictures, Standard trained in 56 s, **Test with the Camera** | first verdict after 21.8 s, then 1.7 per second (camera at 5 FPS). Four pictures saved during the check: the normal route gives each file exactly the score shown live (0.1610, 0.1678, 0.1626, 0.1611). The camera's settings were identical afterwards |
| Stored final-test images shown to the live check by a stand-in camera (demo project, 256x256) | PaDiM: 120 answers, no other verdict, scores within 0.0002, about 30 per second. PatchCore: 120 answers, no other verdict, scores within 0.0009, 15 to 21 per second |
| SuperADD Small+, 1536x1024, new demo parts | good part OK (0.101), two defect parts NG (0.166 and 0.261), threshold 0.145; 1.9 per second |
| Layout | 1920, 1600 and 1280 wide, English and Japanese, dark and light: no horizontal overflow; at 1280x760 the page scrolls by 76 px |

In the real-camera run every live picture was judged NG although nothing had been placed in front of the camera: the 12 training pictures were taken within a few seconds, and the daylight changed afterwards. This is the behaviour of a model trained on nearly identical pictures, not of the live check; the manual now says so.

Not verified: moving a second PC from Conda with the real installer started by **Move Now**; installing Python 3.11 or the Visual C++ runtime with winget; a CPU-only PC; the live check with a real generic camera, with EfficientAD or Dinomaly, and for longer than about a minute; the PyInstaller build from `.venv`; Windows display scaling on a real screen.

## Recorded evidence for 0.7.2 (2026-12-22, fixed version of timm)

Category: `dependency`. No application code changed; the development PC already had timm 1.0.32, so all earlier evidence was made with it.

| Check | Result |
| --- | --- |
| `test_every_library_an_exported_model_needs_has_a_fixed_version` | fails for all four requirement files without the fix, passes with it |
| `pip install --dry-run` for `cuda.txt`, `cpu.txt`, `cuda-legacy.txt` | no conflict; `cuda.txt` is already satisfied, the others would only change torch and torchvision |
| Whole test suite in parallel groups, timing-sensitive files alone | 633 passed, 7 skipped (the opt-in smoke tests) |

Not verified: the package update on another PC; a PC that has a different timm version now.

## Recorded evidence for 0.7.1 (2026-12-22, runtime record in exported packages)

Category: `deployment-contract`, additive; approved by the user. Contract version 1 unchanged. Edited protected module: `app/core/deployment_package.py` (validates the optional section, applies the precision around the model call). Score semantics, thresholds, preprocessing, `model.pt` and `app/core/target_compatibility.py` changed: NO.

RTX 5060, PyTorch 2.14.1+cu130, SuperADD Small+ float32, demo run with 13 final-test images. "Fresh program" is a new process that never touched the setting.

| Check | Result |
| --- | --- |
| New package in a fresh program | score error 0.0, map error 6.0e-7, 13 of 13 same decision; the program's own setting is back afterwards |
| Package from 0.7.0 in a fresh program | still loads; score error 3.1e-4, map error 1.3e-3, 13 of 13 same decision |
| `model.pt` of both exports | same SHA-256 |
| Reader of the new inspection application (its code of 2026-12-22, read only) | accepts the new package |
| `tests/test_superadd_two_file_smoke.py` with `SUPERADD_EXPORT_RUN` | 1 passed; it now replays with PyTorch's default setting, as another program would |
| Whole test suite in parallel groups, timing-sensitive files alone | 629 passed, 7 skipped (the opt-in smoke tests) |

Not verified: EfficientAD (no completed run on this PC); float16; other graphics cards; a package opened with other library versions.

## Recorded evidence for 0.7.0 (2026-12-22, Camera page and defect masks)

Category: `UI-only` for camera and painter; `training-behavior` for masks given to Anomalib and for the memory of PaDiM (results unchanged, see below); two new packages. Preprocessing contract, thresholds, score semantics and deployment artifacts changed: NO. No protected module was edited.

Development PC: RTX 5060 8 GB, 32 GB memory, The Imaging Source DFK 33UX178 (USB3), OBS Virtual Camera 30.2.

| Check | Result |
| --- | --- |
| Whole test suite in parallel groups, timing-sensitive files alone | 621 passed, 7 skipped (the opt-in smoke tests) |
| Imaging Source camera in the real window | connected in 0.9 s; live at the camera's own 5 FPS; 6 OK and 3 NG pictures of 3072x2048 saved without loss; exposure changed, difference pointed out, earlier settings put back; picture size changed; real-size view. Longest pause of the window: 0.12 s. The camera was put back afterwards, every value identical |
| Real camera to finished training | 14 OK and 4 NG pictures at 1536x1024 (full view, half size) in 7 s, **Train with These Images**, Standard: completed 44 s later, results shown. The verdict FAIL is right: the pictures all showed the same scene without a defect |
| Memory runs out in a real training (GPU share limited to about 1 GB) | the new message with the picture size, instead of "Training failed" |
| Generic camera (virtual camera fed with a known picture) | YUY2, NV12 and I420: right colours and orientation, moving picture, closed and opened again |
| Painting with the mouse in the real window, then training (demo project, PaDiM) | masks for all 14 NG images: given to Anomalib, training completed, right place 7 of 7, pixel AUROC 0.999. Masks for 9 of 14: training completed, right place 4 of 4; after painting the other 5, without training again: 7 of 7 |
| The same partial masks before the fix | Anomalib's folder dataset stops with `ValueError: NumPy boolean array indexing assignment` |
| PaDiM statistics in portions | inverse matrices and all 13 final-test scores of a retrained run identical to the run before; equal to Anomalib's own result bit for bit |

Which picture size can be trained (50 OK and 6 NG pictures made from real camera pictures, one training at a time, about 16 GB of memory free):

| Pictures | Standard (SuperADD Small+) | Quick check (PaDiM) |
| --- | --- | --- |
| 768 x 512 | not measured | 36 s (before 0.7.0: stopped by the tester when 1.5 GB of memory were left) |
| 1024 x 682 | not measured | 44 s |
| 1536 x 1024 | 143 s, 3 of 3 defects detected | needs more than the PC has |
| 3072 x 2048 | enough memory (22.9 GB used at most), but not finished after 575 s, when the measurement was ended | fails, memory runs out |

PatchCore was still working after 90 s at 768 x 512 and after 110 s at 1024 x 682, when the measurement ended; it did not run out of memory there.

Not verified: a real USB webcam (none was connected; its controls were only tested with a stand-in); unplugging a camera while it is live; other Imaging Source models, GigE cameras and monochrome cameras; the installer on another PC; the executable build with the new packages; Windows display scaling on a real screen; High accuracy (SuperADD Base) with large pictures.

## Recorded evidence for 0.6.0 (2026-12-22, Speed Test)

Category: `UI-only` for the new tab; the Benchmark tab's computation was repaired. Preprocessing contract, thresholds, score semantics, training and deployment artifacts changed: NO (no protected module was edited).

Development PC: RTX 5060 8 GB (driver 621.47), Ryzen 7 5700X, PyTorch 2.14.1+cu130, demo project with synthetic 256x256 images. The numbers below are for these models and images only.

| Check | Result |
| --- | --- |
| Whole test suite, run in four groups (`python -m pytest -q <files>`): three at the same time, then the timing-sensitive files alone | 570 passed, 7 skipped (the opt-in smoke tests) |
| `python -m pytest -q tests/test_speed_test.py` | 37 passed |
| Timed computation against the normal inference route, same image and device | identical scores: PaDiM 0.7795603, PatchCore 0.5351998, SuperADD Small+ 0.2117512; PaDiM on the CPU equal to 1.2e-7 |
| Real window, real worker, 30 s at 30 FPS | PatchCore: 900 of 900 in time, typical 13.1 ms, slowest 21.3 ms. SuperADD Small+: 0 of 900 in time, typical 41.7 ms, answer "too slow". Longest pause of the window during a test: 0.01 s |
| Recommended rate checked by testing at it | SuperADD Small+ at 16 FPS for 12 s: 192 of 192 in time, slowest 43.4 ms. Its estimate was 13, 16 and 18 FPS in three tests |
| CPU (copy of the PaDiM run set to CPU), 10 FPS for 6 s | 60 of 60 in time, typical 75.6 ms, answer "just fast enough" |
| Benchmark tab's engine before the repair | stopped with `AttributeError: can't set attribute` on Anomalib 2.9.1 |
| after the repair | scores of four final-test images equal the stored ones to 3e-5 |
| Layout with real fonts | 1920x1009, 1600x900 and 1280x760, English and Japanese, dark and light: no horizontal overflow, start button and answer in view without scrolling |

Not verified: the 2 and 10 minute lengths for their full time; camera-sized images (megapixels take longer than 256x256); SuperADD Base, EfficientAD, Dinomaly and AnomalyDINO runs (the score check refuses to give a time if the computation did not fit them); other graphics cards; Windows display scaling on a real screen; the production application, whose own overhead is not measured here. A run trained on a GPU could not be loaded without one in this version; fixed afterwards, see the next section.

## Recorded evidence after 0.6.0 (2026-12-22, GPU-trained runs on a PC without a GPU)

Category: `inference fix` (where a checkpoint's tensors are restored). Preprocessing contract changed: NO. Deployment artifact changed: NO. No protected module was edited; the checkpoint hash check and weights-only loading are unchanged.

Three GPU-trained runs of the demo project (`"device": "auto"`, synthetic 256x256 images), each on five images, on the development PC (RTX 5060). "Without a GPU" means the GPU was hidden with `CUDA_VISIBLE_DEVICES=-1`.

| Check | Result |
| --- | --- |
| `python -m app.workers.inference_worker` without a GPU, before the fix | PaDiM, PatchCore and SuperADD Small+ (FP32) all stop with "Attempting to deserialize object on a CUDA device" |
| the same after the fix | all three complete; largest score difference from the GPU: PaDiM 0.00061, PatchCore 0.00043, SuperADD 0.00005; same decisions |
| on the GPU, before and after the fix | scores and anomaly maps identical (difference 0) |
| Speed test without a GPU | completes for all three; the timed computation reproduces the reference score |
| Reevaluation on new folders without a GPU | PaDiM and PatchCore complete and write a revision |
| SuperADD FP16 without a GPU; wrong checkpoint hash | both refused with their existing messages |
| `python -m pytest -q tests/test_checkpoint_on_cpu.py` | 2 passed; both fail on the code before the fix; needs no GPU |
| Whole test suite in seven groups, the timing-sensitive files alone | 573 passed, 7 skipped (the opt-in smoke tests) |
| The same before the merge in four groups, with `tests/test_anomalib_service.py` and `tests/test_checkpoint_on_cpu.py` in one process | first 9 failures in `tests/test_anomalib_service.py`: the new file loads the real Anomalib, which hid the stand-ins of the older tests. A fixture there now makes them independent of what was loaded before; then 573 passed, 7 skipped |

Export without a GPU, not changed: the checkpoint loads, but the SuperADD export stops at its parity check, before and after the fix, because CPU scores are compared with final-test scores made on a GPU and only 0.0001 is allowed; on the GPU the same export passes. The loading step of the EfficientAD export route (`Engine.export`) works without a GPU, shown with the PaDiM run.

Not verified: a PC that really has no NVIDIA GPU, or the CPU build of PyTorch; EfficientAD, Dinomaly, AnomalyDINO and SuperSimpleNet runs; a GPU that is present but not supported by the installed build. A run trained with **GPU** selected still refuses a PC without one.

## Recorded evidence for 0.5.0 (2026-12-21, Check Images on the Results page)

Category: `UI-only` (layout and workflow). The model is run by the existing inference worker without change; preprocessing contract, thresholds, score semantics and deployment artifacts changed: NO.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 533 passed, 7 skipped (the opt-in smoke tests) |
| UI gate of `AGENTS.md` section 8 (thirteen files, now with `tests/test_result_viewer.py`) | 193 passed |
| `python -m pytest -q tests/test_result_viewer.py` | 15 passed |
| `python -m pytest -q tests/test_documentation.py` | 7 passed (both READMEs have the new section and pictures; manual rebuilt) |
| Real window, real worker (demo project with synthetic images, SuperADD DINOv3 Small+ run, RTX 5060), started three times | 5 new images (3 good, 2 defect) judged in 14 to 20 s, of which 11 to 15 s loading the model; both defects NG (scores 0.2255 and 0.2414), the good images OK (about 0.005), threshold 0.1381; results listed in folder order as they arrived; status "Test finished: OK 3 / NG 2"; heat map and overlay available for each new image |
| Layout with real fonts | 1920x1009 and 1600x900: graphs and viewer side by side, Test buttons in view without scrolling; 1280x760: viewer below the graphs; no horizontal overflow at any of them; English and Japanese; dark and light theme |

Not verified: Windows display scaling at 125 % and 150 % on a real screen (only the automated layout matrix); dropping a file from Explorer by hand (the drop is tested with synthetic drop events) and the file dialogs by hand; a folder with hundreds of images in the viewer's strip; a CPU-only PC (loading and judging will be slower); testing while the Inference page runs its own test (the viewer refuses, the Inference page does not check the viewer).

## Recorded evidence for 0.4.2 (2026-12-18, documentation in Japanese and English)

Category: `documentation`. Application behaviour changed: NO (only `APP_VERSION`). Preprocessing contract changed: NO. Deployment artifact changed: NO.

| Command | Result |
| --- | --- |
| `python -m pytest -q` | 518 passed, 7 skipped (the opt-in smoke tests) |
| `python -m pytest -q tests/test_documentation.py` | 7 passed: Japanese front page with links both ways, identical block structure of `README.md` and `README.en.md` (39 headings, 9 tables, 20 identical code blocks, 8 pictures, 90 list items), every link target and picture exists, `docs/manual.html` equals what `scripts/build_manual.py` produces, the manual opens in Japanese and offers English, single-file export |
| `python scripts/build_manual.py --check` | up to date |
| `python scripts/build_manual.py --single-file <path>` | one file of 2.4 MB with all pictures inside |
| Manual opened in a browser (1440x900 and 375x812) | opens in Japanese; **English** switches the language and stays in the section being read (画像エクスプローラー → Image Explorer); contents list marks the current section and starts closed on a narrow window; a picture opens at full size on click and closes with Esc; light and dark display; no horizontal overflow; no console errors; all 18 pictures load |
| Pictures | 16 screenshots taken from the running application (dark theme, 1600x900, real fonts) on a demo project with synthetic images and three real training runs (PaDiM, PatchCore, SuperADD Small+); the Training picture is cut off above its log, because the log prints folder paths of the PC |

`tests/test_updater_and_launcher.py::test_slow_modules_are_imported_off_the_ui_thread_while_events_run` (added in 0.4.1) failed in three consecutive full runs on this day with 3 timer ticks where it demanded 5, with and without the documentation tests, and passed alone (about 25 ticks). Late in the full run the Qt event loop is shared with widgets left by earlier tests. The assertion is now "at least one tick" (a blocked UI thread gives exactly none); the real-import subprocess test is unchanged.

Not verified: the `?lang=en` address parameter of the manual (the preview browser replaces the address); printing the manual to PDF; the manual in Firefox or on a PC without the Yu Gothic UI / Segoe UI fonts; how GitHub renders the Japanese in-page links of `README.md` (the anchors follow GitHub's published rule and are checked against it locally); the Japanese text was machine-translated with the application's own UI vocabulary and has not been proofread by a native speaker.

## Required evidence in each PR

- Scope; source commit; changed modules; category (`UI`, `training`, `contract`, `dependency`).
- Before/after screenshots for touched pages at 1920×1280 100% and 150% (actual Windows), and one smaller client size.
- Test commands + pass/fail/skip counts; note missing GPU, weights, SDK or factory hardware.
- Explicit statement: `Preprocessing contract changed: YES/NO` and `Deployment artifact changed: YES/NO`.
- If training behavior changed, one toy deterministic dataset test showing expected partition/threshold/quality results.
- If export contract changed, record production app version, pretrained package hashes, raw input source and score/map/decision parity evidence.

## Release blocking conditions

Block release if controls are inaccessible at primary screen settings, saved-project data is corrupted, failed run is marked completed, target runtime accepts an unchecked/corrupt model, group leakage is knowingly misrepresented, a previously valid package stops loading without intentional migration, or real hardware performance claims are based only on a synthetic single-model benchmark.
