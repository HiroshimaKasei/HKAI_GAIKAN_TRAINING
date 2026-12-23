# UI/UX and high-DPI layout guidelines

## Experience goals

1. Engineers understand the next step without reading training framework terminology.
2. The UI never gives a false assurance about quality, export compatibility or measured speed.
3. Four-way image inspection and preprocessing visualization remain large and usable.
4. Everything is reachable at 1920×1080 (primary target) and 1920×1280, even with Windows display scaling and translated Japanese labels.
5. Usability improvements do not modify training or inference data semantics.
6. A first-time user can train a model from one folder of good images without opening any settings page.

## Implemented in 0.2.0

- **Quick Train** on Home: three numbered steps (good images, optional defect images, model preset), one status line that always states what is missing or that training can start, and one large **Start Training** button. The latest result sits beside the steps so it is visible without scrolling at 1920×1080.
- **Simple / Advanced** header switch. Simple is the default and hides Dataset, Inspection Region, Preprocess Images and Training Configuration, the Deployment Decision Revision group and the Threshold Preview and Benchmark tabs. Back/Continue skip hidden pages. Advanced restores everything; no data changes either way.
- **Dark / Light** header switch. The dark style sheet is the single source of truth and the light sheet is generated from it by a colour map, so a new widget style needs one definition. Body text must keep a contrast ratio of at least 7:1 and muted text 4.5:1 in both themes (tested).
- **EN / 日本語** header switch replacing the language drop-down; one click, applied immediately.
- The three choices persist per user and are restored at start.
- Results and Home show a plain-language verdict (`PASS`, `FAIL`, `NOT VERIFIED`, needs review) with detected-defect and passed-good counts. It restates the recorded quality status and never upgrades it.
- Header items other than the page name keep their full width; the page name, which repeats the highlighted navigation row, is the only item allowed to clip on a very narrow window.

## Implemented in 0.2.1

- **Theme symbol.** The Dark / Light words were replaced by one icon button: a sun while the dark theme is shown, a moon while the light theme is shown. The symbol is painted in the theme's text colour (`app/ui/theme_icons.py`), so it needs no image asset and no hard-coded colour; the tooltip and accessible name state the theme a click switches to.
- **Current Project card.** Project name in large type, a coloured status badge, then model, `OK n | NG n` image counts, last-opened and created times in local `YYYY-MM-DD HH:MM`, and the folder as an eliding label with the full path as tooltip. Without a project the card shows one sentence telling the operator how to start.
- **Projects list.** One row per project found on the PC: name, a facts line, the folder, a status badge and a single action (**Open**, or **Remove** for a missing folder). The open project is outlined and marked **Open now**. A search box filters by name or folder. Rows elide instead of scrolling sideways. The list is populated at start-up; before 0.2.1 it only held projects opened in the current session.
- **Status badges** use one vocabulary everywhere: neutral (not trained), accent (completed), warning (retraining required, cancelled), alert (failed, missing).
- **Run on** card under the three steps: Automatic / GPU / CPU, one sentence saying what will happen on this PC, and one data line with the detected card, memory, driver and PyTorch build. A GPU that is present but unusable is explained with the action to take (update the driver, install the GPU build).

Still open: model export runs on the UI thread, and the Home page's **New Project** / bottom **Create Project** actions overlap with Quick Train. The Inference page has no device choice of its own; it uses the device stored with the run.

## Implemented in 0.8.0

- **The answer is on the part.** The live check writes OK or NG on the picture itself, large enough to read from beside the machine, with a frame in the same colour; word and colour always appear together. Score, threshold and model name are below the picture for those who want them.
- **A verdict never travels to another picture.** While the model works, the last judged picture stays; a slow model shows fewer pictures instead of old verdicts on new ones.
- **From result to camera in one press.** **Test with the Camera** is beside the images on the Results page; the check starts without another choice. A wrong picture size is named, and the check continues by itself once it is right.
- **One question about the installation, asked rarely.** The move from Conda is one question with two buttons, at the start, when nothing is open yet; **Later** is respected for a week.

## Implemented in 0.7.0

- **From part to picture in one press.** The Camera page has two large buttons, OK (teal) and NG (red), with keys (F8, F9) for a hand that holds the part. Each press is answered in the live picture itself. Folder names, file names and formats are never asked.
- **Important first, everything available.** About ten settings are always visible, in the same order for every camera; all others are one click away and can be searched. The wheel scrolls the list and never changes a value by accident.
- **Say what spoils a dataset while it can still be avoided:** settings that differ from the earlier pictures, automatic functions that are on, pictures too large for a model.
- **Nothing to save, nothing to lose.** The mask painter has no save button: leaving a picture saves it, and when that fails it stays on the picture.
- **A mask answers a question an operator has** ("does it look at the right place?") instead of only producing a metric.

## Implemented in 0.6.0

- **One question, one button, one answer.** The Speed Test tab asks whether the model is fast enough on this PC. Everything the application already knows (model, images, processor) is not asked again; warm-up, reserve and percentile settings stay in the engineers' Benchmark tab. The answer is a sentence with a mark and a colour, then four numbers, then the graph.
- **Numbers that cannot contradict each other.** Graph and tiles show the same time (the model's work, without waiting); a rate that was shown to hold is never undercut by the estimate, and one that did not hold is never recommended. Where another page shows a different time (Compare Models), it says why.
- **An old answer is not shown during a new test**, and a stored one always carries its processor and date.

## Implemented in 0.5.0

- **No going back and forth after training.** Training ends on the Results page; the verdict, the graphs and now the images themselves (**Check Images**) are on that one page, and so is the way to try the model on new parts. Home **Test New Images** opens the same place. The Inference page remains for the detailed tools.
- **The actions come first.** The viewer's Test buttons share its top row with the Final-test / New images switch, so they are in view as soon as the page opens at 1920x1080; while a test runs they are replaced by **Stop Test** and the progress, and the page scrolls to them when a test starts.
- **Mistakes first, truth only where it is known.** Final-test images start with false alarms and missed defects, then from the highest score down. New images carry only the model's decision.
- **Two columns only when both are comfortable.** Graphs need about 600 px and the viewer about 440 px at their 3 : 2 share; below that (about 1140 px of page width) the viewer moves under the graphs and the page scrolls down instead of sideways.

## Implemented in 0.4.1

- **A loading page that never stands still.** A start-up window that stops moving reads as a crash, and after five seconds Windows greys it out. Anything that takes longer than about a second during start-up runs off the UI thread while the page keeps processing events; the running step names what it is doing (**Loading the AI libraries...**, **Preparing the screen...**). The one remaining pause is building the main window (about one second), which Qt requires on the UI thread.

## Implemented in 0.4.0

- **One visual language with the HKAI AIKENSA trainer**, still in Qt Widgets. Neutral greys (`#202020` window, `#292929` cards, `#404040` borders) with a blue-grey accent (`#8eb4c9`); white surfaces with a slate-blue accent in the light theme. Segoe UI Variable / Segoe UI for Latin text and Yu Gothic UI for Japanese. Cards have 10 px corners, controls 6 px. Good stays teal and NG stays red: those two colours mean ground truth everywhere and are never used for decoration.
- **Card vocabulary** for new panels: `QFrame#Card` (panel), `QLabel#CardTitle` (16 px heading), `QLabel#CardText` (muted explanation), `QLabel#TagLabel` (Required / Optional pill), `QFrame#StatTile` with `StatValue` / `StatCaption` (a figure with its caption), `QLabel#CheckBanner` (one-sentence result: neutral, warning, error).
- **Dataset page as tabs with an explorer.** Six stacked forms became one row of tabs, one per group of images, plus a Check tab. A tab is a custom-painted button: OK/NG mark (letters and colour), a title and a line with what the folder holds; the selected tab takes the accent surface and border, and the row wraps on a narrow window. Arrow keys move between tabs. Under the tabs: one card for the shown folder (purpose sentence, requirement tag, eliding path, Select / Open, four figures), then the image explorer (thumbnail list, preview, file facts, search, refresh). The still-empty folder's **Select Folder** is the primary button.
- **Empty states say what to do**: no project, no folder chosen for this tab, folders being read, folder without images, search without match.
- **Check tab.** The result is one sentence in a banner whose colour follows the worst finding; the split is three figures (training, threshold calibration, final test) instead of free text; the problem table gives the message the stretch and shows the full text as a tooltip.
- Only the shown card and the shown view are visible (the others are hidden, not stacked), so word-wrapped text gets its real height and the page is exactly as tall as what is on screen.

## Implemented in 0.3.0

- **Loading page.** The first thing the operator sees: product name, four named steps with a state mark each, one detail line, and the version. It has a fixed width (780 px) that every row must fit in both languages with the application style sheet applied, and it must never be the place where a start silently dies: a failure shows the reason and how to repair the installation, and a click closes it.
- **Graphs first.** Results opens on the Graphs tab, directly under the verdict, above export. Three questions, three figures: how well are good and defect separated (histogram with the threshold line), what happened to the final-test images (four `count / total` tiles), how good is the ranking overall (ROC + AUROC).
- **Chart rules.** Painted with QPainter in `app/ui/charts.py`. Good = teal, NG = red, fixed, in every chart and in the explorer badges; text is never drawn in a series colour; bars are thin with a rounded data end; grid and axes are recessive; the threshold is a dashed line with its value written beside it; hovering a bar explains it; every chart has an empty-state sentence; "Not measured" is never drawn as zero. The two series colours were checked for colour-blind separation and contrast on both themes.
- **Outcome marks.** A tick or cross always comes with the number and a caption; the mark shows whether the value is as good as it can be, so `0 / 6 false alarms` gets a tick.
- **Image Explorer.** Model/view list with background thumbnails; OK/NG badge = ground truth, corner mark = model right or wrong; filters in one row above the list; the selected image's facts are a labelled form with eliding paths.
- **Compare Models.** Two numbered groups (train, compare); charts above the table because the picture is the answer and the table is the evidence; each chart says which direction is better; a banner says in one sentence whether the comparison is fair; verdicts are words (Pass, Fail, Not verified, Needs review).

## Information architecture (preserve navigation IDs during transition)

Proposed wizard-like path: **Project → Dataset → ROI → Preprocessing → Model & Settings → Preflight → Train → Evaluate → Export**. The existing pages (ten since 0.3.0) can remain while their contents are refactored. Add small completed/needs-attention indicators, not blocked navigation. Keep Advanced Mode for expert parameters.

- **Home**: current project, dataset count, recent run, status, prominent `Continue`.
- **Dataset**: role cards; import/reference mode; per-camera/capture-session samples; real progress; errors grouped by severity; explicit empty NG warning.
- **Inspection Region**: large image editor, source selection, rectified live preview, clear `Save ROI`, no crowded control bar.
- **Preprocess Images**: large four-view canvas and independent settings panel; before/after and difference at common zoom; clearly show ROI applied, source input, and final model input size.
- **Model & Settings**: beginner section (model, device, expected input, threshold objective) and Advanced collapsible sections (batch, epochs, transforms, tuning). Show model capability (experimental, training-validated, portable-export-validated), not only its name.
- **Train**: frozen run summary, checklist before start, explicit stage and event log, error/cancellation state; continue to use worker process.
- **Evaluate**: image confusion matrix, test sample counts, false rejects and missed NG, uncertainty, per-camera and per-defect gallery; separate calibration from final-test outcomes.
- **Export**: supported algorithms only, exact two-file package, validation result and target-runtime compatibility, no silent fallback. Current Results page may retain export button initially while a new visual subsection is designed.
- **Inference/Benchmark**: separate tabs or subpages, because one page currently combines inference, threshold revisions, benchmark settings, logs and result galleries.

## Layout rules

- Target **1920×1080 physical** first, then 1920×1280. Also test 1600×900 and 1280×800 client windows, 100/125/150% Windows scale. Screen physical resolution and Qt logical coordinates are different: always base sizing on Qt's available geometry and actual widget size.
- Reserve space for Windows taskbar, title bar, app header and Qt style; do not hardcode 1920×1280 widget positions.
- Use responsive breakpoints based on **available content width**, e.g. three-panel layout >=1500 logical px, two-panel ~1100–1499, one-column/tabbed narrower; these values are examples, not guaranteed DPI conversions.
- For the preprocessing page, use `QSplitter` with a preview canvas panel and independently scrollable settings panel; ensure preview has a usable minimum. At low height, permit vertical scrolling of the page or collapsible preview; never have an outer `ScrollBarAlwaysOff` with content it can conceal.
- Avoid nested scrolling where two wheel receivers compete. If retained, distinguish scrollable settings from fixed preview, and test wheel/focus/keyboard navigation.
- Replace single unbroken button rows (especially Results and Inference) with action menus, secondary rows, wrapping grids or compact toolbars.
- Set `QFormLayout.RowWrapPolicy.WrapLongRows` or adapt to `WrapAllRows` at narrow width. Form field widgets need reasonable `QSizePolicy` and label wrapping. Elide long model/path strings and attach full-text tooltips.
- Use resizable `QSplitter` panels, preserve user splitter state via `QSettings`, and test recovery when saved widths exceed current screen size.
- Tables may scroll horizontally; main pages and buttons should not require blind horizontal scrolling. Use `QTableView` / lazy model for large prediction galleries. Do not put 11 full-width gallery columns alongside a massive metrics form in a rigid horizontal split.
- Do not set fixed heights for dynamic descriptions. Limit `setFixedSize` to intentional icons and small thumbnails.
- Keep image aspect ratios and source coordinates unchanged; resize *display widgets* only, never analysis pixel arrays as a UI workaround.
- Provide obvious scroll affordance, section headings, keyboard tab order, focus rings and disabled-state reasons.
- All generated warnings/validation feedback remain visible after scrolling; avoid only fleeting modal messages.

## Known code hotspots (review first)

- `app/ui/main_window.py::_create_page_scroll_area`: outer scrollbars explicitly disabled on `PreprocessImagesPage`.
- `app/ui/pages/preprocess_images_page.py`: `QSizePolicy.Ignored`, a non-scrolling outer workspace with 2×2 previews, and separate settings scroll panel, all in one vertical root. Verify actual available minimum heights.
- `app/ui/pages/config_page.py`: many long single-column `QFormLayout` groups and model dropdown minimum-content lengths 28/32.
- `app/ui/pages/inspection_region_page.py`: wide `QHBoxLayout` button row plus three image views (min sizes); make actions responsive.
- `app/ui/pages/results_page.py`: large metrics form + 11-column gallery and one long top toolbar.
- `app/ui/pages/inference_page.py`: seven control buttons in one row, many benchmark+threshold controls, seven-column result table and three preview panels.
- `app/ui/pages/dataset_page.py`: long paths in form labels, side-by-side validation table; use eliding/wrapping and proportional splits.
- `app/ui/styles.py`: global font 13px, numerous minimum control heights; verify controls under 150% DPI and Japanese text.

## Training/visualization UX safeguards

- Any filter/ROI setting should have an immediate `Before / After / Difference` preview, readable units, and `Save / Revert` states.
- Warn when smoothing/morphology can erase defects smaller than configured kernel radius; preview warnings do not replace quantitative final-test evidence.
- Threshold preview must state **no retraining**, and should show changes in false reject / missed NG on the **already persisted evaluation set**. Repeated tuning on final-test results requires new independent test evidence before production qualification.
- Show `NOT MEASURED` or `INSUFFICIENT EVIDENCE` instead of numeric zeros when applicable.
- Use model state labels: `Experimental`, `Training validated`, `Export parity verified`, `AIGaikan runtime verified`, `Production qualified`; never infer a later state from an earlier one.

## Layout acceptance policy

For each test combination (see `TEST_MATRIX.md`), inspect **every page** in EN and JA with representative longest messages. A screen passes when no visible label is unintentionally cut, every primary action is reachable, dialogs remain in the work area, controls remain large enough to operate, and resizing between normal/maximized windows does not corrupt preview geometry or settings. Automated screenshots are supporting evidence; manual Windows scaling checks remain required.
