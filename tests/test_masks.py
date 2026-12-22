"""Painting defect masks, handing them to training, and checking that the model looks at the right place."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.core.dataset_manifest import EffectiveSplit, stage_effective_split
from app.core.dataset_validator import DatasetValidator
from app.core.mask_evaluation import LocationResult, area_under_curve, evaluate_location, points_at_defect
from app.core.mask_store import MaskStore, matching_masks, read_mask, read_picture, was_painted_here
from app.core.preprocessing_pipeline import PreprocessingPipeline
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.dataset_config import DatasetConfig, DatasetRole
from app.models.inspection_region import InspectionRegionConfig
from app.models.prediction_result import PredictionResult
from app.models.preprocessing_config import PreprocessingConfig
from app.ui.main_window import MainWindow
from app.ui.mask_editor import MaskCanvas, MaskEditorDialog
from app.ui.pages.results_page import ResultsPage


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


def _picture(path: Path, seed: int = 0, size: tuple[int, int] = (80, 60)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)
    return path


def _spot(row: int, column: int, radius: int = 4, shape: tuple[int, int] = (60, 80)) -> np.ndarray:
    rows, columns = np.ogrid[: shape[0], : shape[1]]
    return (rows - row) ** 2 + (columns - column) ** 2 <= radius**2


# ------------------------------------------------------------------- storage


def test_masks_match_exact_names_only() -> None:
    masks = [Path(name) for name in ("part_1.png", "part_10_mask.png", "part_1_mask.png", "xpart_1.png", "part_1_mask_old.png")]
    assert [path.name for path in matching_masks(Path("part_1.jpg"), masks)] == ["part_1.png", "part_1_mask.png"]
    assert [path.name for path in matching_masks(Path("part_10.jpg"), masks)] == ["part_10_mask.png"]


def test_painted_mask_is_saved_for_training_and_an_empty_one_is_removed(tmp_path: Path) -> None:
    image = _picture(tmp_path / "ng" / "NG_1.png")
    store = MaskStore(tmp_path / "dataset" / "masks", tmp_path / "backup")

    saved = store.save(image, _spot(20, 30))

    assert saved.name == "NG_1_mask.png" and was_painted_here(saved)
    with Image.open(saved) as mask:
        assert mask.mode == "L" and mask.size == (80, 60) and set(np.unique(np.asarray(mask))) == {0, 255}
    assert (store.load(image, (80, 60)) == _spot(20, 30)).all()
    assert store.save(image, np.zeros((60, 80), bool)) is None
    assert store.find(image) is None and list((tmp_path / "dataset" / "masks").iterdir()) == []
    assert not (tmp_path / "backup").exists()  # our own mask needs no backup


def test_an_imported_mask_is_backed_up_before_it_is_changed(tmp_path: Path) -> None:
    image = _picture(tmp_path / "ng" / "NG_1.png")
    imported = tmp_path / "masks" / "NG_1.bmp"
    imported.parent.mkdir()
    Image.fromarray(np.where(_spot(10, 10), 255, 0).astype(np.uint8)).save(imported)
    original = imported.read_bytes()
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    assert (store.load(image, (80, 60)) == _spot(10, 10)).all()

    store.save(image, _spot(40, 40))

    # Exactly one mask is left (two would stop training), and the original can be brought back.
    assert [path.name for path in (tmp_path / "masks").iterdir()] == ["NG_1_mask.png"]
    (backup,) = (tmp_path / "backup").iterdir()
    assert backup.name.endswith("_NG_1.bmp") and backup.read_bytes() == original
    store.save(image, _spot(41, 41))
    assert len(list((tmp_path / "backup").iterdir())) == 1


def test_masks_with_other_values_or_sizes(tmp_path: Path) -> None:
    classes = tmp_path / "classes.png"
    Image.fromarray(_spot(20, 30).astype(np.uint8)).save(classes)  # 0 and 1 instead of black and white
    assert (read_mask(classes) == _spot(20, 30)).all()
    with pytest.raises(ValueError, match="80 x 60"):
        read_mask(classes, (100, 60))


def test_picture_is_shown_as_training_reads_it(tmp_path: Path) -> None:
    """A phone picture with a rotation mark must not be turned: the mask would not fit."""
    path = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (80, 60), "gray").save(path, exif=exif)
    assert read_picture(path).shape == (60, 80, 3)


# ------------------------------------------------------------------ training


def _dataset(tmp_path: Path, masked: int) -> tuple[DatasetConfig, EffectiveSplit]:
    config = DatasetConfig()
    good = [_picture(tmp_path / "ok" / f"ok_{index}.png", index) for index in range(6)]
    defects = [_picture(tmp_path / "ng" / f"part_{index}.png", 100 + index) for index in range(4)]
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    for image in defects[:masked]:
        store.save(image, _spot(20, 30))
    config.folders[DatasetRole.OK_TRAIN].path = str(tmp_path / "ok")
    config.folders[DatasetRole.NG_TEST].path = str(tmp_path / "ng")
    config.folders[DatasetRole.MASKS].path = str(tmp_path / "masks")
    return config, EffectiveSplit(
        training_ok=tuple(good[:2]), validation_ok=tuple(good[2:4]), validation_ng=tuple(defects[:2]),
        final_test_ok=tuple(good[4:]), final_test_ng=tuple(defects[2:]), seed=1,
    )


@pytest.mark.parametrize("with_plan", [False, True])
def test_anomalib_gets_masks_only_when_every_ng_image_of_a_group_has_one(tmp_path: Path, with_plan: bool) -> None:
    """Anomalib pairs images and masks one to one; before 0.7.0 a partly painted folder stopped training."""
    config, split = _dataset(tmp_path, masked=3)
    pipeline = PreprocessingPipeline(InspectionRegionConfig(), PreprocessingConfig().resolve("padim", (80, 60))) if with_plan else None

    staged = stage_effective_split(split, config, tmp_path / "staged", preprocessing_pipeline=pipeline)

    # Threshold images: both have a mask. Final test: one of two, so none is handed over.
    validation = staged.training_config.folders[DatasetRole.MASKS].path
    assert validation and len(list(Path(validation).iterdir())) == 2
    assert staged.final_test_config.folders[DatasetRole.MASKS].path == ""
    assert not (tmp_path / "staged" / "final_test_masks").exists()


def test_dataset_check_does_not_mix_up_part_1_and_part_10(tmp_path: Path) -> None:
    config = DatasetConfig()
    for index in range(4):
        _picture(tmp_path / "ok" / f"ok_{index}.png", index)
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    for name in ("part_1", "part_10"):
        store.save(_picture(tmp_path / "ng" / f"{name}.png", len(name)), _spot(20, 20 + len(name)))
    for role, name in ((DatasetRole.OK_TRAIN, "ok"), (DatasetRole.NG_TEST, "ng"), (DatasetRole.MASKS, "masks")):
        config.folders[role].path = str(tmp_path / name)

    messages = [issue.message for issue in DatasetValidator().validate(config).warnings]

    assert not [message for message in messages if "ask" in message], messages


# ------------------------------------------------------------ the right place


def _prediction(tmp_path: Path, name: str, truth: str, anomaly_map: np.ndarray, valid: np.ndarray | None = None) -> PredictionResult:
    path = tmp_path / "maps" / f"{name}.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, anomaly_map=anomaly_map.astype(np.float32), valid_roi_mask=np.ones(anomaly_map.shape, bool) if valid is None else valid)
    return PredictionResult(
        source_path=str(tmp_path / "ng" / f"{name}.png"), predicted_label=truth, ground_truth_label=truth, anomaly_score=0.5,
        threshold=0.4, continuous_anomaly_map=str(path),
    )


def test_location_counts_only_painted_defects(tmp_path: Path) -> None:
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    maps = {"hit": _spot(20, 30), "miss": _spot(50, 70), "unpainted": _spot(5, 5)}
    predictions = [_prediction(tmp_path, name, "NG", spot * 0.9 + 0.1) for name, spot in maps.items()]
    predictions.append(_prediction(tmp_path, "good", "OK", np.full((60, 80), 0.1)))
    for name in ("hit", "miss"):
        store.save(tmp_path / "ng" / f"{name}.png", _spot(20, 30))

    result = evaluate_location(predictions, tmp_path / "masks", lambda mask: mask)

    assert (result.defects, result.masked, result.hits, result.missed) == (3, 2, 1, ("miss.png",))
    assert 0.5 < result.pixel_auroc < 1.0
    assert evaluate_location(predictions, None, lambda mask: mask) == LocationResult(defects=3)


def test_location_ignores_pixels_outside_the_inspection_region(tmp_path: Path) -> None:
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    store.save(tmp_path / "ng" / "a.png", _spot(20, 30))
    valid = np.ones((60, 80), bool)
    valid[:, 60:] = False
    anomaly_map = _spot(20, 30) * 0.5 + _spot(20, 70) * 0.9  # stronger, but outside
    assert evaluate_location([_prediction(tmp_path, "a", "NG", anomaly_map, valid)], tmp_path / "masks", lambda mask: mask).hits == 1
    # A defect cut away by the inspection region cannot be found and is not counted.
    nothing_left = evaluate_location([_prediction(tmp_path, "a", "NG", anomaly_map, valid)], tmp_path / "masks", lambda mask: mask * 0)
    assert (nothing_left.masked, nothing_left.pixel_auroc) == (0, None)


def test_strongest_point_may_lie_just_beside_the_painted_area() -> None:
    valid = np.ones((60, 80), bool)
    mask = _spot(20, 30, radius=3)
    assert points_at_defect(_spot(20, 35, radius=0).astype(float), valid, mask)
    assert not points_at_defect(_spot(20, 42, radius=0).astype(float), valid, mask)


def test_area_under_curve_counts_ties_as_half() -> None:
    labels = np.array([False, False, True, True])
    assert area_under_curve(np.array([0.1, 0.2, 0.3, 0.4]), labels) == 1.0
    assert area_under_curve(np.array([0.4, 0.3, 0.2, 0.1]), labels) == 0.0
    assert area_under_curve(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5
    assert area_under_curve(np.array([0.5]), np.array([True])) is None


def test_results_page_says_what_the_masks_show(application) -> None:
    page = ResultsPage()
    assert page.location_label.isHidden()
    page.set_location_result(LocationResult(defects=7))
    assert "Paint the defect areas" in page.location_text()
    page.set_location_result(LocationResult(7, 5, 4, 0.97, ("NG_3.png",)))
    assert page.location_text() == "Right place found: 4 of 5 painted defects. 2 NG images have no mask. Look at these in Check Images: NG_3.png"
    assert page.location_label.property("state") == "warning" and "0.970" in page.location_label.toolTip()
    page.set_location_result(LocationResult(defects=0))
    assert page.location_label.isHidden()


# --------------------------------------------------------------- the painter


def _canvas(size: tuple[int, int] = (80, 60)) -> MaskCanvas:
    canvas = MaskCanvas()
    canvas.resize(size[0] * 8, size[1] * 8)
    canvas.set_picture(np.zeros((size[1], size[0], 3), np.uint8))
    return canvas


def _drag(canvas: MaskCanvas, *points: tuple[float, float], button=Qt.MouseButton.LeftButton) -> None:
    screen = [canvas.to_screen(QPointF(*point)).toPoint() for point in points]
    QTest.mousePress(canvas, button, pos=screen[0])
    for point in screen[1:]:
        QTest.mouseMove(canvas, point)
    QTest.mouseRelease(canvas, button, pos=screen[-1])


def test_brush_eraser_and_outline_paint_in_picture_pixels(application) -> None:
    canvas = _canvas()
    canvas.set_brush_size(8)
    _drag(canvas, (20, 30), (50, 30))
    mask = canvas.mask()
    assert mask[30, 20:51].all() and not mask[30, 60] and not mask[40, 35]
    assert 7 <= mask[:, 35].sum() <= 9

    canvas.set_tool("eraser")
    _drag(canvas, (35, 30), (35, 30))
    assert not canvas.mask()[30, 35] and canvas.mask()[30, 22]

    canvas.set_tool("outline")
    _drag(canvas, (60, 10), (75, 10), (75, 25), (60, 25))
    assert canvas.mask()[17, 67] and not canvas.mask()[5, 67]

    for _ in range(3):
        canvas.undo()
    assert not canvas.mask().any() and not canvas.can_undo()
    canvas.redo()
    assert canvas.mask()[30, 35]


def test_zoom_keeps_the_spot_under_the_pointer_and_does_not_change_the_mask(application) -> None:
    canvas = _canvas()
    canvas.set_brush_size(4)
    spot = canvas.to_screen(QPointF(40, 30))
    canvas.zoom(3.0, spot)
    back = canvas.to_screen(QPointF(40, 30))
    assert abs(back.x() - spot.x()) < 0.01 and abs(back.y() - spot.y()) < 0.01
    _drag(canvas, (40, 30), (40, 30))
    rows, columns = np.nonzero(canvas.mask())
    assert abs(rows.mean() - 30) <= 1 and abs(columns.mean() - 40) <= 1 and len(rows) <= 16
    _drag(canvas, (40, 30), (45, 35), button=Qt.MouseButton.RightButton)  # moves the picture only
    assert len(np.nonzero(canvas.mask())[0]) == len(rows)
    canvas.fit()
    assert not canvas.grab().isNull()


def test_an_odd_width_does_not_shift_the_rows(application) -> None:
    """Qt fills image rows up to four bytes; the mask of an 81 pixel wide picture must stay straight."""
    canvas = _canvas((81, 60))
    painted = _spot(20, 30, shape=(60, 81))
    canvas.set_picture(np.zeros((60, 81, 3), np.uint8), painted)
    assert (canvas.mask() == painted).all()


def test_painter_saves_every_picture_when_it_is_left(application, tmp_path: Path) -> None:
    images = [_picture(tmp_path / "ng" / f"NG_{index}.png", index) for index in range(3)]
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    store.save(images[0], _spot(10, 10))
    dialog = MaskEditorDialog(images, store, lambda text: text)
    saved: list[Path] = []
    dialog.mask_saved.connect(saved.append)
    dialog.show()
    # It begins with the first picture that has no mask yet.
    assert dialog.current_image() == images[1] and dialog.painted_count() == 1

    _drag(dialog.canvas, (30, 30), (40, 30))
    dialog.next_button.click()
    assert saved == [images[1]] and dialog.current_image() == images[2] and dialog.painted_count() == 2
    assert dialog.image_list.item(1).text().startswith("✓")
    # Only looking at a picture saves nothing.
    dialog.previous_button.click()
    assert dialog.canvas.mask()[30, 35] and saved == [images[1]]
    dialog.clear_button.click()
    dialog.close_button.click()
    assert saved == [images[1], images[1]] and store.find(images[1]) is None and store.find(images[0]) is not None
    assert not dialog.isVisible()


def test_nothing_painted_is_lost_when_saving_fails(application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = [_picture(tmp_path / "ng" / f"NG_{index}.png", index) for index in range(2)]
    store = MaskStore(tmp_path / "masks", tmp_path / "backup")
    dialog = MaskEditorDialog(images, store, lambda text: text)
    dialog.show()
    _drag(dialog.canvas, (30, 30), (40, 30))

    def full(*_arguments: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as broken:
        broken.setattr(store, "save", full)
        dialog.next_button.click()
        assert dialog.current_image() == images[0] and "disk full" in dialog.status_label.text()
        dialog.close_button.click()
        assert dialog.isVisible() and dialog.canvas.mask().any()
    dialog.close_button.click()
    assert not dialog.isVisible() and store.find(images[0]) is not None


def test_a_mask_that_does_not_fit_is_reported_and_kept(application, tmp_path: Path) -> None:
    image = _picture(tmp_path / "ng" / "NG_0.png")
    (tmp_path / "masks").mkdir()
    Image.new("L", (10, 10), 255).save(tmp_path / "masks" / "NG_0.png")
    dialog = MaskEditorDialog([image], MaskStore(tmp_path / "masks", tmp_path / "backup"), lambda text: text)
    dialog.show()
    assert "does not fit" in dialog.status_label.text() and not dialog.canvas.mask().any()
    _drag(dialog.canvas, (30, 30), (40, 30))
    dialog.accept()
    assert len(list((tmp_path / "backup").iterdir())) == 1


def test_painting_from_the_window_gives_the_project_its_mask_folder(application, tmp_path: Path) -> None:
    window = MainWindow(SettingsManager(), ProjectManager(tmp_path / "projects"))
    project = window.project_manager.create_project("Part")
    window._set_current_project(project)
    images = [_picture(tmp_path / "ng" / f"NG_{index}.png", index) for index in range(2)]
    project.dataset.folders[DatasetRole.NG_TEST].path = str(tmp_path / "ng")
    window._refresh_project_views()

    def paint() -> None:
        dialog = QApplication.activeModalWidget()
        assert dialog.current_image() == images[1]
        _drag(dialog.canvas, (30, 30), (40, 30))
        dialog.close_button.click()

    QTimer.singleShot(200, paint)
    window._open_mask_editor(images[1])

    stored = window.project_manager.load_project(project.root_path).dataset.folders[DatasetRole.MASKS]
    assert Path(stored.path) == project.root_path / "dataset" / "masks" and stored.image_count == 1
    assert (project.root_path / "dataset" / "masks" / "NG_1_mask.png").is_file()
    window.close()


# ---------------------------------------------------------- not enough memory


def test_running_out_of_memory_is_said_even_when_another_error_ends_the_training() -> None:
    """Six megapixel pictures: the last error was a failed clean-up that did not mention memory."""
    from app.core.memory_advice import is_out_of_memory, training_failure_message

    try:
        try:
            raise RuntimeError("[enforce fail at alloc_cpu.cpp] DefaultCPUAllocator: not enough memory: you tried to allocate 90 bytes")
        except RuntimeError:
            raise ValueError("teardown failed")
    except ValueError as error:
        assert is_out_of_memory(error)
        message = training_failure_message(error, (3072, 2048))
    assert "not enough memory" in message and "3072 x 2048" in message
    assert is_out_of_memory(MemoryError()) and not is_out_of_memory(ValueError("bad mask"))
    assert training_failure_message(ValueError("bad mask"), (3072, 2048)) == "Training failed"
    assert training_failure_message(MemoryError(), None) == "Training failed"


def test_the_memory_message_is_translated(application, tmp_path: Path) -> None:
    from app.core.memory_advice import TOO_LARGE

    window = MainWindow(SettingsManager(), ProjectManager(tmp_path))
    window.set_ui_language("ja")
    shown = window.ui_translator.text(TOO_LARGE.format(width=3072, height=2048))
    assert "3072 x 2048" in shown and "memory" not in shown and "Use" not in shown
    window.close()
