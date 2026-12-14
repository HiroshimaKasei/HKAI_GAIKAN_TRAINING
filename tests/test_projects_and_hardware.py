"""Project list, remembered projects, the Run on (CPU/GPU) choice and the GPU compatibility check."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import ModuleType

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QCoreApplication, QDeadlineTimer, QEvent
from PySide6.QtWidgets import QApplication

from app.core.dataset_manager import count_supported_images
from app.core.hardware import (
    PROBLEM_ARCHITECTURE,
    PROBLEM_CPU_BUILD,
    PROBLEM_DRIVER,
    PROBLEM_NO_GPU,
    PROBLEM_UNUSABLE,
    HardwareInfo,
    classify,
    cuda_architecture_supported,
    describe_hardware,
    parse_nvidia_smi,
)
from app.core.project_library import (
    forget_project,
    format_timestamp,
    list_projects,
    read_project_summary,
    remember_project,
)
from app.core.project_manager import ProjectManager
from app.core.settings_manager import SettingsManager
from app.models.training_config import DeviceMode
from app.services.anomalib_service import AnomalibService
from app.ui import main_window as main_window_module
from app.ui.localization import UiTranslator
from app.ui.main_window import MainWindow
from app.workers.hardware_probe import RESULT_PREFIX

# What torch.cuda.get_arch_list() returns for the pinned default build, torch 2.14.1+cu130 (measured).
CU130_ARCHITECTURES = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


@pytest.fixture()
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def projects_root(tmp_path: Path) -> Path:
    return tmp_path / "projects"


@pytest.fixture()
def window(application, projects_root: Path):
    main_window = MainWindow(SettingsManager(), ProjectManager(projects_root))
    yield main_window
    _dispose(main_window)


def _dispose(main_window: MainWindow) -> None:
    """Really destroy the window: later theme tests re-polish every widget that is still alive."""
    main_window.close()
    main_window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QCoreApplication.processEvents()


def _make_project(root: Path, name: str, status: str = "Not trained", model: str = "patchcore") -> Path:
    manager = ProjectManager(root)
    project = manager.create_project(name)
    project.last_training_status = status
    project.training.model_name = model
    manager.save_project(project)
    return Path(project.project_path)


def _write_images(folder: Path, count: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        Image.new("RGB", (32, 32), color=(40, 160, (90 + index * 7) % 256)).save(folder / f"image_{index:03d}.png")
    return folder


def _wait_for_background(window: MainWindow) -> None:
    deadline = QDeadlineTimer(20_000)
    while window._background_task is not None and not deadline.hasExpired():
        QCoreApplication.processEvents()
    assert window._background_task is None, "background task did not finish"
    QCoreApplication.processEvents()


# --------------------------------------------------------------- GPU support


@pytest.mark.parametrize(
    ("card", "capability", "supported"),
    [
        ("RTX 20-series", (7, 5), True),
        ("RTX 30-series", (8, 6), True),
        ("RTX 40-series", (8, 9), True),  # sm_89 is not in the list by name
        ("RTX 50-series", (12, 0), True),
        ("GTX 10-series", (6, 1), False),
        ("Titan V", (7, 0), False),
    ],
)
def test_default_cuda_build_covers_rtx_20_to_50_series(card: str, capability: tuple[int, int], supported: bool) -> None:
    assert cuda_architecture_supported(*capability, CU130_ARCHITECTURES) is supported, card


def test_architecture_check_handles_suffixes_and_newer_only_builds() -> None:
    assert cuda_architecture_supported(10, 0, ["sm_100a"])
    assert not cuda_architecture_supported(12, 0, ["sm_80", "sm_90"])
    assert not cuda_architecture_supported(8, 0, ["sm_86"])  # code built for a newer minor does not run
    assert not cuda_architecture_supported(8, 6, [])
    assert not cuda_architecture_supported(8, 6, ["compute_86", "garbage"])


def test_training_uses_an_rtx_40_series_gpu_instead_of_falling_back_to_cpu(monkeypatch) -> None:
    """Regression: the exact-name check rejected sm_89, so Auto silently trained on the CPU."""

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_capability(_device: int) -> tuple[int, int]:
            return 8, 9

        @staticmethod
        def get_arch_list() -> list[str]:
            return list(CU130_ARCHITECTURES)

        @staticmethod
        def get_device_name(_device: int) -> str:
            return "NVIDIA GeForce RTX 4070"

    fake_torch = ModuleType("torch")
    fake_torch.cuda = FakeCuda()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    service = AnomalibService()

    assert service.resolve_device(DeviceMode.AUTO) == "gpu"
    assert service.resolve_device(DeviceMode.CUDA) == "gpu"
    assert service.resolve_device(DeviceMode.CPU) == "cpu"


def test_nvidia_smi_output_is_parsed() -> None:
    assert parse_nvidia_smi("NVIDIA GeForce RTX 3060, 512.15, 12288\n") == ("NVIDIA GeForce RTX 3060", "512.15", 12288)
    assert parse_nvidia_smi("NVIDIA GeForce RTX 5060, 621.47, [N/A]\n") == ("NVIDIA GeForce RTX 5060", "621.47", 0)
    assert parse_nvidia_smi("") is None
    assert parse_nvidia_smi("not a table") is None


def _classify(**overrides) -> HardwareInfo:
    facts = {
        "torch_version": "2.14.1+cu130",
        "cuda_build": "13.0",
        "cuda_available": False,
        "capability": None,
        "built_architectures": CU130_ARCHITECTURES,
        "torch_gpu_name": "",
        "torch_gpu_memory_mb": 0,
        "driver_gpu": None,
    }
    facts.update(overrides)
    return classify(**facts)


def test_hardware_is_classified_with_a_reason_when_the_gpu_cannot_be_used() -> None:
    usable = _classify(
        cuda_available=True,
        capability=(8, 6),
        torch_gpu_name="NVIDIA GeForce RTX 3060",
        torch_gpu_memory_mb=12288,
        driver_gpu=("NVIDIA GeForce RTX 3060", "581.29", 12288),
    )
    assert usable.gpu_usable and usable.problem == "" and usable.gpu_architecture == "sm_86"
    assert usable.details() == "NVIDIA GeForce RTX 3060  |  12 GB  |  NVIDIA 581.29  |  PyTorch 2.14.1+cu130"

    assert _classify().problem == PROBLEM_NO_GPU
    old_driver = _classify(driver_gpu=("NVIDIA GeForce RTX 3060", "512.15", 12288))
    assert (old_driver.gpu_usable, old_driver.problem) == (False, PROBLEM_DRIVER)
    assert old_driver.minimum_driver_branch() == 580
    assert _classify(driver_gpu=("NVIDIA GeForce RTX 3060", "581.29", 12288)).problem == PROBLEM_UNUSABLE
    cpu_build = _classify(torch_version="2.14.1+cpu", cuda_build="", driver_gpu=("NVIDIA GeForce RTX 4060", "581.29", 8188))
    assert cpu_build.problem == PROBLEM_CPU_BUILD
    old_card = _classify(cuda_available=True, capability=(6, 1), torch_gpu_name="NVIDIA GeForce GTX 1080")
    assert (old_card.gpu_usable, old_card.problem) == (False, PROBLEM_ARCHITECTURE)
    # CUDA 12.6 build (requirements/cuda-legacy.txt) accepts driver branch 525 and newer.
    legacy = _classify(cuda_build="12.6", driver_gpu=("NVIDIA GeForce GTX 1080", "512.15", 8192))
    assert legacy.problem == PROBLEM_DRIVER and legacy.minimum_driver_branch() == 525


def test_hardware_info_survives_the_probe_process_boundary() -> None:
    info = _classify(cuda_available=True, capability=(12, 0), torch_gpu_name="NVIDIA GeForce RTX 5060", torch_gpu_memory_mb=8123)
    line = RESULT_PREFIX + json.dumps(info.to_dict())

    assert MainWindow.parse_hardware_probe_output(f"library noise\n{line}\n") == info
    assert MainWindow.parse_hardware_probe_output("no result here") is None
    assert MainWindow.parse_hardware_probe_output(RESULT_PREFIX + "{broken") is None
    assert HardwareInfo.from_dict(["not", "a", "dict"]) == HardwareInfo()
    assert not HardwareInfo.from_dict({"gpu_usable": "yes"}).gpu_usable


def test_every_hardware_sentence_has_a_japanese_translation() -> None:
    translator = UiTranslator()
    translator.set_language("ja")
    cases = [None, _classify(cuda_available=True, capability=(8, 9))]
    cases += [HardwareInfo(problem=problem, cuda_build=build) for build in ("13.0", "12.6") for problem in (
        PROBLEM_NO_GPU, PROBLEM_CPU_BUILD, PROBLEM_DRIVER, PROBLEM_ARCHITECTURE, PROBLEM_UNUSABLE, "unknown")]
    sentences = {describe_hardware(info, device)[0] for info in cases for device in ("auto", "cuda", "cpu")}

    assert len(sentences) >= 10
    for sentence in sentences:
        assert translator.text(sentence) != sentence, sentence


# ----------------------------------------------------------- project library


def test_project_list_reads_summaries_without_modifying_projects(projects_root: Path, tmp_path: Path) -> None:
    older = _make_project(projects_root, "Gasket", status="Completed", model="super_add")
    elsewhere = _make_project(tmp_path / "other_drive", "Bottle", status="Failed", model="padim")
    (projects_root / "not_a_project").mkdir()
    before = {path: (path / "project.json").read_bytes() for path in (older, elsewhere)}
    missing = tmp_path / "moved" / "Old"

    summaries = list_projects(projects_root, [str(elsewhere), str(missing), str(older)])

    assert [(item.name, item.available) for item in summaries][-1] == ("Old", False)
    assert {item.name for item in summaries} == {"Gasket", "Bottle", "Old"}
    gasket = next(item for item in summaries if item.name == "Gasket")
    assert (gasket.status, gasket.model_name, gasket.path) == ("Completed", "super_add", str(older))
    assert before == {path: (path / "project.json").read_bytes() for path in (older, elsewhere)}

    (older / "project.json").write_text("{damaged", encoding="utf-8")
    assert not read_project_summary(older).available
    assert list_projects(tmp_path / "does_not_exist") == []


def test_recent_projects_are_remembered_newest_first_without_duplicates(tmp_path: Path, monkeypatch) -> None:
    first, second = str(tmp_path / "A"), str(tmp_path / "B")
    remembered = remember_project(remember_project([], first), second)
    assert remembered == [second, first]
    assert remember_project(remembered, str(tmp_path / "a")) == ([str(tmp_path / "a"), second] if os.name == "nt" else [str(tmp_path / "a"), second, first])
    assert forget_project(remembered, second) == [first]

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    settings = SettingsManager()
    assert settings.load_recent_projects() == []
    settings.save_recent_projects(remembered)
    assert settings.load_recent_projects() == remembered
    settings.recent_projects_path().write_text('{"not": "a list"}', encoding="utf-8")
    assert settings.load_recent_projects() == []


def test_timestamps_are_shown_as_local_date_and_time() -> None:
    shown = format_timestamp("2026-12-14T09:25:49.123456+0000")
    assert len(shown) == 16 and shown.startswith("2026-12-14") and "T" not in shown
    assert format_timestamp("") == "-"
    assert format_timestamp("yesterday") == "yesterday"


def test_home_lists_existing_projects_at_startup_and_opens_one_with_one_click(
    application, projects_root: Path, tmp_path: Path
) -> None:
    _make_project(projects_root, "Gasket", status="Completed", model="super_add")
    _make_project(projects_root, "Bottle")
    missing = str(tmp_path / "moved" / "Old")
    window = MainWindow(SettingsManager(), ProjectManager(projects_root), recent_projects=[missing])
    remembered: list[list[str]] = []
    window.recent_projects_changed.connect(remembered.append)
    home = window.home_page
    try:
        rows = {row.summary.name: row for row in home.project_rows()}
        assert set(rows) == {"Gasket", "Bottle", "Old"}
        assert rows["Gasket"].status_badge.text() == "Completed"
        assert rows["Gasket"].status_badge.property("state") == "ok"
        assert "SuperADD" in rows["Gasket"].detail_label.text()
        assert rows["Old"].status_badge.text() == "Missing" and rows["Old"].action_button.text() == "Remove"
        assert not home.no_project_label.isHidden() and home.project_facts.isHidden()
        assert not home.save_project_button.isEnabled()

        rows["Gasket"].action_button.click()

        assert window.current_project is not None and window.current_project.name == "Gasket"
        assert home.project_name_label.text() == "Gasket"
        assert home.status_label.text() == "Completed" and home.status_label.property("state") == "ok"
        assert home.project_model_label.text() == "SuperADD"
        assert home.no_project_label.isHidden() and not home.project_facts.isHidden()
        assert "T" not in home.last_opened_label.text()
        assert remembered[-1][0] == window.current_project.project_path
        first = home.project_rows()[0]
        assert first.summary.name == "Gasket" and first.property("current") == "true" and first.action_button is None

        rows = {row.summary.name: row for row in home.project_rows()}
        rows["Old"].action_button.click()

        assert "Old" not in {row.summary.name for row in home.project_rows()}
        assert missing not in remembered[-1]

        home.project_search_edit.setText("bott")
        hidden = [home.recent_projects_list.item(index).isHidden() for index in range(home.recent_projects_list.count())]
        names = [row.summary.name for row in home.project_rows()]
        assert [name for name, is_hidden in zip(names, hidden) if not is_hidden] == ["Bottle"]

        window.set_ui_language("ja")
        assert home.project_rows()[0].status_badge.text() == "完了"
        assert "最終オープン: " in home.project_rows()[0].detail_label.text()
        assert home.project_name_label.text() == "Gasket"
    finally:
        _dispose(window)


def test_empty_project_list_explains_how_to_get_started(application, window: MainWindow) -> None:
    home = window.home_page
    assert home.recent_projects_list.count() == 0
    assert home.recent_projects_list.isHidden() and home.project_search_edit.isHidden()
    assert not home.projects_empty_label.isHidden()


# -------------------------------------------------------------------- device


def test_run_on_choice_shows_what_the_hardware_check_found(application, window: MainWindow) -> None:
    home = window.home_page
    assert home.selected_device() == "auto"
    assert home.hardware_status_label.text() == "Checking this PC for a usable GPU..."

    window.set_hardware_info(_classify(cuda_available=True, capability=(8, 9), torch_gpu_name="NVIDIA GeForce RTX 4070"))
    assert home.hardware_status_label.text() == "GPU ready. Training will use the GPU."
    assert home.hardware_status_label.property("state") == "info"
    assert home.hardware_details_label.text().startswith("NVIDIA GeForce RTX 4070")

    home.device_buttons["cpu"].click()
    assert home.selected_device() == "cpu"
    assert home.hardware_status_label.property("state") == "warning"

    window.set_hardware_info(_classify(driver_gpu=("NVIDIA GeForce RTX 3060", "512.15", 12288)))
    home.device_buttons["auto"].click()
    assert "driver 580 or newer" in home.hardware_status_label.text()
    home.device_buttons["cuda"].click()
    assert home.hardware_status_label.property("state") == "error"

    window.set_hardware_info(None)
    home.device_buttons["auto"].click()
    assert home.hardware_status_label.text().startswith("The GPU could not be checked.")


@pytest.mark.parametrize("device", ["cpu", "cuda", "auto"])
def test_quick_train_writes_the_run_on_choice_to_the_project(
    application, window: MainWindow, tmp_path: Path, monkeypatch, device: str
) -> None:
    good = _write_images(tmp_path / "part" / "ok", 12)
    started: list[Path] = []
    monkeypatch.setattr(window.training_controller, "start", lambda snapshot: started.append(Path(snapshot)))
    monkeypatch.setattr(main_window_module.QMessageBox, "warning", lambda *_args, **_kwargs: None)
    window.home_page.set_good_folder(good, count_supported_images(good))
    window._quick_selection_pending = True
    window.home_page.device_buttons[device].click()

    window.home_page.quick_start_button.click()
    _wait_for_background(window)

    assert len(started) == 1
    assert window.current_project.training.device is DeviceMode(device)
    saved = json.loads((window.current_project.root_path / "project.json").read_text(encoding="utf-8"))
    assert saved["training"]["device"] == device
    assert window.config_page.device_combo.currentData() == device
    assert window.home_page.selected_device() == device


def test_opening_a_project_shows_its_stored_device_on_home(application, projects_root: Path) -> None:
    manager = ProjectManager(projects_root)
    project = manager.create_project("CpuOnly")
    project.training.device = DeviceMode.CPU
    manager.save_project(project)
    window = MainWindow(SettingsManager(), manager)
    try:
        assert window.home_page.selected_device() == "auto"
        window.home_page.project_rows()[0].action_button.click()
        assert window.home_page.selected_device() == "cpu"

        # A choice made on Home survives an unrelated refresh of the project views.
        window.home_page.device_buttons["cuda"].click()
        window._refresh_project_views()
        assert window.home_page.selected_device() == "cuda"
    finally:
        _dispose(window)


def test_training_page_names_the_processor_the_worker_reports(application, window: MainWindow) -> None:
    window._append_training_log("info", "Using gpu device")
    assert window.training_page.active_device_label.text() == "GPU"
    window._append_training_log("info", "Using cpu device")
    assert window.training_page.active_device_label.text() == "CPU"
