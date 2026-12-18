"""Self-update safety, the launcher's start-up decisions and the loading page."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from app import launcher
from app.core import updater

GIT = shutil.which("git")
requires_git = pytest.mark.skipif(GIT is None, reason="Git is not installed on this PC")


def _git(folder: Path, *arguments: str) -> str:
    completed = subprocess.run(
        [GIT, "-C", str(folder), *arguments], capture_output=True, text=True, encoding="utf-8", check=True
    )
    return completed.stdout.strip()


def _commit(folder: Path, name: str, content: str, message: str) -> None:
    (folder / name).write_text(content, encoding="utf-8")
    _git(folder, "add", name)
    _git(folder, "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", message)


@pytest.fixture()
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, frozenset[str]]:
    """Return (published repository, installed checkout, allowed origins) for update tests."""
    monkeypatch.delenv(updater.DISABLE_ENVIRONMENT_VARIABLE, raising=False)
    upstream = tmp_path / "published"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _commit(upstream, "program.txt", "version 1\n", "first")
    installed = tmp_path / "installed"
    _git(tmp_path, "clone", str(upstream), str(installed))
    allowed = frozenset({updater.normalize_repository(_git(installed, "remote", "get-url", "origin"))})
    return upstream, installed, allowed


# ------------------------------------------------------------------- updater


def test_repository_urls_are_compared_without_scheme_credentials_or_suffix() -> None:
    expected = "github.com/hiroshimakasei/hkai_gaikan_training"
    assert updater.normalize_repository("https://github.com/HiroshimaKasei/HKAI_GAIKAN_TRAINING.git") == expected
    assert updater.normalize_repository("git@github.com:HiroshimaKasei/HKAI_GAIKAN_TRAINING.git") == expected
    assert updater.normalize_repository("https://someone@github.com/HiroshimaKasei/HKAI_GAIKAN_TRAINING/") == expected
    assert updater.normalize_repository("ssh://git@github.com/HiroshimaKasei/HKAI_GAIKAN_TRAINING") == expected
    assert expected in updater.EXPECTED_REPOSITORIES
    assert updater.normalize_repository("https://github.com/someone-else/HKAI_GAIKAN_TRAINING.git") != expected


@requires_git
def test_up_to_date_checkout_is_left_alone(checkout) -> None:
    _upstream, installed, allowed = checkout

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.UP_TO_DATE
    assert not result.updated and not result.is_problem


@requires_git
def test_new_commits_are_fast_forwarded(checkout) -> None:
    upstream, installed, allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")
    before = _git(installed, "rev-parse", "--short", "HEAD")

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.UPDATED and result.updated
    assert result.new_commits == 1
    assert result.previous_revision == before
    assert result.current_revision == _git(upstream, "rev-parse", "--short", "HEAD")
    assert (installed / "program.txt").read_text(encoding="utf-8") == "version 2\n"


@requires_git
def test_local_edits_block_the_update_and_are_kept(checkout) -> None:
    upstream, installed, allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")
    (installed / "program.txt").write_text("edited on this PC\n", encoding="utf-8")

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.LOCAL_CHANGES and result.is_problem
    assert (installed / "program.txt").read_text(encoding="utf-8") == "edited on this PC\n"


@requires_git
def test_untracked_files_such_as_projects_do_not_block_the_update(checkout) -> None:
    upstream, installed, allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")
    (installed / "notes.txt").write_text("operator notes\n", encoding="utf-8")

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.UPDATED
    assert (installed / "notes.txt").read_text(encoding="utf-8") == "operator notes\n"


@requires_git
def test_local_commits_are_never_overwritten(checkout) -> None:
    upstream, installed, allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")
    _commit(installed, "local.txt", "local work\n", "local")
    head = _git(installed, "rev-parse", "HEAD")

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.DIVERGED
    assert _git(installed, "rev-parse", "HEAD") == head


@requires_git
def test_a_checkout_of_another_repository_is_not_updated(checkout) -> None:
    upstream, installed, _allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")

    result = updater.check_and_update(installed, GIT)  # the default allow-list: this project's repository

    assert result.code == updater.WRONG_REMOTE
    assert (installed / "program.txt").read_text(encoding="utf-8") == "version 1\n"


@requires_git
def test_unreachable_origin_starts_the_installed_version(checkout) -> None:
    upstream, installed, allowed = checkout
    shutil.rmtree(upstream, onerror=lambda function, path, _info: (os.chmod(path, 0o700), function(path)))

    result = updater.check_and_update(installed, GIT, allowed)

    assert result.code == updater.OFFLINE and result.is_problem


@requires_git
def test_update_can_be_switched_off(checkout, monkeypatch: pytest.MonkeyPatch) -> None:
    upstream, installed, allowed = checkout
    _commit(upstream, "program.txt", "version 2\n", "second")
    (installed / updater.STATE_DIRECTORY_NAME).mkdir()
    (installed / updater.STATE_DIRECTORY_NAME / updater.DISABLE_FILE_NAME).write_text("", encoding="utf-8")

    assert updater.check_and_update(installed, GIT, allowed).code == updater.DISABLED

    (installed / updater.STATE_DIRECTORY_NAME / updater.DISABLE_FILE_NAME).unlink()
    monkeypatch.setenv(updater.DISABLE_ENVIRONMENT_VARIABLE, "1")
    assert updater.check_and_update(installed, GIT, allowed).code == updater.DISABLED
    assert (installed / "program.txt").read_text(encoding="utf-8") == "version 1\n"


@requires_git
def test_a_folder_inside_another_repository_is_not_treated_as_the_application(checkout) -> None:
    _upstream, installed, allowed = checkout
    nested = installed / "nested"
    nested.mkdir()

    assert updater.check_and_update(nested, GIT, allowed).code == updater.NOT_A_CHECKOUT


def test_missing_git_is_reported_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(updater.DISABLE_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(updater, "find_git", lambda: None)

    assert updater.check_and_update(tmp_path).code == updater.NO_GIT
    assert updater.check_and_update(tmp_path, str(tmp_path / "missing-git.exe")).code == updater.NOT_A_CHECKOUT


def test_package_update_is_requested_only_when_pinned_requirements_changed(tmp_path: Path) -> None:
    requirements = tmp_path / "requirements"
    requirements.mkdir()
    (requirements / "cuda.txt").write_bytes(b"torch==2.14.1\nanomalib==2.9.1\n")
    fingerprint = updater.requirements_fingerprint(tmp_path)

    # Installed by hand (no recorded state): never forced to reinstall.
    assert not updater.packages_need_update(tmp_path)

    state = tmp_path / updater.STATE_DIRECTORY_NAME
    state.mkdir()
    # Windows PowerShell writes this file; a byte-order mark must be accepted.
    (state / updater.INSTALL_STATE_FILE_NAME).write_text(
        json.dumps({"requirements_sha256": fingerprint}), encoding="utf-8-sig"
    )
    assert not updater.packages_need_update(tmp_path)

    # The same pins checked out with Windows line endings are not a change.
    (requirements / "cuda.txt").write_bytes(b"torch==2.14.1\r\nanomalib==2.9.1\r\n")
    assert not updater.packages_need_update(tmp_path)

    (requirements / "cuda.txt").write_bytes(b"torch==2.14.1\nanomalib==2.9.2\n")
    assert updater.packages_need_update(tmp_path)


def test_this_checkout_records_a_fingerprint_for_its_requirement_files() -> None:
    fingerprint = updater.requirements_fingerprint()

    assert len(fingerprint) == 64
    assert fingerprint == updater.requirements_fingerprint(updater.application_root())
    assert (updater.application_root() / "app" / "launcher.py").is_file()


# ------------------------------------------------------------------ launcher


def test_every_update_outcome_has_a_translated_loading_page_sentence() -> None:
    from app.ui.loading_page import STATES
    from app.ui.localization import UiTranslator

    translator = UiTranslator()
    translator.set_language("ja")
    codes = {
        value
        for name, value in vars(updater).items()
        if name.isupper() and isinstance(value, str) and name not in {
            "DISABLE_ENVIRONMENT_VARIABLE", "STATE_DIRECTORY_NAME", "DISABLE_FILE_NAME", "INSTALL_STATE_FILE_NAME",
        }
    }
    assert codes == set(launcher.UPDATE_MESSAGES)
    for code, (state, english) in launcher.UPDATE_MESSAGES.items():
        assert state in STATES, code
        assert translator.text(english) != english, english

    state, sentence = launcher.describe_update(updater.UpdateResult(updater.UPDATED, "abc1234", "def5678", 3), str)
    assert state == "done" and sentence.endswith("(abc1234 → def5678)")
    assert launcher.describe_update(updater.UpdateResult("something new"), str)[0] == "warning"


def test_restart_and_package_update_commands(tmp_path: Path) -> None:
    restart = launcher.restart_command(updater.UpdateResult(updater.UPDATED, "abc1234", "def5678", 1))

    assert restart[1:4] == ["-m", "app.launcher", "--no-update"]
    assert restart[4:] == ["--updated-from", "abc1234", "--updated-to", "def5678"]

    command = launcher.package_update_command(tmp_path)
    assert command[0] == "powershell.exe"
    assert command[command.index("-File") + 1] == str(tmp_path / "scripts" / "setup.ps1")
    assert "-UpdatePackages" in command and "-StartAfter" in command
    assert command[command.index("-WaitForProcessId") + 1] == str(os.getpid())
    # The installer prints to a console, so it is given python.exe rather than pythonw.exe.
    assert Path(command[command.index("-PythonPath") + 1]).name.lower() != "pythonw.exe"


def test_installer_scripts_and_shortcuts_exist_and_start_the_launcher() -> None:
    root = updater.application_root()

    for name in ("Install AIGAIKAN Trainer.bat", "Start AIGAIKAN Trainer.bat", "Create AIGAIKAN Trainer Shortcut.bat"):
        content = (root / name).read_bytes()
        assert b"\r\n" in content, f"{name} must keep Windows line endings"
    assert b"scripts\\setup.ps1" in (root / "Install AIGAIKAN Trainer.bat").read_bytes()
    assert b"scripts\\run.ps1" in (root / "Start AIGAIKAN Trainer.bat").read_bytes()
    shortcut = (root / "scripts" / "create_shortcut.ps1").read_text(encoding="utf-8")
    assert "-m app.launcher" in shortcut
    assert "aigaikan_training.ico" in shortcut
    assert (root / "app" / "ui" / "assets" / "aigaikan_training.ico").is_file()
    setup = (root / "scripts" / "setup.ps1").read_text(encoding="utf-8")
    # The installer never discards local work to update.
    assert "reset --hard" not in setup and "clean -fd" not in setup


def _powershell(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", *arguments],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _quoted(path: Path) -> str:
    """A PowerShell single-quoted literal (paths here contain spaces)."""
    return "'" + str(path).replace("'", "''") + "'"


def _shortcut_target(path: Path) -> list[str]:
    """Return target, arguments and start-in folder of a .lnk file."""
    script = (
        f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({_quoted(path)}); "
        "$s.TargetPath; $s.Arguments; $s.WorkingDirectory"
    )
    completed = _powershell("-Command", script)
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.splitlines()


@pytest.mark.skipif(sys.platform != "win32" or shutil.which("powershell.exe") is None, reason="needs Windows PowerShell")
def test_shortcut_is_created_where_missing_and_a_working_one_is_left_alone(tmp_path: Path) -> None:
    root = updater.application_root()
    script = str(root / "scripts" / "create_shortcut.ps1")
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    shortcut = desktop / "AIGAIKAN Trainer.lnk"
    arguments = ("-File", script, "-PythonPath", sys.executable, "-Destination", str(desktop))

    # What "Start AIGAIKAN Trainer.bat" does at every start: nothing there yet, so it is created.
    created = _powershell(*arguments, "-IfMissing")
    assert created.returncode == 0, created.stderr
    assert shortcut.is_file()
    target, launch_arguments, start_in = _shortcut_target(shortcut)
    assert Path(target).name.lower() in {"pythonw.exe", "python.exe"} and Path(target).is_file()
    assert launch_arguments == "-m app.launcher"
    assert Path(start_in) == root

    # A shortcut that works is not rewritten, so an operator's own changes to it survive.
    before = shortcut.read_bytes()
    os.utime(shortcut, (1_000_000_000, 1_000_000_000))
    untouched = _powershell(*arguments, "-IfMissing")
    assert untouched.returncode == 0, untouched.stderr
    assert shortcut.read_bytes() == before and shortcut.stat().st_mtime == 1_000_000_000
    assert "Shortcut ready" not in untouched.stdout

    # One that starts a program that no longer exists is repaired.
    _powershell(
        "-Command",
        f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({_quoted(shortcut)}); "
        f"$s.TargetPath = {_quoted(tmp_path / 'gone' / 'pythonw.exe')}; $s.Save()",
    )
    assert not Path(_shortcut_target(shortcut)[0]).is_file()
    repaired = _powershell(*arguments, "-IfMissing")
    assert repaired.returncode == 0, repaired.stderr
    assert Path(_shortcut_target(shortcut)[0]).is_file()

    # Without -IfMissing (the installer and "Create ... Shortcut.bat") it is always written again.
    os.utime(shortcut, (1_000_000_000, 1_000_000_000))
    assert _powershell(*arguments).returncode == 0
    assert shortcut.stat().st_mtime != 1_000_000_000


def test_starting_from_the_folder_also_creates_the_shortcut() -> None:
    root = updater.application_root()
    run = (root / "scripts" / "run.ps1").read_text(encoding="utf-8")
    setup = (root / "scripts" / "setup.ps1").read_text(encoding="utf-8")

    # The starter adds a missing shortcut before it starts the launcher, and never fails because of it.
    assert run.index("create_shortcut.ps1") < run.index('"-m", "app.launcher"')
    assert "-IfMissing" in run and "NoShortcut" in run
    creation = run[run.index("if (-not $NoShortcut)") : run.index('"-m", "app.launcher"')]
    assert "try" in creation and "catch" in creation
    # The installer checks that the desktop shortcut really exists and only warns when it does not.
    assert 'GetFolderPath("Desktop")' in setup and "The desktop shortcut could not be created" in setup


# -------------------------------------------------------------- loading page


@pytest.fixture()
def application():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_loading_page_shows_each_step_and_its_outcome(application) -> None:
    from app.ui.loading_page import DONE, PENDING, RUNNING, STEP_INSTALL, STEP_LOAD, STEP_OPEN, STEP_UPDATE, WARNING, LoadingPage
    from app.version import APP_NAME, APP_VERSION

    page = LoadingPage(steps=(STEP_UPDATE, STEP_INSTALL, STEP_LOAD, STEP_OPEN))
    page.show_centered()
    application.processEvents()

    assert APP_NAME == "AIGAIKAN Trainer"
    assert page.steps() == (STEP_UPDATE, STEP_INSTALL, STEP_LOAD, STEP_OPEN)
    assert all(page.step_state(step)[0] == PENDING for step in page.steps())
    assert any(APP_VERSION in label.text() for label in page.findChildren(type(page.hint_label)))

    page.set_step(STEP_UPDATE, RUNNING, "Contacting the update server...")
    assert page.step_state(STEP_UPDATE) == (RUNNING, "Contacting the update server...")
    page.set_step(STEP_UPDATE, WARNING, "Offline: starting the installed version")
    page.set_step(STEP_LOAD, DONE)
    assert page.step_state(STEP_UPDATE)[0] == WARNING
    assert page.step_state(STEP_LOAD)[0] == DONE
    assert not page.failed

    page.finish()
    application.processEvents()
    assert not page.isVisible()


@pytest.mark.parametrize("language", ["en", "ja"])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_loading_page_fits_its_fixed_width_with_the_real_style(application, language: str, theme: str) -> None:
    """The launcher applies the application style sheet first, which makes the step names much wider."""
    from app.ui.loading_page import RUNNING, STEP_INSTALL, STEP_LOAD, STEP_OPEN, STEP_UPDATE, WARNING, LoadingPage
    from app.ui.localization import UiTranslator
    from app.ui.styles import build_style

    translator = UiTranslator()
    translator.set_language(language)
    page = LoadingPage(steps=(STEP_UPDATE, STEP_INSTALL, STEP_LOAD, STEP_OPEN), translator=translator, theme=theme)
    # Same rules as the application-wide sheet, applied to this page only so other tests are not restyled.
    page.setStyleSheet(build_style(theme))
    page.set_step(STEP_UPDATE, WARNING, translator.text("Files changed on this PC: not updated"))
    page.set_step(STEP_INSTALL, RUNNING, translator.text("Updating program packages... (takes minutes)"))
    page.show_centered()
    application.processEvents()

    # Long explanations wrap, so nothing is clipped at the fixed loading-page width.
    assert page.minimumSizeHint().width() <= page.width()
    assert page.layout().geometry().right() <= page.rect().right()
    for _indicator, name, detail in page._steps.values():
        assert name.width() >= name.minimumSizeHint().width()
        assert detail.geometry().right() <= detail.parentWidget().rect().right()
    page.close()


def test_loading_page_reports_a_failed_start_in_the_saved_language(application) -> None:
    from app.ui.loading_page import FAILED, STEP_LOAD, LoadingPage
    from app.ui.localization import UiTranslator

    translator = UiTranslator()
    translator.set_language("ja")
    page = LoadingPage(translator=translator, theme="light")
    page.show_centered()
    page.set_step(STEP_LOAD, FAILED)
    page.show_failure("AIGAIKAN Trainer could not start", "No module named 'torch'")
    application.processEvents()

    assert page.failed
    assert page.error_label.isVisible()
    assert "No module named 'torch'" in page.error_label.text()
    assert translator.text("AIGAIKAN Trainer could not start") in page.error_label.text()
    page.close()


def test_every_loading_page_colour_has_a_light_theme_value() -> None:
    from app.ui.styles import DARK_THEME, LIGHT_THEME, theme_colors

    dark, light = theme_colors(DARK_THEME), theme_colors(LIGHT_THEME)

    assert set(dark) == set(light)
    assert dark["series_good"] != light["series_good"]
    assert dark["series_ng"] != light["series_ng"]


def test_nothing_slow_is_imported_before_the_loading_page_can_appear() -> None:
    """The launcher imports these modules before it shows the loading page; PyTorch alone costs seconds."""
    code = (
        "import sys; import app; import app.launcher; import app.main; import app.ui.loading_page; "
        "import app.ui.localization; import app.ui.styles; "
        "print(sorted(name for name in ('torch', 'torchvision', 'anomalib', 'cv2', 'numpy') if name in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip().splitlines()[-1] == "[]"


# ------------------------------------------------- loading the application


def _write_module(folder: Path, name: str, body: str) -> None:
    (folder / f"{name}.py").write_text(body, encoding="utf-8")


def test_slow_modules_are_imported_off_the_ui_thread_while_events_run(
    application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loading page animates from a timer; it must keep firing while the application loads."""
    from PySide6.QtCore import QTimer

    import app.main as application_main

    _write_module(
        tmp_path,
        "slow_startup_part",
        "import threading, time\n"
        "time.sleep(0.6)\n"
        "IMPORTED_ON_MAIN_THREAD = threading.current_thread() is threading.main_thread()\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "slow_startup_part", raising=False)
    ticks: list[int] = []
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()

    application_main._import_in_background("slow_startup_part")
    timer.stop()

    assert sys.modules["slow_startup_part"].IMPORTED_ON_MAIN_THREAD is False
    # A blocked UI thread lets the timer fire not once during the 0.6 s import.  Only "at least once"
    # is asserted: late in the full test run the event loop is shared with whatever earlier tests
    # left behind and turns slowly (3 ticks were measured there, about 25 when run alone).  The
    # subprocess test below measures the real import in a fresh process.
    assert ticks

    # Already imported: nothing to wait for.
    application_main._import_in_background("slow_startup_part")
    monkeypatch.delitem(sys.modules, "slow_startup_part", raising=False)


def test_a_failed_background_import_is_left_to_the_normal_import(
    application, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import app.main as application_main

    _write_module(tmp_path, "broken_startup_part", "raise RuntimeError('installation is damaged')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "broken_startup_part", raising=False)

    # The background attempt never raises: the start-up code imports the module again on the UI
    # thread, and that import is the one whose error reaches the loading page.
    application_main._import_in_background("broken_startup_part")

    assert "broken_startup_part" not in sys.modules
    assert "installation is damaged" in caplog.text
    with pytest.raises(RuntimeError, match="installation is damaged"):
        __import__("broken_startup_part")


def test_loading_the_real_application_does_not_freeze_the_loading_page() -> None:
    """Import the real main window (PyTorch, Anomalib) the way start-up does and watch a UI timer.

    Before 0.4.1 this import ran on the UI thread: the timer did not fire for the whole import
    (8 s on the development PC) and Windows showed the loading page as "not responding".
    """
    code = (
        "import os, sys, threading, time\n"
        "os.environ['QT_QPA_PLATFORM'] = 'offscreen'\n"
        "import app, app.main as application_main\n"
        "from PySide6.QtCore import QTimer\n"
        "from PySide6.QtWidgets import QApplication\n"
        "qapp = QApplication([])\n"
        "ticks = [time.perf_counter()]\n"
        "timer = QTimer(); timer.setInterval(45); timer.timeout.connect(lambda: ticks.append(time.perf_counter())); timer.start()\n"
        "application_main._import_in_background('app.ui.main_window')\n"
        "ticks.append(time.perf_counter())\n"
        "from app.ui.main_window import MainWindow\n"
        "gaps = [b - a for a, b in zip(ticks, ticks[1:])]\n"
        "print('RESULT', 'torch' in sys.modules, len(ticks), round(max(gaps), 2), round(ticks[-1] - ticks[0], 2))\n"
        "sys.stdout.flush(); os._exit(0)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=300
    )

    assert completed.returncode == 0, completed.stderr
    result = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT"))
    _label, torch_loaded, tick_count, longest_gap, duration = result.split()
    assert torch_loaded == "True"
    # The UI thread kept running: many timer ticks and no pause close to the length of the import.
    assert int(tick_count) >= 10, result
    assert float(longest_gap) < max(2.0, float(duration) / 3), result


def test_loading_step_tells_what_it_is_doing_in_the_page_language(application) -> None:
    import app.main as application_main
    from app.ui.loading_page import RUNNING, STEP_LOAD, LoadingPage
    from app.ui.localization import UiTranslator

    translator = UiTranslator()
    translator.set_language("ja")
    page = LoadingPage(translator=translator)
    try:
        for english in ("Loading the AI libraries...", "Preparing the screen..."):
            application_main._loading_step(page, STEP_LOAD, RUNNING, english)
            state, detail = page.step_state(STEP_LOAD)
            assert state == RUNNING
            assert detail == translator.text(english) != english
        # A page without a translator of its own (or no page at all) still works.
        application_main._loading_step(None, STEP_LOAD, RUNNING, "Preparing the screen...")
    finally:
        page.finish()
