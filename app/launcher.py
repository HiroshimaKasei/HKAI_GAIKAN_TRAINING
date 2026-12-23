"""What the desktop shortcut starts: loading page, automatic update, then the main window.

    pythonw -m app.launcher

1. Shows the loading page at once.
2. Looks for a newer version and installs it when that is safe (``app.core.updater``).
3. After an update, starts itself again so that the new code is what runs; when the update also
   changed the pinned packages, hands over to ``scripts/setup.ps1`` in a visible console first.
4. On a PC that still runs from the Conda environment of an earlier version, offers to move to the
   ``.venv`` folder (``app.core.environment``); "Later" starts the application as before.
5. Otherwise opens the main window in this same process (``app.main``).

A problem with the update never prevents the installed version from starting.
"""

from __future__ import annotations

from argparse import ArgumentParser
import logging
import os
from pathlib import Path
import subprocess
import sys

from app.core import environment, updater
from app.core.settings_manager import SettingsManager

# What the loading page says for each outcome of the update check: (state, English text).
UPDATE_MESSAGES = {
    updater.UP_TO_DATE: ("done", "Up to date"),
    updater.UPDATED: ("done", "New version found"),
    updater.DISABLED: ("skipped", "Automatic update is off"),
    updater.NO_GIT: ("warning", "Git is not installed: not updated"),
    updater.NOT_A_CHECKOUT: ("skipped", "No update source"),
    updater.WRONG_REMOTE: ("skipped", "No update source"),
    updater.LOCAL_CHANGES: ("warning", "Files changed on this PC: not updated"),
    updater.NO_UPSTREAM: ("skipped", "No update source"),
    updater.OFFLINE: ("warning", "Offline: starting the installed version"),
    updater.DIVERGED: ("warning", "Not updated (call an engineer)"),
    updater.FAILED: ("warning", "Check failed: starting the installed version"),
}


_INSTANCE_LOCK: object | None = None


def _log_to_file_when_windowless(settings_manager: SettingsManager) -> None:
    """pythonw has no console, so keep the log where it can be read after a failed start."""
    if sys.stderr is not None and sys.stdout is not None:
        return
    try:
        log_directory = settings_manager.app_data_directory() / "logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        stream = open(log_directory / "launcher.log", "w", encoding="utf-8", buffering=1)  # noqa: SIM115
    except OSError:
        stream = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    sys.stdout = sys.stdout or stream
    sys.stderr = sys.stderr or stream


def _revision_text(result: updater.UpdateResult) -> str:
    if result.previous_revision and result.current_revision and result.updated:
        return f" ({result.previous_revision} → {result.current_revision})"
    if result.current_revision and result.code == updater.UP_TO_DATE:
        return f" ({result.current_revision})"
    return ""


def describe_update(result: updater.UpdateResult, translate) -> tuple[str, str]:
    """Return the loading-page state and the translated sentence for an update result."""
    state, english = UPDATE_MESSAGES.get(result.code, ("warning", "Check failed: starting the installed version"))
    return state, translate(english) + _revision_text(result)


def _run_update_check(root: Path) -> updater.UpdateResult:
    """Run the update check on a worker thread while the loading page keeps animating."""
    from PySide6.QtCore import QEventLoop, QThread

    class _UpdateThread(QThread):
        def __init__(self) -> None:
            super().__init__()
            self.result = updater.UpdateResult(updater.FAILED)

        def run(self) -> None:  # noqa: D102 - Qt override
            try:
                self.result = updater.check_and_update(root)
            except Exception as exc:  # noqa: BLE001 - an update problem must not stop the start-up
                logging.exception("Update check failed")
                self.result = updater.UpdateResult(updater.FAILED, detail=str(exc))

    thread = _UpdateThread()
    loop = QEventLoop()
    thread.finished.connect(loop.quit)
    thread.start()
    loop.exec()
    thread.wait()
    return thread.result


def _console_python() -> str:
    """Return python.exe next to the running pythonw.exe (the installer needs a console)."""
    executable = Path(sys.executable)
    candidate = executable.with_name("python.exe")
    return str(candidate if candidate.is_file() else executable)


def restart_command(result: updater.UpdateResult) -> list[str]:
    """Return the command that starts the freshly updated application."""
    command = [sys.executable, "-m", "app.launcher", "--no-update"]
    if result.previous_revision and result.current_revision:
        command += ["--updated-from", result.previous_revision, "--updated-to", result.current_revision]
    return command


def package_update_command(root: Path) -> list[str]:
    """Return the command that brings the installed packages up to date and restarts the application."""
    return [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(root / "scripts" / "setup.ps1"),
        "-UpdatePackages",
        "-PythonPath",
        _console_python(),
        "-WaitForProcessId",
        str(os.getpid()),
        "-StartAfter",
    ]


def move_command(root: Path) -> list[str]:
    """Return the command that installs into ``.venv`` and then starts the application again."""
    script = str(root / "scripts" / "setup.ps1")
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "-StartAfter"]


def _ask_to_move(translate) -> bool:
    """Ask the operator whether to move this PC to ``.venv`` now."""
    from PySide6.QtWidgets import QMessageBox

    box = QMessageBox()
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(translate("AIGAIKAN Trainer"))
    box.setText(translate("AIGAIKAN Trainer no longer uses Conda. Move this PC to the new environment now?"))
    box.setInformativeText(
        translate(
            "This needs the internet and several minutes, more on a slow connection. Projects, trained models and "
            "settings stay as they are. With Later, the program starts as before and asks again in a week."
        )
    )
    move = box.addButton(translate("Move Now"), QMessageBox.ButtonRole.AcceptRole)
    later = box.addButton(translate("Later"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(later)
    box.setEscapeButton(later)
    box.exec()
    return box.clickedButton() is move


def _start_detached(command: list[str], root: Path, console: bool = False) -> bool:
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NEW_CONSOLE if console else getattr(subprocess, "DETACHED_PROCESS", 0)
    try:
        subprocess.Popen(command, cwd=str(root), creationflags=flags, close_fds=True)  # noqa: S603
    except OSError:
        logging.exception("Could not start %s", command[0])
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Run the start-up sequence; returns the process exit code."""
    parser = ArgumentParser(prog="app.launcher")
    parser.add_argument("--no-update", action="store_true", help="start without looking for a newer version")
    parser.add_argument("--skip-package-check", action="store_true", help="do not compare the installed packages")
    parser.add_argument("--environment-checked", action="store_true", help="stay in the Python that runs now")
    parser.add_argument("--updated-from", default="")
    parser.add_argument("--updated-to", default="")
    given = sys.argv[1:] if argv is None else argv
    arguments, _unknown = parser.parse_known_args(given)

    settings_manager = SettingsManager()
    _log_to_file_when_windowless(settings_manager)

    root = updater.application_root()
    in_place = arguments.environment_checked or environment.runs_in_own_environment(root)
    if not in_place and (own_python := environment.finished_environment_python(root)) is not None:
        # An old shortcut (for example one pinned to the taskbar) started the earlier environment.
        if _start_detached([str(own_python), "-m", "app.launcher", "--environment-checked", *given], root):
            return 0

    import app.main as application_main

    application_main.configure_logging()
    try:
        from PySide6.QtCore import QLockFile
        from PySide6.QtWidgets import QMessageBox

        from app.ui.loading_page import DONE, RUNNING, SKIPPED, STEP_INSTALL, STEP_LOAD, STEP_OPEN, STEP_UPDATE, LoadingPage
        from app.ui.localization import UiTranslator
        from app.ui.styles import apply_theme
    except Exception:  # noqa: BLE001 - reported by app.main, which explains how to install
        logging.exception("The user interface could not be loaded")
        return application_main.main()

    application = application_main.create_application()
    preferences = settings_manager.load_ui_preferences()
    application.setProperty("ui_theme", preferences.theme)
    apply_theme(application, preferences.theme)
    translator = UiTranslator()
    translator.set_language(preferences.language)

    # One instance at a time: a second double-click must not start a second update or window.
    settings_manager.app_data_directory().mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(settings_manager.app_data_directory() / "launcher.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(200):
        QMessageBox.information(
            None,
            translator.text("AIGAIKAN Trainer"),
            translator.text("AIGAIKAN Trainer is already running. Look for its window on the taskbar."),
        )
        return 0
    global _INSTANCE_LOCK  # noqa: PLW0603 - kept alive (and locked) until the process ends
    _INSTANCE_LOCK = lock

    loading = LoadingPage(
        steps=(STEP_UPDATE, STEP_INSTALL, STEP_LOAD, STEP_OPEN),
        translator=translator,
        theme=preferences.theme,
    )
    loading.show_centered()

    if arguments.no_update:
        if arguments.updated_from and arguments.updated_to:
            loading.set_step(STEP_UPDATE, DONE, translator.text("New version found"))
            loading.set_step(
                STEP_INSTALL, DONE, f"{translator.text('Updated')} ({arguments.updated_from} → {arguments.updated_to})"
            )
        else:
            loading.set_step(STEP_UPDATE, SKIPPED, translator.text("Not checked"))
            loading.set_step(STEP_INSTALL, SKIPPED, translator.text("Not needed"))
    else:
        loading.set_step(STEP_UPDATE, RUNNING, translator.text("Contacting the update server..."))
        result = _run_update_check(root)
        state, sentence = describe_update(result, translator.text)
        if result.updated:
            loading.set_step(STEP_UPDATE, DONE, sentence)
            loading.set_step(STEP_INSTALL, RUNNING, translator.text("Applying the update..."))
            lock.unlock()
            if not arguments.skip_package_check and updater.packages_need_update(root):
                loading.set_step(STEP_INSTALL, RUNNING, translator.text("Updating program packages... (takes minutes)"))
                if _start_detached(package_update_command(root), root, console=True):
                    return 0
            elif _start_detached(restart_command(result), root):
                return 0
            # The new process could not be started: carry on with the code already loaded.
            lock.tryLock(200)
            loading.set_step(STEP_INSTALL, "warning", translator.text("Restart the application to use the new version"))
        else:
            loading.set_step(STEP_UPDATE, state, sentence)
            loading.set_step(STEP_INSTALL, SKIPPED, translator.text("Not needed"))

    if not arguments.skip_package_check and not arguments.no_update and updater.packages_need_update(root):
        # An earlier package update did not finish (for example the PC was offline): try again.
        loading.set_step(STEP_INSTALL, RUNNING, translator.text("Updating program packages... (takes minutes)"))
        lock.unlock()
        if _start_detached(package_update_command(root), root, console=True):
            return 0
        lock.tryLock(200)

    if not in_place and environment.should_ask_to_move(root):
        if _ask_to_move(translator.text):
            lock.unlock()
            if _start_detached(move_command(root), root, console=True):
                return 0
            lock.tryLock(200)
        else:
            environment.remember_later(root)

    try:
        return application_main.main(application=application, loading=loading)
    except Exception as exc:  # noqa: BLE001 - shown on the loading page, which is the only window so far
        logging.exception("The application could not start")
        loading.set_step(STEP_LOAD, "failed", "")
        loading.set_step(STEP_OPEN, "pending", "")
        loading.show_failure(
            "AIGAIKAN Trainer could not start",
            f"{exc}\n{translator.text('Run Install AIGAIKAN Trainer.bat to repair the installation. Click to close.')}",
        )
        return application.exec() or 1


if __name__ == "__main__":
    raise SystemExit(main())
