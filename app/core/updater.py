"""Safe self-update of a Git checkout of this application.

The desktop shortcut starts ``app.launcher``, which calls :func:`check_and_update` before the
main window is built.  The update is deliberately conservative:

* only a fast-forward of the current branch from its ``origin`` upstream is ever applied;
* nothing is reset, stashed, cleaned or overwritten, so local work is never lost;
* a checkout whose ``origin`` is not this project's repository is left alone;
* every failure (no Git, no network, local changes, diverged history) leaves the installed
  version untouched and is reported as a code the loading page can explain.

No function here raises for an ordinary failure; they return an :class:`UpdateResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

# Repositories this application may update itself from (compared after normalisation).
EXPECTED_REPOSITORIES = frozenset({"github.com/hiroshimakasei/hkai_gaikan_training"})

DISABLE_ENVIRONMENT_VARIABLE = "AIGAIKAN_TRAINER_NO_UPDATE"
STATE_DIRECTORY_NAME = ".aigaikan"
DISABLE_FILE_NAME = "no_update"
INSTALL_STATE_FILE_NAME = "install_state.json"

UP_TO_DATE = "up_to_date"
UPDATED = "updated"
DISABLED = "disabled"
NO_GIT = "no_git"
NOT_A_CHECKOUT = "not_git"
WRONG_REMOTE = "wrong_remote"
LOCAL_CHANGES = "local_changes"
NO_UPSTREAM = "no_upstream"
OFFLINE = "offline"
DIVERGED = "diverged"
FAILED = "failed"

FETCH_TIMEOUT_SECONDS = 25
COMMAND_TIMEOUT_SECONDS = 15


@dataclass(frozen=True, slots=True)
class UpdateResult:
    """What the update check did."""

    code: str
    previous_revision: str = ""
    current_revision: str = ""
    new_commits: int = 0
    detail: str = ""

    @property
    def updated(self) -> bool:
        """Return whether new code was installed and the application must be restarted."""
        return self.code == UPDATED

    @property
    def is_problem(self) -> bool:
        """Return whether the check could not confirm that the newest version is installed."""
        return self.code not in {UP_TO_DATE, UPDATED, DISABLED}


def application_root() -> Path:
    """Return the folder that holds the ``app`` package (the checkout root)."""
    return Path(__file__).resolve().parents[2]


def normalize_repository(url: str) -> str:
    """Return ``host/owner/name`` in lower case for an HTTPS or SSH Git remote URL."""
    value = url.strip()
    scp_like = re.fullmatch(r"(?:[^@/\s]+@)?([^:/\s]+):(?!//)(.+)", value)
    if scp_like:
        value = f"{scp_like.group(1)}/{scp_like.group(2)}"
    else:
        value = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", value)
        value = re.sub(r"^[^@/]+@", "", value)  # credentials embedded in the URL
    value = value.rstrip("/")
    if value.lower().endswith(".git"):
        value = value[:-4]
    return value.lower()


def find_git() -> str | None:
    """Return the Git executable, also looking where Git for Windows installs without PATH."""
    found = shutil.which("git")
    if found:
        return found
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(variable)
        if not base:
            continue
        for relative in (("Git", "cmd", "git.exe"), ("Programs", "Git", "cmd", "git.exe")):
            candidate = Path(base).joinpath(*relative)
            if candidate.is_file():
                return str(candidate)
    return None


def _run_git(git: str, root: Path, *arguments: str, timeout: float = COMMAND_TIMEOUT_SECONDS) -> tuple[int, str]:
    """Run one Git command without a console window or any credential prompt."""
    environment = dict(os.environ)
    environment["GIT_TERMINAL_PROMPT"] = "0"
    environment["GCM_INTERACTIVE"] = "never"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        completed = subprocess.run(
            [git, "-c", "credential.interactive=never", "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=environment,
            stdin=subprocess.DEVNULL,
            creationflags=creation_flags,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, "timed out"
    except OSError as exc:
        return 127, str(exc)
    return completed.returncode, (completed.stdout or "").strip() or (completed.stderr or "").strip()


def updates_disabled(root: Path) -> bool:
    """Return whether the operator switched the automatic update off for this installation."""
    if os.environ.get(DISABLE_ENVIRONMENT_VARIABLE, "").strip() not in {"", "0"}:
        return True
    return (root / STATE_DIRECTORY_NAME / DISABLE_FILE_NAME).exists()


def check_and_update(
    root: Path | None = None,
    git: str | None = None,
    expected_repositories: frozenset[str] = EXPECTED_REPOSITORIES,
    fetch_timeout: float = FETCH_TIMEOUT_SECONDS,
) -> UpdateResult:
    """Fast-forward the checkout at ``root`` to its ``origin`` upstream when that is safe."""
    root = (root or application_root()).resolve()
    if updates_disabled(root):
        return UpdateResult(DISABLED)
    git = git or find_git()
    if not git:
        return UpdateResult(NO_GIT)

    code, top_level = _run_git(git, root, "rev-parse", "--show-toplevel")
    if code != 0 or not top_level:
        return UpdateResult(NOT_A_CHECKOUT)
    try:
        same_folder = Path(top_level).resolve() == root
    except OSError:
        same_folder = False
    if not same_folder:
        # The application sits inside somebody else's repository: never pull that.
        return UpdateResult(NOT_A_CHECKOUT)

    code, head = _run_git(git, root, "rev-parse", "--short", "HEAD")
    if code != 0:
        return UpdateResult(NOT_A_CHECKOUT)

    code, remote = _run_git(git, root, "remote", "get-url", "origin")
    if code != 0 or normalize_repository(remote) not in expected_repositories:
        return UpdateResult(WRONG_REMOTE, head, head)

    code, changes = _run_git(git, root, "status", "--porcelain", "--untracked-files=no")
    if code != 0 or changes:
        return UpdateResult(LOCAL_CHANGES, head, head)

    code, upstream = _run_git(git, root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    if code != 0 or not upstream.startswith("origin/"):
        return UpdateResult(NO_UPSTREAM, head, head)

    code, output = _run_git(git, root, "fetch", "--quiet", "origin", timeout=fetch_timeout)
    if code != 0:
        return UpdateResult(OFFLINE, head, head, detail=output[-300:])

    code, behind = _run_git(git, root, "rev-list", "--count", "HEAD..@{upstream}")
    if code != 0 or not behind.isdigit():
        return UpdateResult(FAILED, head, head, detail=behind[-300:])
    if int(behind) == 0:
        return UpdateResult(UP_TO_DATE, head, head)

    code, ahead = _run_git(git, root, "rev-list", "--count", "@{upstream}..HEAD")
    if code != 0 or not ahead.isdigit() or int(ahead) > 0:
        return UpdateResult(DIVERGED, head, head, int(behind))

    code, output = _run_git(git, root, "merge", "--ff-only", "--quiet", "@{upstream}", timeout=60)
    if code != 0:
        return UpdateResult(FAILED, head, head, int(behind), output[-300:])
    code, new_head = _run_git(git, root, "rev-parse", "--short", "HEAD")
    return UpdateResult(UPDATED, head, new_head if code == 0 else "", int(behind))


# ------------------------------------------------------------ installed packages


def requirements_fingerprint(root: Path | None = None) -> str:
    """Return a hash of every pinned requirement file, so a changed pin is noticed after an update."""
    root = (root or application_root()).resolve()
    digest = hashlib.sha256()
    for path in sorted((root / "requirements").glob("*.txt"), key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        # Line endings differ between checkouts (autocrlf); they must not look like a change.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def read_install_state(root: Path | None = None) -> dict[str, object]:
    """Return what the installer recorded, or an empty mapping when it never ran here."""
    root = (root or application_root()).resolve()
    path = root / STATE_DIRECTORY_NAME / INSTALL_STATE_FILE_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def packages_need_update(root: Path | None = None) -> bool:
    """Return whether the pinned packages changed since the installer last ran.

    An installation without a recorded state (set up by hand) is never forced to reinstall.
    """
    recorded = read_install_state(root).get("requirements_sha256")
    if not isinstance(recorded, str) or not recorded:
        return False
    return recorded != requirements_fingerprint(root)


if __name__ == "__main__":
    # ``python -m app.core.updater --fingerprint`` is used by scripts/setup.ps1 to record the state.
    if "--fingerprint" in sys.argv[1:]:
        print(requirements_fingerprint())
    else:
        outcome = check_and_update()
        print(json.dumps({"code": outcome.code, "from": outcome.previous_revision, "to": outcome.current_revision}))
