"""Locate or install the Google Colab CLI and the SSH key Colab accepts.

The CLI is installed into a private virtual environment below the ComfyUI user
directory, so it never changes the user's global tools or ComfyUI's own
environment.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Mapping

if __package__:
    from .colab_cli import ColabCli, ColabCliError, resolve_colab_binary
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli, ColabCliError, resolve_colab_binary

logger = logging.getLogger(__name__)

COLAB_CLI_REQUIREMENT_ENV = "COMFY_MODAL_COLAB_CLI_REQUIREMENT"
DEFAULT_COLAB_CLI_REQUIREMENT = "google-colab-cli>=0.8.1"
COLAB_CLI_MINIMUM_PYTHON = (3, 12)
_INSTALL_TIMEOUT_SECONDS = 600.0
_INSTALL_LOCK = threading.Lock()
_DEFAULT_SSH_KEY_NAMES = ("id_ed25519", "id_ecdsa")

StatusCallback = Callable[[str], None]
SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


def managed_colab_cli_root(user_directory: Path) -> Path:
    """Return the private directory holding the managed Colab CLI install."""
    return user_directory.expanduser().resolve() / "comfyui-modal" / "colab-cli"


def managed_colab_binary(user_directory: Path) -> Path:
    """Return where the managed install places the `colab` executable."""
    return managed_colab_cli_root(user_directory) / "venv" / "bin" / "colab"


def find_colab_binary(
    user_directory: Path,
    environment: Mapping[str, str] | None = None,
) -> Path | None:
    """Return an existing `colab` executable, or None when none is installed."""
    try:
        return resolve_colab_binary(
            environment,
            extra_candidates=(managed_colab_binary(user_directory),),
        )
    except ColabCliError:
        return None


def ensure_colab_cli(
    user_directory: Path,
    *,
    environment: Mapping[str, str] | None = None,
    status_callback: StatusCallback | None = None,
    run: SubprocessRunner = subprocess.run,
) -> ColabCli:
    """Return a usable Colab CLI, installing it privately when it is missing."""
    binary = find_colab_binary(user_directory, environment)
    if binary is None:
        binary = install_colab_cli(
            user_directory,
            environment=environment,
            status_callback=status_callback,
            run=run,
        )
    return ColabCli.from_environment(environment, binary=binary)


def install_colab_cli(
    user_directory: Path,
    *,
    environment: Mapping[str, str] | None = None,
    status_callback: StatusCallback | None = None,
    run: SubprocessRunner = subprocess.run,
) -> Path:
    """Install the Colab CLI into a private virtual environment and return it."""
    source = os.environ if environment is None else environment
    requirement = str(
        source.get(COLAB_CLI_REQUIREMENT_ENV) or DEFAULT_COLAB_CLI_REQUIREMENT
    ).strip()
    binary = managed_colab_binary(user_directory)
    with _INSTALL_LOCK:
        if binary.is_file():
            return binary
        venv = binary.parent.parent
        _emit(status_callback, "Installing the Google Colab CLI")
        logger.info("Installing %s into %s.", requirement, venv)
        for command in _install_commands(venv, requirement):
            _run_install_step(command, run)
        if not binary.is_file():
            raise ColabCliError(
                f"Installing {requirement} finished, but {binary} does not exist."
            )
        _emit(status_callback, "Installed the Google Colab CLI")
        return binary


def _install_commands(venv: Path, requirement: str) -> list[list[str]]:
    """Return the venv and install commands, preferring uv when available."""
    venv_python = venv / "bin" / "python"
    uv = shutil.which("uv")
    if uv is not None:
        minimum = ".".join(str(part) for part in COLAB_CLI_MINIMUM_PYTHON)
        return [
            [uv, "venv", "--allow-existing", "--python", f">={minimum}", str(venv)],
            [uv, "pip", "install", "--python", str(venv_python), requirement],
        ]
    if sys.version_info < COLAB_CLI_MINIMUM_PYTHON:
        raise ColabCliError(
            "The Google Colab CLI needs Python 3.12 or newer, but ComfyUI runs "
            f"Python {sys.version_info.major}.{sys.version_info.minor} and `uv` is "
            "not installed. Install uv (https://docs.astral.sh/uv/) or run "
            "`pipx install google-colab-cli`, then try again."
        )
    return [
        [sys.executable, "-m", "venv", str(venv)],
        [str(venv_python), "-m", "pip", "install", "--quiet", requirement],
    ]


def _run_install_step(command: list[str], run: SubprocessRunner) -> None:
    """Run one installation command and raise its output tail on failure."""
    try:
        completed = run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_INSTALL_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ColabCliError(f"Could not install the Google Colab CLI: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[-2000:]
        raise ColabCliError(
            "Installing the Google Colab CLI failed "
            f"(exit status {completed.returncode}): {detail or 'no output'}"
        )


def ensure_colab_ssh_identity(
    user_directory: Path,
    *,
    home: Path | None = None,
    run: SubprocessRunner = subprocess.run,
) -> Path | None:
    """Return a dedicated key when the user has no key type Colab accepts.

    Colab rejects RSA keys, and `colab ssh` only discovers `id_ed25519` and
    `id_ecdsa`. Returns None when one of those exists, so the CLI's own key
    discovery applies.
    """
    ssh_directory = (home or Path.home()) / ".ssh"
    if any((ssh_directory / f"{name}.pub").is_file() for name in _DEFAULT_SSH_KEY_NAMES):
        return None
    key = managed_colab_cli_root(user_directory) / "ssh" / "id_ed25519"
    if key.is_file() and key.with_suffix(".pub").is_file():
        return key
    key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    logger.info("Creating a dedicated ed25519 SSH key for Colab at %s.", key)
    try:
        completed = run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "comfyui-colab", "-f", str(key)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ColabCliError(f"Could not create an SSH key for Colab: {exc}") from exc
    if completed.returncode != 0:
        raise ColabCliError(
            f"ssh-keygen failed: {(completed.stderr or completed.stdout).strip()}"
        )
    return key


def _emit(callback: StatusCallback | None, message: str) -> None:
    """Forward one installation update when a callback is available."""
    if callback is not None:
        callback(message)


__all__ = [
    "COLAB_CLI_REQUIREMENT_ENV",
    "DEFAULT_COLAB_CLI_REQUIREMENT",
    "ensure_colab_cli",
    "ensure_colab_ssh_identity",
    "find_colab_binary",
    "install_colab_cli",
    "managed_colab_binary",
    "managed_colab_cli_root",
]
