"""OpenSSH transport to Colab runtimes through `colab ssh --proxy-mode`."""

from __future__ import annotations

import hashlib
import logging
import os
import shlex
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Sequence

if __package__:
    from .colab_cli import ColabCli, validate_colab_session_name
    from .vast_ssh import VastSshConnection, VastSshError, VastSshRunner
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli, validate_colab_session_name
    from vast_ssh import VastSshConnection, VastSshError, VastSshRunner

logger = logging.getLogger(__name__)

COLAB_SSH_IDENTITY_FILE_ENV = "COMFY_MODAL_COLAB_SSH_IDENTITY_FILE"
COLAB_REMOTE_ENVIRONMENT_FILE = PurePosixPath("/opt/comfy-remote/colab-env.sh")
DEFAULT_COLAB_CONTROL_PERSIST_SECONDS = 600
_COLAB_SSH_PORT = 22


def colab_control_directory() -> Path:
    """Return a short private directory for OpenSSH multiplexing sockets.

    Unix socket paths are limited to roughly 104 bytes on macOS, so the macOS
    per-user temporary directory is too long; a fixed /tmp path keyed by UID is
    used instead.
    """
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    directory = base / f"comfy-colab-ssh-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.stat().st_uid != os.getuid():
        raise VastSshError(
            f"Refusing to use Colab SSH control directory {directory} owned by "
            "another user."
        )
    os.chmod(directory, 0o700)
    return directory


def wrap_remote_command(remote_argv: Sequence[str]) -> str:
    """Run one argv after loading the worker environment when it exists.

    Colab SSH sessions start with a minimal environment, so the worker's PATH,
    PYTHONPATH, and runtime identity are sourced from a bootstrap-written file.
    """
    environment_file = shlex.quote(str(COLAB_REMOTE_ENVIRONMENT_FILE))
    return (
        f"if [ -f {environment_file} ]; then . {environment_file}; fi; "
        f"exec {shlex.join([str(value) for value in remote_argv])}"
    )


@dataclass
class ColabSshRunner(VastSshRunner):
    """Run argv-safe commands on one Colab runtime over a multiplexed bridge.

    Colab limits concurrent SSH sessions per runtime, so every command shares
    one OpenSSH ControlMaster connection (one WebSocket) per session.
    """

    session_name: str = ""
    colab_cli: ColabCli | None = None
    identity_file: Path | None = None
    control_directory: Path | None = None
    control_persist_seconds: int = DEFAULT_COLAB_CONTROL_PERSIST_SECONDS
    _control_path: str = field(init=False, default="", repr=False)

    def __post_init__(self) -> None:
        """Validate the session and prepare private trust and control state."""
        validate_colab_session_name(self.session_name)
        if self.colab_cli is None:
            raise ValueError("ColabSshRunner requires a ColabCli.")
        super().__post_init__()
        directory = self.control_directory or colab_control_directory()
        digest = hashlib.sha256(self.session_name.encode("utf-8")).hexdigest()[:20]
        self._control_path = str(directory / digest)

    def command(self, remote_argv: Sequence[str]) -> list[str]:
        """Return the local OpenSSH argv for one remote argv sequence."""
        if not remote_argv:
            raise ValueError("remote_argv must contain at least one command value.")
        normalized_argv = [str(value) for value in remote_argv]
        if any("\x00" in value for value in normalized_argv):
            raise ValueError("remote_argv must not contain null bytes.")
        assert self.colab_cli is not None
        proxy_command = shlex.join(
            self.colab_cli.proxy_command(self.session_name, self.identity_file)
        )
        command = [
            self.ssh_binary,
            "-o",
            "BatchMode=yes",
            "-o",
            f"ProxyCommand={proxy_command}",
            "-o",
            f"HostKeyAlias=colab-{self.session_name}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"UserKnownHostsFile={self.connection.known_hosts_path}",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            f"ConnectTimeout={self.connect_timeout_seconds}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self._control_path}",
            "-o",
            f"ControlPersist={self.control_persist_seconds}",
        ]
        if self.identity_file is not None:
            command.extend(("-i", str(_private_key_path(self.identity_file))))
        command.extend(
            ("--", self.connection.target, wrap_remote_command(normalized_argv))
        )
        return command


def colab_ssh_runner(
    *,
    session_name: str,
    colab_cli: ColabCli,
    user_directory: Path,
    identity_file: Path | None = None,
) -> ColabSshRunner:
    """Build one runner for a named Colab session with a dedicated trust store."""
    return ColabSshRunner(
        connection=VastSshConnection(
            host=f"colab-{validate_colab_session_name(session_name)}",
            port=_COLAB_SSH_PORT,
            known_hosts_path=(
                user_directory.expanduser().resolve()
                / "comfyui-modal"
                / "colab-known-hosts"
            ),
        ),
        session_name=session_name,
        colab_cli=colab_cli,
        identity_file=identity_file,
        connect_timeout_seconds=60,
        command_timeout_seconds=300.0,
    )


def _private_key_path(identity_file: Path) -> Path:
    """Return the private key OpenSSH needs when a `.pub` path was configured."""
    if identity_file.suffix == ".pub":
        private_key = identity_file.with_suffix("")
        if private_key.is_file():
            return private_key
    return identity_file


__all__ = [
    "COLAB_REMOTE_ENVIRONMENT_FILE",
    "COLAB_SSH_IDENTITY_FILE_ENV",
    "ColabSshRunner",
    "colab_control_directory",
    "colab_ssh_runner",
    "wrap_remote_command",
]
