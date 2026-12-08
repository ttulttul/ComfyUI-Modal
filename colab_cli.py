"""Typed subprocess wrapper around the Google Colab CLI (`colab`)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

COLAB_CLI_BINARY_ENV = "COMFY_MODAL_COLAB_CLI"
COLAB_CLI_CONFIG_ENV = "COMFY_MODAL_COLAB_CLI_CONFIG"
COLAB_CLI_AUTH_ENV = "COMFY_MODAL_COLAB_CLI_AUTH"
DEFAULT_COLAB_CLI_TIMEOUT_SECONDS = 120.0
DEFAULT_COLAB_ALLOCATION_TIMEOUT_SECONDS = 600.0
_CANCELLATION_POLL_SECONDS = 0.25
_TERMINATE_GRACE_SECONDS = 5.0
_SESSION_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{2,62}$")
_SESSION_LINE_PATTERN = re.compile(
    r"^\[(?P<name>[^\]]*)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hardware>[^|]+)"
)
_ALLOCATION_REFUSAL_MARKERS = (
    "allocation refused",
    "backend rejected accelerator",
    "returned http 502",
    "returned http 503",
    "returned http 504",
    "timed out",
)


class ColabCliError(RuntimeError):
    """Raised when the Colab CLI is missing or a command fails."""


class ColabCapacityUnavailableError(ColabCliError):
    """Raised when Colab refuses to allocate the requested accelerator."""


class ColabCliCancelledError(ColabCliError):
    """Raised when a prompt cancellation stopped a running Colab CLI command."""


@dataclass(frozen=True)
class ColabSessionListing:
    """Describe one server-side Colab assignment printed by `colab sessions`."""

    name: str | None
    endpoint: str
    hardware: str


@dataclass(frozen=True)
class ColabCliResult:
    """Capture one completed Colab CLI command."""

    stdout: str
    stderr: str
    returncode: int


def validate_colab_session_name(name: str) -> str:
    """Return a session name safe for argv, SSH aliases, and state files."""
    if not _SESSION_NAME_PATTERN.fullmatch(name):
        raise ValueError(
            "Colab session names must be 3-63 lowercase letters, digits, or hyphens."
        )
    return name


def resolve_colab_binary(
    environment: Mapping[str, str] | None = None,
    *,
    extra_candidates: Sequence[Path] = (),
) -> Path:
    """Locate the `colab` executable as an absolute path.

    OpenSSH runs a ProxyCommand in a non-login shell, so a bare `colab` that is
    only on an interactive PATH would fail there.
    """
    source = os.environ if environment is None else environment
    configured = str(source.get(COLAB_CLI_BINARY_ENV) or "").strip()
    candidates = [Path(configured).expanduser()] if configured else []
    discovered = shutil.which("colab")
    if discovered:
        candidates.append(Path(discovered))
    candidates.append(Path.home() / ".local" / "bin" / "colab")
    candidates.extend(extra_candidates)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise ColabCliError(
        "The Google Colab CLI is not installed. Click Login on the Google Colab "
        "Configuration node to install it, install it yourself with "
        "`uv tool install google-colab-cli`, or set "
        f"{COLAB_CLI_BINARY_ENV} to the absolute path of `colab`."
    )


def parse_session_listing(output: str) -> tuple[ColabSessionListing, ...]:
    """Parse `colab sessions` lines such as `[name] endpoint | Hardware: L4 | ...`."""
    listings: list[ColabSessionListing] = []
    for raw_line in output.splitlines():
        match = _SESSION_LINE_PATTERN.match(raw_line.strip())
        if match is None:
            continue
        name = match.group("name").strip()
        listings.append(
            ColabSessionListing(
                name=None if name in {"", "?"} else name,
                endpoint=match.group("endpoint").strip(),
                hardware=match.group("hardware").strip(),
            )
        )
    return tuple(listings)


@dataclass
class ColabCli:
    """Run the Colab CLI non-interactively with argv-safe arguments."""

    binary: Path
    config_path: Path | None = None
    auth_mode: str | None = None
    timeout_seconds: float = DEFAULT_COLAB_CLI_TIMEOUT_SECONDS
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = field(
        default=subprocess.run,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Validate optional global CLI options."""
        if self.auth_mode is not None and self.auth_mode not in {"oauth2", "adc"}:
            raise ValueError("Colab CLI auth mode must be oauth2 or adc.")
        if self.config_path is not None and not self.config_path.is_absolute():
            raise ValueError("Colab CLI config path must be absolute.")

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str] | None = None,
        *,
        binary: Path | None = None,
    ) -> "ColabCli":
        """Resolve the binary and optional global options from the environment."""
        source = os.environ if environment is None else environment
        raw_config = str(source.get(COLAB_CLI_CONFIG_ENV) or "").strip()
        raw_auth = str(source.get(COLAB_CLI_AUTH_ENV) or "").strip().casefold()
        return cls(
            binary=binary or resolve_colab_binary(source),
            config_path=Path(raw_config).expanduser().resolve() if raw_config else None,
            auth_mode=raw_auth or None,
        )

    def global_arguments(self) -> list[str]:
        """Return global options that every invocation, including ProxyCommand, needs."""
        arguments: list[str] = []
        if self.auth_mode is not None:
            arguments.extend(("--auth", self.auth_mode))
        if self.config_path is not None:
            arguments.extend(("--config", str(self.config_path)))
        return arguments

    def command(self, arguments: Sequence[str]) -> list[str]:
        """Return the full argv for one Colab CLI subcommand."""
        return [str(self.binary), *self.global_arguments(), *arguments]

    def run(
        self,
        arguments: Sequence[str],
        *,
        input_text: str | None = None,
        timeout_seconds: float | None = None,
        check: bool = True,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> ColabCliResult:
        """Run one subcommand and raise an actionable error on failure.

        With a cancellation check, the command is polled and terminated as soon
        as the check reports cancellation, instead of blocking until it ends.
        """
        argv = self.command(arguments)
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        logger.debug("Running Colab CLI command=%s.", arguments[0] if arguments else "")
        try:
            if cancellation_check is not None:
                completed = _run_cancellable(
                    argv,
                    input_text=input_text,
                    timeout_seconds=timeout,
                    cancellation_check=cancellation_check,
                )
            else:
                completed = self.run_subprocess(
                    argv,
                    input=input_text,
                    stdin=None if input_text is not None else subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
        except FileNotFoundError as exc:
            raise ColabCliError(f"Colab CLI {self.binary} is not executable.") from exc
        except subprocess.TimeoutExpired as exc:
            raise ColabCliError(
                f"Colab CLI `{arguments[0]}` timed out after {timeout:.0f}s."
            ) from exc
        result = ColabCliResult(
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            returncode=completed.returncode,
        )
        if check and result.returncode != 0:
            raise _command_error(arguments, result)
        return result

    def create_session(
        self,
        name: str,
        *,
        gpu_type: str,
        high_mem: bool,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> None:
        """Allocate one named GPU runtime with `colab new`."""
        arguments = ["new", "-s", validate_colab_session_name(name), "--gpu", gpu_type]
        if high_mem:
            arguments.append("--high-mem")
        logger.info(
            "Allocating Colab runtime session=%s gpu=%s high_mem=%s.",
            name,
            gpu_type,
            high_mem,
        )
        self.run(
            arguments,
            timeout_seconds=DEFAULT_COLAB_ALLOCATION_TIMEOUT_SECONDS,
            cancellation_check=cancellation_check,
        )

    def stop_session(self, name: str) -> bool:
        """Release one runtime; return False when Colab no longer knows it."""
        result = self.run(
            ["stop", "-s", validate_colab_session_name(name)],
            check=False,
        )
        if result.returncode == 0:
            logger.info("Stopped Colab runtime session=%s.", name)
            return True
        diagnostic = f"{result.stderr}\n{result.stdout}".casefold()
        if "not found" in diagnostic:
            logger.info("Colab runtime session=%s was already gone.", name)
            return False
        raise _command_error(["stop"], result)

    def list_sessions(self) -> tuple[ColabSessionListing, ...]:
        """Return assignments that the Colab backend currently holds."""
        return parse_session_listing(self.run(["sessions"]).stdout)

    def keep_alive(self, name: str) -> None:
        """Run a trivial kernel execution so Colab records runtime activity."""
        self.run(
            ["exec", "-s", validate_colab_session_name(name)],
            input_text="pass\n",
            timeout_seconds=60.0,
        )

    def proxy_command(self, name: str, identity_file: Path | None = None) -> list[str]:
        """Return the OpenSSH ProxyCommand argv bridging to one existing session."""
        arguments = ["ssh", "--proxy-mode", "-s", validate_colab_session_name(name)]
        if identity_file is not None:
            arguments.extend(("-i", str(identity_file)))
        return self.command(arguments)


def _run_cancellable(
    argv: list[str],
    *,
    input_text: str | None,
    timeout_seconds: float,
    cancellation_check: Callable[[], bool],
) -> subprocess.CompletedProcess[str]:
    """Run one CLI command, terminating it promptly when cancellation is requested."""
    if cancellation_check():
        raise ColabCliCancelledError("Colab CLI command was cancelled before it started.")
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + timeout_seconds
    pending_input = input_text
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate(process)
            raise subprocess.TimeoutExpired(argv, timeout_seconds)
        try:
            stdout, stderr = process.communicate(
                input=pending_input,
                timeout=min(_CANCELLATION_POLL_SECONDS, remaining),
            )
        except subprocess.TimeoutExpired:
            pending_input = None
            if cancellation_check():
                _terminate(process)
                raise ColabCliCancelledError("Colab CLI command was cancelled.") from None
            continue
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def _terminate(process: subprocess.Popen[str]) -> None:
    """Stop one CLI process group, escalating to SIGKILL when it ignores SIGTERM.

    The whole group is signalled because a child that outlives the CLI would
    keep its output pipes open and block the wait.
    """
    _signal_group(process, signal.SIGTERM)
    try:
        process.communicate(timeout=_TERMINATE_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _signal_group(process, signal.SIGKILL)
        process.communicate()


def _signal_group(process: subprocess.Popen[str], signal_number: int) -> None:
    """Signal the CLI's own process group, ignoring one that already exited."""
    try:
        os.killpg(process.pid, signal_number)
    except ProcessLookupError:
        logger.debug("Colab CLI process group %d already exited.", process.pid)


def _command_error(arguments: Sequence[str], result: ColabCliResult) -> ColabCliError:
    """Build one bounded error, classifying capacity refusals separately."""
    detail = (result.stderr.strip() or result.stdout.strip())[-2000:]
    message = (
        f"Colab CLI `{arguments[0] if arguments else ''}` failed with exit status "
        f"{result.returncode}: {detail or 'no diagnostic output'}"
    )
    if arguments and arguments[0] == "new" and any(
        marker in detail.casefold() for marker in _ALLOCATION_REFUSAL_MARKERS
    ):
        return ColabCapacityUnavailableError(message)
    return ColabCliError(message)


__all__ = [
    "COLAB_CLI_AUTH_ENV",
    "COLAB_CLI_BINARY_ENV",
    "COLAB_CLI_CONFIG_ENV",
    "ColabCapacityUnavailableError",
    "ColabCliCancelledError",
    "ColabCli",
    "ColabCliError",
    "ColabCliResult",
    "ColabSessionListing",
    "parse_session_listing",
    "resolve_colab_binary",
    "validate_colab_session_name",
]
