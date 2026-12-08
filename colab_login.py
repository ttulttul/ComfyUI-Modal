"""Drive the Colab CLI's copy-paste Google sign-in from the ComfyUI UI.

`colab` authenticates with an OAuth flow that prints a Google URL, waits for
the user to paste the authorization code shown after consent, and then stores
the token in the OS keyring itself. This module runs that flow as a child
process: the URL goes to the browser, the pasted code goes to the process's
stdin, and no credential ever passes through this extension's own storage.
"""

from __future__ import annotations

import logging
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import IO, Callable

if __package__:
    from .colab_cli import ColabCli, ColabCliError
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli, ColabCliError

logger = logging.getLogger(__name__)

_AUTHORIZATION_URL_PATTERN = re.compile(r"https://accounts\.google\.com/\S+")
_EMAIL_PATTERN = re.compile(r"^Email:\s*(?P<email>\S+@\S+)\s*$", re.MULTILINE)
_URL_TIMEOUT_SECONDS = 90.0
_COMPLETION_TIMEOUT_SECONDS = 90.0
_STATUS_TIMEOUT_SECONDS = 60.0
_SESSION_LIFETIME_SECONDS = 15 * 60.0
_AUTHORIZATION_CODE_PATTERN = re.compile(r"^[A-Za-z0-9/_.\-~]{10,512}$")
_OUTPUT_TAIL_CHARACTERS = 2000

ProcessFactory = Callable[[list[str]], subprocess.Popen[str]]


@dataclass(frozen=True)
class ColabAuthStatus:
    """Describe whether the Colab CLI holds usable Google credentials."""

    connected: bool
    email: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible, credential-free payload."""
        return {"connected": self.connected, "email": self.email, "detail": self.detail}


@dataclass(frozen=True)
class ColabLoginStart:
    """Describe the first step of a sign-in: a URL to open, or already signed in."""

    authorization_url: str | None
    status: ColabAuthStatus | None = None


def _default_process_factory(argv: list[str]) -> subprocess.Popen[str]:
    """Start the CLI with piped text streams for the interactive sign-in."""
    return subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )


class _StreamPump:
    """Drain one child stream on a thread, keeping lines for later inspection."""

    def __init__(self, stream: IO[str]) -> None:
        """Start draining immediately so the child never blocks on a full pipe."""
        self.lines: queue.Queue[str] = queue.Queue()
        self.text: list[str] = []
        self._thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
        self._thread.start()

    def _drain(self, stream: IO[str]) -> None:
        """Copy every line into the queue and the retained transcript."""
        for line in iter(stream.readline, ""):
            self.text.append(line)
            self.lines.put(line)

    def transcript(self) -> str:
        """Return the bounded tail of everything read so far."""
        self._thread.join(timeout=1.0)
        return "".join(self.text)[-_OUTPUT_TAIL_CHARACTERS:]


@dataclass
class _PendingLogin:
    """Hold one child process waiting for its authorization code."""

    process: subprocess.Popen[str]
    stdout: _StreamPump
    stderr: _StreamPump
    started_at: float


@dataclass
class ColabLoginManager:
    """Run at most one interactive Colab sign-in at a time for this process."""

    process_factory: ProcessFactory = _default_process_factory
    monotonic: Callable[[], float] = time.monotonic
    _pending: _PendingLogin | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def status(self, cli: ColabCli) -> ColabAuthStatus:
        """Check credentials without ever starting an interactive sign-in."""
        try:
            result = cli.run(
                ["whoami"],
                timeout_seconds=_STATUS_TIMEOUT_SECONDS,
                check=False,
            )
        except ColabCliError as exc:
            return ColabAuthStatus(connected=False, detail=str(exc))
        if result.returncode == 0:
            return ColabAuthStatus(connected=True, email=_email(result.stdout))
        return ColabAuthStatus(connected=False, detail="Not signed in to Google Colab.")

    def start(self, cli: ColabCli) -> ColabLoginStart:
        """Start the CLI sign-in and return Google's authorization URL."""
        with self._lock:
            self._cancel_locked()
            process = self.process_factory(cli.command(["whoami"]))
            if process.stdout is None or process.stderr is None:
                process.kill()
                raise ColabCliError("The Colab CLI did not expose its output streams.")
            pending = _PendingLogin(
                process=process,
                stdout=_StreamPump(process.stdout),
                stderr=_StreamPump(process.stderr),
                started_at=self.monotonic(),
            )
            url = self._await_authorization_url(pending)
            if url is None:
                return ColabLoginStart(
                    authorization_url=None,
                    status=_finished_status(pending),
                )
            self._pending = pending
            logger.info("Started Colab CLI Google sign-in.")
            return ColabLoginStart(authorization_url=url)

    def complete(self, authorization_code: str) -> ColabAuthStatus:
        """Send the pasted authorization code and wait for the CLI to finish."""
        code = authorization_code.strip()
        if not _AUTHORIZATION_CODE_PATTERN.fullmatch(code):
            raise ValueError("Paste the authorization code exactly as Google shows it.")
        with self._lock:
            pending = self._pending
            if pending is None or self._expired(pending):
                self._cancel_locked()
                raise ColabCliError("No Colab sign-in is waiting. Click Login again.")
            self._pending = None
        assert pending.process.stdin is not None
        try:
            pending.process.stdin.write(code + "\n")
            pending.process.stdin.close()
            pending.process.wait(timeout=_COMPLETION_TIMEOUT_SECONDS)
        except (BrokenPipeError, subprocess.TimeoutExpired) as exc:
            pending.process.kill()
            raise ColabCliError(f"The Colab CLI did not finish signing in: {exc}") from exc
        status = _finished_status(pending)
        logger.info("Colab CLI sign-in finished connected=%s.", status.connected)
        return status

    def logout(self, cli: ColabCli) -> ColabAuthStatus:
        """Abandon any waiting sign-in and clear the CLI's stored Google token."""
        self.cancel()
        result = cli.run(["logout"], timeout_seconds=_STATUS_TIMEOUT_SECONDS, check=False)
        if result.returncode != 0:
            detail = _last_meaningful_line(f"{result.stdout}\n{result.stderr}")
            raise ColabCliError(f"The Colab CLI could not sign out: {detail or 'no output'}")
        logger.info("Signed out of the Colab CLI.")
        return ColabAuthStatus(connected=False, detail="Signed out of Google Colab.")

    def cancel(self) -> bool:
        """Abandon a waiting sign-in; return whether one was running."""
        with self._lock:
            return self._cancel_locked()

    def _cancel_locked(self) -> bool:
        """Kill the waiting child process, if any, while holding the lock."""
        pending, self._pending = self._pending, None
        if pending is None:
            return False
        if pending.process.poll() is None:
            pending.process.kill()
            pending.process.wait(timeout=5.0)
        return True

    def _expired(self, pending: _PendingLogin) -> bool:
        """Return whether a waiting sign-in is too old or its process exited."""
        return (
            pending.process.poll() is not None
            or self.monotonic() - pending.started_at > _SESSION_LIFETIME_SECONDS
        )

    def _await_authorization_url(self, pending: _PendingLogin) -> str | None:
        """Return the URL the CLI prints, or None when it finished without one."""
        deadline = self.monotonic() + _URL_TIMEOUT_SECONDS
        while self.monotonic() < deadline:
            try:
                line = pending.stderr.lines.get(timeout=0.25)
            except queue.Empty:
                if pending.process.poll() is not None and pending.stderr.lines.empty():
                    return None
                continue
            match = _AUTHORIZATION_URL_PATTERN.search(line)
            if match is not None:
                return match.group(0)
        pending.process.kill()
        raise ColabCliError(
            "The Colab CLI did not print a sign-in URL within "
            f"{_URL_TIMEOUT_SECONDS:.0f}s: {pending.stderr.transcript().strip()}"
        )


def _finished_status(pending: _PendingLogin) -> ColabAuthStatus:
    """Translate a finished `colab whoami` process into an auth status."""
    returncode = pending.process.wait(timeout=10.0)
    if returncode == 0:
        return ColabAuthStatus(connected=True, email=_email(pending.stdout.transcript()))
    detail = pending.stderr.transcript().strip() or pending.stdout.transcript().strip()
    if "invalid_grant" in detail:
        return ColabAuthStatus(
            connected=False,
            detail=(
                "Google rejected that authorization code. Codes are single-use and "
                "expire after a few minutes; click Login to start again."
            ),
        )
    return ColabAuthStatus(
        connected=False,
        detail=_last_meaningful_line(detail) or f"Sign-in failed (exit {returncode}).",
    )


def _email(output: str) -> str | None:
    """Return the signed-in account printed by `colab whoami`."""
    match = _EMAIL_PATTERN.search(output)
    return match.group("email") if match else None


def _last_meaningful_line(text: str) -> str:
    """Return the last non-empty diagnostic line of CLI output."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


__all__ = [
    "ColabAuthStatus",
    "ColabLoginManager",
    "ColabLoginStart",
]
