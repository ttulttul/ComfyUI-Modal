"""Bootstrap and supervise the direct ComfyUI worker inside a Colab runtime.

Colab runtimes cannot run Docker, so instead of pulling a worker image the
controller installs dependencies into the VM, uploads the same source tree the
SSH/Vast images contain, and starts `remote.ssh_worker` under a supervisor.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import shlex
import subprocess
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Callable

if __package__:
    from .colab_models import ColabTorchSource
    from .colab_ssh import COLAB_REMOTE_ENVIRONMENT_FILE
    from .runtime_environment import (
        REMOTE_PYTHON_VERSION,
        remote_apt_packages,
        remote_runtime_packages,
        remote_runtime_validation_command,
        select_remote_torch_build,
    )
    from .ssh_runtime import worker_runtime_source_files
    from .vast_ssh import VastSshCancelledError, VastSshError, VastSshRunner
else:  # pragma: no cover - direct debugging imports.
    from colab_models import ColabTorchSource
    from colab_ssh import COLAB_REMOTE_ENVIRONMENT_FILE
    from runtime_environment import (
        REMOTE_PYTHON_VERSION,
        remote_apt_packages,
        remote_runtime_packages,
        remote_runtime_validation_command,
        select_remote_torch_build,
    )
    from ssh_runtime import worker_runtime_source_files
    from vast_ssh import VastSshCancelledError, VastSshError, VastSshRunner

logger = logging.getLogger(__name__)

COLAB_DEPENDENCY_LAYER_VERSION = 1
COLAB_RUNTIME_ROOT = PurePosixPath("/opt/comfy-remote")
COLAB_STORAGE_ROOT = PurePosixPath("/storage")
_STATUS_PREFIX = "[comfy-colab] "
_DEPENDENCY_MARKER = ".dependency-fingerprint"
_SOURCE_MARKER = ".source-fingerprint"
_BOOTSTRAP_TAIL_LINES = 40
_CANCELLATION_POLL_SECONDS = 0.25
_SOURCE_INSTALLER = """\
import io
import os
import pathlib
import shutil
import sys
import tarfile

fingerprint = sys.argv[1]
root = pathlib.Path(sys.argv[2])
environment_file = pathlib.Path(sys.argv[3])
environment_text = sys.argv[4]
payload = sys.stdin.buffer.read()
staging = root / f".staging-{fingerprint[:16]}"
shutil.rmtree(staging, ignore_errors=True)
staging.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
    if hasattr(tarfile, "data_filter"):
        archive.extractall(staging, filter="data")
    else:
        archive.extractall(staging)
for archive_name, target_name in (("repo", "repo"), ("comfyui", "ComfyUI")):
    destination = root / target_name
    previous = root / f".previous-{target_name}"
    shutil.rmtree(previous, ignore_errors=True)
    if destination.exists():
        destination.rename(previous)
    (staging / archive_name).rename(destination)
    shutil.rmtree(previous, ignore_errors=True)
shutil.rmtree(staging, ignore_errors=True)
temporary = environment_file.with_suffix(".tmp")
temporary.write_text(environment_text, encoding="utf-8")
os.replace(temporary, environment_file)
marker = root / ".source-fingerprint"
marker.write_text(fingerprint + "\\n", encoding="ascii")
"""


# Pin Colab's driver-matched PyTorch packages by public version (PEP 440 lets
# `torch==2.9.0` match an installed `2.9.0+cu126`), so a support package that
# demands a newer torch fails resolution instead of replacing the CUDA build.
_TORCH_CONSTRAINT_SCRIPT = """\
from importlib import metadata
for name in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={metadata.version(name).split('+', 1)[0]}")
    except metadata.PackageNotFoundError:
        pass
"""


class ColabRuntimeError(RuntimeError):
    """Raised when a Colab runtime cannot be prepared for the worker."""


class ColabRuntimeFingerprintError(ColabRuntimeError):
    """Raised when a started worker reports an unexpected source identity."""


@dataclass(frozen=True)
class ColabRuntimeConfiguration:
    """Describe the worker source identity and dependency stack for Colab VMs."""

    runtime_fingerprint: str
    torch_source: ColabTorchSource = ColabTorchSource.COLAB
    custom_node_packages: tuple[str, ...] = ()
    modal_gpu: str = "L4"
    runtime_root: PurePosixPath = COLAB_RUNTIME_ROOT
    storage_root: PurePosixPath = COLAB_STORAGE_ROOT
    bootstrap_timeout_seconds: float = 2400.0
    startup_timeout_seconds: float = 300.0
    readiness_poll_seconds: float = 1.0
    readiness_backoff_multiplier: float = 1.5

    def __post_init__(self) -> None:
        """Validate identity, layout, and timing values."""
        if len(self.runtime_fingerprint) != 64:
            raise ValueError("Colab runtime fingerprint must be a SHA-256 hex digest.")
        for field_name, path in (
            ("runtime_root", self.runtime_root),
            ("storage_root", self.storage_root),
        ):
            if not path.is_absolute() or path == PurePosixPath("/"):
                raise ValueError(f"Colab {field_name} must be an absolute non-root path.")
        for value in (
            self.bootstrap_timeout_seconds,
            self.startup_timeout_seconds,
            self.readiness_poll_seconds,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Colab runtime timing values must be positive.")
        if self.readiness_backoff_multiplier < 1.0:
            raise ValueError("Colab readiness backoff multiplier must be at least 1.")

    @property
    def repo_root(self) -> PurePosixPath:
        """Return the remote node-pack source directory."""
        return self.runtime_root / "repo"

    @property
    def comfyui_root(self) -> PurePosixPath:
        """Return the remote ComfyUI source directory."""
        return self.runtime_root / "ComfyUI"

    @property
    def python_path(self) -> PurePosixPath:
        """Return the stable interpreter link every worker command uses."""
        return self.runtime_root / "bin" / "python"

    def dependency_fingerprint(self) -> str:
        """Hash every input of the dependency installation script."""
        manifest = {
            "apt_packages": list(remote_apt_packages()),
            "custom_node_packages": list(self.custom_node_packages),
            "layer_version": COLAB_DEPENDENCY_LAYER_VERSION,
            "python_version": REMOTE_PYTHON_VERSION,
            "runtime_packages": list(remote_runtime_packages()),
            "torch_packages": (
                list(select_remote_torch_build(self.modal_gpu).packages)
                if self.torch_source is ColabTorchSource.PINNED
                else []
            ),
            "torch_source": self.torch_source.value,
        }
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def environment_variables(self) -> dict[str, str]:
        """Return the worker environment exported to every SSH command."""
        return {
            "COMFYUI_ROOT": str(self.comfyui_root),
            "COMFY_MODAL_COMFYUI_ROOT": str(self.comfyui_root),
            "COMFY_MODAL_EXECUTION_MODE": "local",
            "COMFY_MODAL_LLM_EXECUTION_TARGET": "colab",
            "COMFY_MODAL_LOCAL_STORAGE_ROOT": str(self.storage_root),
            "COMFY_MODAL_REMOTE_STORAGE_ROOT": str(self.storage_root),
            "COMFY_MODAL_REMOTE_WORKER": "1",
            "COMFY_MODAL_RUNTIME_FINGERPRINT": self.runtime_fingerprint,
            "PYTHONPATH": f"{self.repo_root}:{self.comfyui_root}",
        }

    def environment_file_text(self) -> str:
        """Return the POSIX shell file that loads the worker environment."""
        lines = [
            f"export PATH={shlex.quote(str(self.runtime_root / 'bin'))}:\"$PATH\"",
            *(
                f"export {name}={shlex.quote(value)}"
                for name, value in sorted(self.environment_variables().items())
            ),
        ]
        return "\n".join(lines) + "\n"

    def bootstrap_script(self) -> str:
        """Return the idempotent bash script that installs worker dependencies."""
        return "\n".join(
            (
                *_script_preamble(self),
                *_apt_lines(),
                *_uv_lines(),
                *_interpreter_lines(self),
                *_package_lines(self),
                *_validation_lines(self),
                f"echo {shlex.quote(self.dependency_fingerprint())} > "
                f"{shlex.quote(str(self.runtime_root / _DEPENDENCY_MARKER))}",
                f"echo {shlex.quote(_STATUS_PREFIX + 'Dependencies installed')}",
                "",
            )
        )


def _status_echo(message: str) -> str:
    """Return one shell line that reports bootstrap progress to the controller."""
    return f"echo {shlex.quote(_STATUS_PREFIX + message)}"


def _script_preamble(configuration: ColabRuntimeConfiguration) -> tuple[str, ...]:
    """Return strict-mode setup and directory creation."""
    root = shlex.quote(str(configuration.runtime_root))
    return (
        "set -euo pipefail",
        "export DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1",
        f"mkdir -p {root}/bin {shlex.quote(str(configuration.storage_root))}/logs "
        "/run/comfy-remote",
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader "
        f"| sed 's/^/{_STATUS_PREFIX}GPU: /' || true",
        "BASE_PYTHON=\"$(command -v python3)\"",
    )


def _apt_lines() -> tuple[str, ...]:
    """Return system package installation, skipped when already present."""
    packages = shlex.join(remote_apt_packages())
    return (
        _status_echo("Installing system packages"),
        f"if ! dpkg -s {packages} >/dev/null 2>&1; then",
        "  apt-get update -qq",
        f"  apt-get install -y -qq --no-install-recommends {packages} >/dev/null",
        "fi",
    )


def _uv_lines() -> tuple[str, ...]:
    """Return a guaranteed `uv` installation for fast package resolution."""
    return (
        _status_echo("Preparing the uv package installer"),
        "if ! \"$BASE_PYTHON\" -m uv --version >/dev/null 2>&1; then",
        "  \"$BASE_PYTHON\" -m pip install -q uv",
        "fi",
        "UV=(\"$BASE_PYTHON\" -m uv)",
    )


def _interpreter_lines(configuration: ColabRuntimeConfiguration) -> tuple[str, ...]:
    """Select Colab's interpreter or create a pinned virtual environment."""
    link = shlex.quote(str(configuration.python_path))
    if configuration.torch_source is ColabTorchSource.COLAB:
        constraints = shlex.quote(str(configuration.runtime_root / "torch-constraints.txt"))
        return (
            _status_echo("Using Colab's preinstalled Python and PyTorch"),
            "TARGET_PYTHON=\"$BASE_PYTHON\"",
            f"\"$BASE_PYTHON\" -c {shlex.quote(_TORCH_CONSTRAINT_SCRIPT)} > {constraints}",
            f"INSTALL_FLAGS=(--break-system-packages --constraint {constraints})",
            f"ln -sfn \"$TARGET_PYTHON\" {link}",
        )
    venv = shlex.quote(str(configuration.runtime_root / "venv"))
    lines = [
        _status_echo(f"Creating a Python {REMOTE_PYTHON_VERSION} environment"),
        f"\"${{UV[@]}}\" venv --allow-existing --python {REMOTE_PYTHON_VERSION} {venv}",
        f"TARGET_PYTHON={venv}/bin/python",
        "INSTALL_FLAGS=()",
        f"ln -sfn \"$TARGET_PYTHON\" {link}",
        _status_echo("Installing the pinned PyTorch build"),
    ]
    for layer in select_remote_torch_build(configuration.modal_gpu).install_layers:
        extra = f" {layer.extra_options}" if layer.extra_options else ""
        lines.append(
            "\"${UV[@]}\" pip install --python \"$TARGET_PYTHON\" "
            f"--index-url {shlex.quote(layer.index_url)}{extra} "
            f"{shlex.join(layer.packages)}"
        )
    return tuple(lines)


def _package_lines(configuration: ColabRuntimeConfiguration) -> tuple[str, ...]:
    """Return ComfyUI support and custom-node package installation."""
    install = "\"${UV[@]}\" pip install --python \"$TARGET_PYTHON\" \"${INSTALL_FLAGS[@]}\""
    lines = [
        _status_echo("Installing ComfyUI support packages"),
        f"{install} {shlex.join(remote_runtime_packages())}",
    ]
    if configuration.custom_node_packages:
        lines.extend(
            (
                _status_echo("Installing custom node requirements"),
                f"{install} {shlex.join(configuration.custom_node_packages)}",
                f"{install} {shlex.join(remote_runtime_packages())}",
            )
        )
    return tuple(lines)


def _validation_lines(configuration: ColabRuntimeConfiguration) -> tuple[str, ...]:
    """Require CUDA-capable PyTorch and ComfyUI's native support packages."""
    torch_check = (
        "import torch; "
        "assert torch.cuda.is_available(), 'PyTorch cannot reach the Colab GPU'; "
        f"print({_STATUS_PREFIX!r} + 'PyTorch', torch.__version__, "
        "'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"
    )
    return (
        _status_echo("Validating the GPU software stack"),
        f"export PATH={shlex.quote(str(configuration.runtime_root / 'bin'))}:\"$PATH\"",
        f"python -c {shlex.quote(torch_check)}",
        f"{remote_runtime_validation_command()} >/dev/null",
    )


def build_source_bundle(*, repo_root: Path, comfyui_root: Path | None) -> bytes:
    """Return a deterministic gzip tarball of the worker's repository and ComfyUI."""
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz", compresslevel=6) as archive:
        for source_path, archive_path in worker_runtime_source_files(
            repo_root=repo_root,
            comfyui_root=comfyui_root,
        ):
            info = archive.gettarinfo(str(source_path), arcname=archive_path)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with source_path.open("rb") as source_file:
                archive.addfile(info, source_file)
    return output.getvalue()


@dataclass(frozen=True)
class ColabRuntimeState:
    """Describe the installed dependency and source markers on one runtime."""

    dependency_fingerprint: str
    source_fingerprint: str


@dataclass
class ColabRuntimeManager:
    """Prepare one Colab runtime and keep its worker process ready."""

    runner: VastSshRunner
    configuration: ColabRuntimeConfiguration
    source_bundle: Callable[[], bytes]
    status_callback: Callable[[str], None] | None = None
    cancellation_check: Callable[[], bool] | None = None
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _bundle_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def ensure_worker(self) -> dict[str, Any]:
        """Return worker metadata, bootstrapping and starting it when needed."""
        info = self._probe_runtime_info()
        if info is not None and self._worker_is_current(info):
            return info
        self.prepare_runtime()
        stale_worker = info is not None and (
            str(info.get("runtime_fingerprint") or "")
            != self.configuration.runtime_fingerprint
        )
        self._supervisor("restart-worker" if stale_worker else "start")
        return self._wait_until_ready()

    def prepare_runtime(self) -> None:
        """Install dependencies and sources whose markers do not match."""
        state = self.runtime_state()
        if state.dependency_fingerprint != self.configuration.dependency_fingerprint():
            self._install_dependencies()
        if state.source_fingerprint != self.configuration.runtime_fingerprint:
            self._install_sources()

    def runtime_state(self) -> ColabRuntimeState:
        """Read both installation markers in one SSH round trip."""
        root = self.configuration.runtime_root
        script = (
            f"cat {shlex.quote(str(root / _DEPENDENCY_MARKER))} 2>/dev/null || true; "
            "echo '|'; "
            f"cat {shlex.quote(str(root / _SOURCE_MARKER))} 2>/dev/null || true"
        )
        result = self.runner.run(
            ("sh", "-c", script),
            timeout_seconds=120.0,
            cancellation_check=self.cancellation_check,
        )
        dependency, _, source = result.stdout_text.partition("|")
        return ColabRuntimeState(
            dependency_fingerprint=dependency.strip(),
            source_fingerprint=source.strip(),
        )

    def restart_worker(self) -> None:
        """Restart only the worker process and wait for its socket."""
        self._supervisor("restart-worker")
        self._wait_until_ready()

    def _worker_is_current(self, info: dict[str, Any]) -> bool:
        """Return whether a running worker already serves the expected source."""
        return (
            str(info.get("runtime_fingerprint") or "")
            == self.configuration.runtime_fingerprint
            and bool(info.get("worker_socket_ready"))
        )

    def _probe_runtime_info(self) -> dict[str, Any] | None:
        """Return worker metadata, or None when the worker cannot answer yet."""
        try:
            result = self.runner.run(
                (str(self.configuration.python_path), "-m", "remote.ssh_worker", "runtime-info"),
                check=False,
                timeout_seconds=120.0,
                cancellation_check=self.cancellation_check,
            )
        except VastSshCancelledError:
            raise
        except VastSshError as exc:
            logger.info("Colab worker probe failed: %s", exc)
            return None
        if result.returncode != 0:
            return None
        try:
            payload = json.loads(result.stdout_text)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def _install_dependencies(self) -> None:
        """Run the bootstrap script while streaming its progress lines."""
        self._emit_status("Installing worker dependencies on the Colab runtime")
        started_at = self.monotonic()
        _run_streamed_script(
            self.runner,
            self.configuration.bootstrap_script(),
            timeout_seconds=self.configuration.bootstrap_timeout_seconds,
            status_callback=self._emit_status,
            cancellation_check=self.cancellation_check,
        )
        logger.info(
            "Installed Colab worker dependencies in %.1fs.",
            self.monotonic() - started_at,
        )

    def _install_sources(self) -> None:
        """Upload the current worker sources and the environment file."""
        with self._bundle_lock:
            payload = self.source_bundle()
        self._emit_status(
            f"Uploading worker sources ({len(payload) / 1024**2:.1f} MiB)"
        )
        self.runner.run(
            (
                "python3",
                "-c",
                _SOURCE_INSTALLER,
                self.configuration.runtime_fingerprint,
                str(self.configuration.runtime_root),
                str(COLAB_REMOTE_ENVIRONMENT_FILE),
                self.configuration.environment_file_text(),
            ),
            input_payload=payload,
            timeout_seconds=max(300.0, len(payload) / (512 * 1024)),
            cancellation_check=self.cancellation_check,
        )
        logger.info(
            "Installed Colab worker sources fingerprint=%s bytes=%d.",
            self.configuration.runtime_fingerprint[:12],
            len(payload),
        )

    def _supervisor(self, command: str) -> None:
        """Run one supervisor command with the worker interpreter."""
        self.runner.run(
            (
                str(self.configuration.python_path),
                "-m",
                "remote.colab_supervisor",
                command,
            ),
            timeout_seconds=60.0,
            cancellation_check=self.cancellation_check,
        )

    def _wait_until_ready(self) -> dict[str, Any]:
        """Poll the worker socket with backoff until it serves the fingerprint."""
        deadline = self.monotonic() + self.configuration.startup_timeout_seconds
        delay = self.configuration.readiness_poll_seconds
        while True:
            info = self._probe_runtime_info()
            if info is not None:
                actual = str(info.get("runtime_fingerprint") or "")
                if actual != self.configuration.runtime_fingerprint:
                    raise ColabRuntimeFingerprintError(
                        "Colab worker reported source fingerprint "
                        f"{actual[:12] or 'empty'}, expected "
                        f"{self.configuration.runtime_fingerprint[:12]}."
                    )
                if info.get("worker_socket_ready"):
                    self._emit_status("Colab worker is ready")
                    return info
            remaining = deadline - self.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    "Colab worker did not become ready within "
                    f"{self.configuration.startup_timeout_seconds:.0f}s. Check "
                    f"{self.configuration.storage_root}/logs/colab-worker.log on "
                    "the runtime."
                )
            self._raise_if_cancelled()
            self.sleep(min(delay, remaining))
            delay *= self.configuration.readiness_backoff_multiplier

    def _raise_if_cancelled(self) -> None:
        """Stop setup between steps once the prompt has been cancelled."""
        if self.cancellation_check is not None and self.cancellation_check():
            raise VastSshCancelledError("Colab runtime setup was cancelled.")

    def _emit_status(self, message: str) -> None:
        """Forward one setup update to the workflow UI when available."""
        logger.info("Colab runtime setup: %s", message)
        if self.status_callback is not None:
            self.status_callback(message)


def _run_streamed_script(
    runner: VastSshRunner,
    script: str,
    *,
    timeout_seconds: float,
    status_callback: Callable[[str], None],
    cancellation_check: Callable[[], bool] | None = None,
) -> None:
    """Pipe one bash script to the runtime and forward its status lines."""
    process = runner.popen(("bash", "-s"))
    if process.stdin is None or process.stdout is None or process.stderr is None:
        process.kill()
        raise ColabRuntimeError("Colab bootstrap shell did not expose its streams.")
    stderr_chunks: list[bytes] = []
    stderr_thread = threading.Thread(
        target=_drain_bounded,
        args=(process.stderr, stderr_chunks),
        daemon=True,
    )
    stderr_thread.start()
    timer = threading.Timer(timeout_seconds, process.kill)
    timer.daemon = True
    timer.start()
    cancelled = threading.Event()
    finished = threading.Event()
    if cancellation_check is not None:
        threading.Thread(
            target=_kill_on_cancellation,
            args=(process, cancellation_check, cancelled, finished),
            daemon=True,
        ).start()
    tail: list[str] = []
    try:
        process.stdin.write(script.encode("utf-8"))
        process.stdin.close()
        for raw_line in process.stdout:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            tail = (tail + [line])[-_BOOTSTRAP_TAIL_LINES:]
            if line.startswith(_STATUS_PREFIX):
                status_callback(line.removeprefix(_STATUS_PREFIX))
        returncode = process.wait()
    finally:
        timer.cancel()
        finished.set()
    if cancelled.is_set():
        raise VastSshCancelledError("Colab dependency bootstrap was cancelled.")
    stderr_thread.join(timeout=5.0)
    stderr_text = b"".join(stderr_chunks)[-16384:].decode("utf-8", errors="replace")
    if returncode != 0:
        detail = "\n".join((tail + stderr_text.splitlines())[-_BOOTSTRAP_TAIL_LINES:])
        raise ColabRuntimeError(
            f"Colab dependency bootstrap failed with exit status {returncode}:\n"
            f"{detail.strip() or 'no diagnostic output'}"
        )


def _kill_on_cancellation(
    process: subprocess.Popen[bytes],
    cancellation_check: Callable[[], bool],
    cancelled: threading.Event,
    finished: threading.Event,
) -> None:
    """Kill the bootstrap shell as soon as the prompt is cancelled."""
    while not finished.wait(_CANCELLATION_POLL_SECONDS):
        if cancellation_check():
            cancelled.set()
            process.kill()
            return


def _drain_bounded(stream: BinaryIO, chunks: list[bytes]) -> None:
    """Drain one pipe so the remote shell never blocks, keeping recent output."""
    while chunk := stream.read(65536):
        chunks.append(chunk)
        if len(chunks) > 8:
            del chunks[:-8]


__all__ = [
    "COLAB_DEPENDENCY_LAYER_VERSION",
    "COLAB_RUNTIME_ROOT",
    "COLAB_STORAGE_ROOT",
    "ColabRuntimeConfiguration",
    "ColabRuntimeError",
    "ColabRuntimeFingerprintError",
    "ColabRuntimeManager",
    "ColabRuntimeState",
    "build_source_bundle",
]
