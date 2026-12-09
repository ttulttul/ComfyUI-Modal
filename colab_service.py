"""Application service joining Colab runtimes, SSH, sync, and execution."""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, Mapping

if __package__:
    from .colab_cli import ColabCli, ColabCliCancelledError, ColabCliError
    from .colab_cli_install import (
        ensure_colab_cli,
        ensure_colab_ssh_identity,
        find_colab_binary,
    )
    from .colab_executor import ColabExecutorClient
    from .colab_leases import (
        ColabLeaseCancelledError,
        ColabLeaseManager,
        ColabLeaseRecord,
        ColabLeaseRegistry,
    )
    from .colab_models import ColabResourceProfile, ColabTorchSource
    from .colab_runtime import (
        ColabRuntimeConfiguration,
        ColabRuntimeManager,
        build_source_bundle,
    )
    from .colab_ssh import COLAB_SSH_IDENTITY_FILE_ENV, colab_ssh_runner
    from .execution_environments import (
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionProvider,
        GpuCapability,
    )
    from .huggingface_assets import HuggingFaceAssetRegistry
    from .huggingface_discovery import HuggingFaceAssetDiscovery
    from .r2_cache import BackingCacheClient, R2CacheClient
    from .runtime_environment import (
        build_vast_runtime_identity,
        custom_node_runtime_packages,
    )
    from .settings import ModalSyncSettings, discover_comfyui_user_directory
    from .sync_engine import ModalAssetSyncEngine, SyncCancelledError
    from .vast_ssh import (
        VastSshCancelledError,
        VastSshError,
        VastSshRunner,
        VastSshVolumeBackend,
    )
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli, ColabCliCancelledError, ColabCliError
    from colab_cli_install import (
        ensure_colab_cli,
        ensure_colab_ssh_identity,
        find_colab_binary,
    )
    from colab_executor import ColabExecutorClient
    from colab_leases import (
        ColabLeaseCancelledError,
        ColabLeaseManager,
        ColabLeaseRecord,
        ColabLeaseRegistry,
    )
    from colab_models import ColabResourceProfile, ColabTorchSource
    from colab_runtime import (
        ColabRuntimeConfiguration,
        ColabRuntimeManager,
        build_source_bundle,
    )
    from colab_ssh import COLAB_SSH_IDENTITY_FILE_ENV, colab_ssh_runner
    from execution_environments import (
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionProvider,
        GpuCapability,
    )
    from huggingface_assets import HuggingFaceAssetRegistry
    from huggingface_discovery import HuggingFaceAssetDiscovery
    from r2_cache import BackingCacheClient, R2CacheClient
    from runtime_environment import (
        build_vast_runtime_identity,
        custom_node_runtime_packages,
    )
    from settings import ModalSyncSettings, discover_comfyui_user_directory
    from sync_engine import ModalAssetSyncEngine, SyncCancelledError
    from vast_ssh import (
        VastSshCancelledError,
        VastSshError,
        VastSshRunner,
        VastSshVolumeBackend,
    )

logger = logging.getLogger(__name__)

COLAB_REAPER_INTERVAL_SECONDS = 60.0
COLAB_KEEPALIVE_INTERVAL_SECONDS = 15 * 60.0
_COLAB_COLD_START_SECONDS = 240.0
_REAPER_LOCK = threading.Lock()
_REAPER_THREADS: dict[Path, threading.Thread] = {}
_LAST_KEEPALIVE_EPOCH: dict[str, float] = {}


@dataclass
class ColabService:
    """Provide one credential-free controller for workflow Colab runtimes."""

    settings: ModalSyncSettings
    repo_root: Path
    user_directory: Path
    cli: ColabCli
    registry: ColabLeaseRegistry
    runtime_fingerprint: str
    identity_file: Path | None = None
    r2_cache: BackingCacheClient | None = None
    lease_manager: ColabLeaseManager = field(init=False)
    huggingface_asset_registry: HuggingFaceAssetRegistry = field(init=False)
    huggingface_asset_discovery: HuggingFaceAssetDiscovery = field(init=False)

    def __post_init__(self) -> None:
        """Bind lease management and Hugging Face discovery to this controller."""
        self.repo_root = self.repo_root.resolve()
        self.user_directory = self.user_directory.resolve()
        self.lease_manager = ColabLeaseManager(
            cli=self.cli,
            registry=self.registry,
            owner_id=self.settings.app_name,
        )
        self.huggingface_asset_registry = HuggingFaceAssetRegistry.for_user_directory(
            self.user_directory
        )
        self.huggingface_asset_discovery = HuggingFaceAssetDiscovery(
            registry=self.huggingface_asset_registry,
            user_directory=self.user_directory,
            comfyui_root=getattr(self.settings, "comfyui_root", None),
        )

    @classmethod
    def from_environment(
        cls,
        settings: ModalSyncSettings,
        *,
        repo_root: Path,
        environment: Mapping[str, str] | None = None,
        runtime_fingerprint: str | None = None,
    ) -> "ColabService":
        """Resolve the CLI, runtime identity, and local state from the environment."""
        source = os.environ if environment is None else environment
        user_directory = discover_comfyui_user_directory(settings)
        if user_directory is None:
            raise RuntimeError(
                "Google Colab execution requires a persistent ComfyUI user directory."
            )
        fingerprint = runtime_fingerprint or build_vast_runtime_identity(
            repo_root=repo_root,
            comfyui_root=settings.comfyui_root,
            custom_nodes_dir=settings.custom_nodes_dir,
            settings=settings,
        ).fingerprint
        service = cls(
            settings=settings,
            repo_root=repo_root,
            user_directory=user_directory,
            cli=ensure_colab_cli(user_directory, environment=source),
            registry=ColabLeaseRegistry.for_user_directory(user_directory),
            runtime_fingerprint=fingerprint,
            identity_file=resolve_colab_identity_file(user_directory, source),
            r2_cache=R2CacheClient.from_environment(source),
        )
        start_colab_lease_reaper(service.lease_manager)
        return service

    def runtime_configuration(
        self,
        torch_source: ColabTorchSource,
    ) -> ColabRuntimeConfiguration:
        """Return the worker layout and dependency stack for one torch source."""
        return ColabRuntimeConfiguration(
            runtime_fingerprint=self.runtime_fingerprint,
            torch_source=torch_source,
            custom_node_packages=custom_node_runtime_packages(
                self.settings.custom_nodes_dir
            ),
            modal_gpu=self.settings.modal_gpu,
        )

    def source_bundle(self) -> bytes:
        """Return the cached gzip bundle of the worker's current sources."""
        return _cached_source_bundle(
            self.repo_root,
            self.settings.comfyui_root,
            self.runtime_fingerprint,
        )

    def scheduling_state(
        self,
        profile: ColabResourceProfile,
    ) -> EnvironmentSchedulingState:
        """Expose one Colab GPU profile to the provider-neutral cost scheduler."""
        spec = profile.spec
        has_warm_runtime = any(
            lease.profile_id == profile.profile_id and lease.ready_for_work
            for lease in self.registry.load()
        )
        return EnvironmentSchedulingState(
            environment_id=profile.environment_id,
            provider=ExecutionProvider.COLAB,
            enabled=True,
            health=EnvironmentHealth.READY,
            cost_usd_per_second=profile.hourly_cost_usd / 3600.0,
            capabilities=EnvironmentCapabilities(
                architecture="x86_64",
                operating_system="linux",
                cpu_count=1,
                total_ram_bytes=profile.ram_bytes,
                available_ram_bytes=None,
                available_disk_bytes=None,
                docker_version="colab-runtime",
                docker_rootless=False,
                nvidia_container_runtime=True,
                gpus=(
                    GpuCapability(
                        uuid=f"colab-{profile.profile_id}-{spec.accelerator.lower()}",
                        name=spec.display_name,
                        total_vram_bytes=profile.vram_bytes,
                    ),
                ),
            ),
            maximum_workers=profile.maximum_instances,
            cold_start_seconds=0.0 if has_warm_runtime else _COLAB_COLD_START_SECONDS,
        )

    def acquire_sync(
        self,
        profile: ColabResourceProfile,
        *,
        slot: int = 0,
        status_callback: Callable[[str], None] | None = None,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> ColabLeaseRecord:
        """Return a ready runtime for one profile slot, allocating it when needed.

        Every wait in here (the slot lock, `colab new`, bootstrap over SSH and
        worker startup) stops promptly once the cancellation check fires.
        """
        try:
            return self._acquire(profile, slot, status_callback, cancellation_check)
        except (
            ColabCliCancelledError,
            ColabLeaseCancelledError,
            VastSshCancelledError,
        ) as exc:
            logger.info("Cancelled Colab capacity preparation for slot %d: %s", slot, exc)
            raise SyncCancelledError("Remote workflow preparation was cancelled.") from exc

    def _acquire(
        self,
        profile: ColabResourceProfile,
        slot: int,
        status_callback: Callable[[str], None] | None,
        cancellation_check: Callable[[], bool] | None,
    ) -> ColabLeaseRecord:
        """Reuse or allocate one slot's runtime while holding the slot's lock."""
        manager = self.lease_manager
        lock = manager.acquire_slot_lock(profile.profile_id, slot, cancellation_check)
        try:
            lease = manager.reusable_lease(profile, slot, self.runtime_fingerprint)
            if lease is not None:
                with manager.preparing(lease.session_name):
                    if self._try_prepare(lease, profile, status_callback, cancellation_check):
                        return self.registry.get(lease.session_name) or lease
            _emit(
                status_callback,
                f"Allocating a Colab {profile.gpu_type} runtime (slot {slot})",
            )
            lease = manager.allocate(
                profile,
                slot,
                self.runtime_fingerprint,
                cancellation_check=cancellation_check,
            )
            with manager.preparing(lease.session_name):
                self._prepare_or_release(lease, profile, status_callback, cancellation_check)
            return self.registry.get(lease.session_name) or lease
        finally:
            lock.release()

    def _try_prepare(
        self,
        lease: ColabLeaseRecord,
        profile: ColabResourceProfile,
        status_callback: Callable[[str], None] | None,
        cancellation_check: Callable[[], bool] | None,
    ) -> bool:
        """Reuse one existing runtime, releasing it when it no longer answers.

        A cancellation propagates without releasing it, since the runtime is
        still healthy for the next prompt.
        """
        _emit(status_callback, f"Reusing Colab runtime {lease.session_name}")
        try:
            self._prepare(lease, profile, status_callback, cancellation_check)
        except (ColabCliCancelledError, VastSshCancelledError):
            raise
        except (ColabCliError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
            logger.warning(
                "Discarding unusable Colab runtime session=%s: %s",
                lease.session_name,
                exc,
            )
            self._release_quietly(lease.session_name)
            return False
        return True

    def _prepare_or_release(
        self,
        lease: ColabLeaseRecord,
        profile: ColabResourceProfile,
        status_callback: Callable[[str], None] | None,
        cancellation_check: Callable[[], bool] | None,
    ) -> None:
        """Bootstrap a new runtime, stopping it so a failure never bills idly."""
        prepared = False
        try:
            self._prepare(lease, profile, status_callback, cancellation_check)
            prepared = True
        finally:
            if not prepared:
                self._release_quietly(lease.session_name)

    def _prepare(
        self,
        lease: ColabLeaseRecord,
        profile: ColabResourceProfile,
        status_callback: Callable[[str], None] | None,
        cancellation_check: Callable[[], bool] | None,
    ) -> None:
        """Install and start the worker, then record the runtime as ready."""
        runtime = ColabRuntimeManager(
            runner=self._runner(lease),
            configuration=self.runtime_configuration(profile.torch_source),
            source_bundle=self.source_bundle,
            status_callback=status_callback,
            cancellation_check=cancellation_check,
        )
        runtime.ensure_worker()
        self.lease_manager.mark_ready(
            lease.session_name,
            runtime_fingerprint=self.runtime_fingerprint,
            profile=profile,
        )
        _send_keepalive(self.lease_manager, lease.session_name)

    def _release_quietly(self, session_name: str) -> None:
        """Stop one runtime during error handling without masking the cause."""
        try:
            self.lease_manager.stop(session_name)
        except (ColabCliError, OSError, ValueError, KeyError) as exc:
            logger.error(
                "Unable to stop Colab runtime session=%s; stop it with `colab stop "
                "-s %s`: %s",
                session_name,
                session_name,
                exc,
            )

    def lease_for_environment_id(self, environment_id: str) -> ColabLeaseRecord:
        """Resolve a concrete managed runtime from an assigned environment ID."""
        lease = next(
            (
                record
                for record in self.registry.load()
                if record.environment_id == environment_id
            ),
            None,
        )
        if lease is None:
            raise KeyError(f"Unknown managed Colab environment {environment_id!r}.")
        return lease

    def sync_engine(self, lease: ColabLeaseRecord) -> ModalAssetSyncEngine:
        """Build a direct-filesystem content-addressed sync engine for one runtime."""
        runner = self._runner(lease)
        configuration = self.runtime_configuration(ColabTorchSource.COLAB)

        @contextmanager
        def writeback_activity() -> Iterator[None]:
            """Keep the Colab runtime from idling out during asset uploads and cache transfers."""
            self.lease_manager.begin_activity(lease.session_name)
            try:
                yield
            finally:
                try:
                    self.lease_manager.finish_activity(lease.session_name)
                except (KeyError, OSError, ValueError) as exc:
                    logger.error(
                        "Unable to release Colab write-back activity session=%s: %s",
                        lease.session_name,
                        exc,
                    )

        colab_settings = replace(
            self.settings,
            execution_mode="colab",
            local_storage_root=(
                self.settings.local_storage_root / "colab" / lease.session_name
            ).resolve(),
            remote_storage_root=str(configuration.storage_root),
        )
        return ModalAssetSyncEngine(
            volume=VastSshVolumeBackend(runner, storage_root=configuration.storage_root),
            settings=colab_settings,
            huggingface_asset_registry=self.huggingface_asset_registry,
            huggingface_asset_discovery=self.huggingface_asset_discovery,
            r2_cache=self.r2_cache,
            r2_writeback_activity=writeback_activity,
            remote_activity=writeback_activity,
        )

    def executor(self, torch_source: ColabTorchSource) -> ColabExecutorClient:
        """Return the direct worker executor sharing this controller's lease state."""
        return ColabExecutorClient(
            registry=self.registry,
            lease_manager=self.lease_manager,
            runtime_configuration=self.runtime_configuration(torch_source),
            source_bundle=self.source_bundle,
            colab_cli=self.cli,
            user_directory=self.user_directory,
            settings=self.settings,
            identity_file=self.identity_file,
        )

    def _runner(self, lease: ColabLeaseRecord) -> VastSshRunner:
        """Return the multiplexed SSH runner for one runtime."""
        return colab_ssh_runner(
            session_name=lease.session_name,
            colab_cli=self.cli,
            user_directory=self.user_directory,
            identity_file=self.identity_file,
        )


def resolve_colab_identity_file(
    user_directory: Path,
    environment: Mapping[str, str],
) -> Path | None:
    """Return the configured SSH key, or a dedicated one when none Colab accepts exists."""
    raw_identity = str(environment.get(COLAB_SSH_IDENTITY_FILE_ENV) or "").strip()
    if raw_identity:
        return Path(raw_identity).expanduser().resolve()
    return ensure_colab_ssh_identity(user_directory)


@lru_cache(maxsize=2)
def _cached_source_bundle(
    repo_root: Path,
    comfyui_root: Path | None,
    runtime_fingerprint: str,
) -> bytes:
    """Build one source bundle per runtime fingerprint and reuse it."""
    logger.info(
        "Building Colab worker source bundle fingerprint=%s.",
        runtime_fingerprint[:12],
    )
    return build_source_bundle(repo_root=repo_root, comfyui_root=comfyui_root)


def _emit(callback: Callable[[str], None] | None, message: str) -> None:
    """Forward one acquisition status update when a callback is available."""
    logger.info("Colab capacity: %s", message)
    if callback is not None:
        callback(message)


def run_colab_reaper_cycle(
    manager: ColabLeaseManager,
    *,
    keepalive_interval_seconds: float = COLAB_KEEPALIVE_INTERVAL_SECONDS,
) -> None:
    """Stop idle-expired runtimes and ping retained ones so Colab keeps them.

    Colab reclaims runtimes without kernel activity, and SSH traffic does not
    count, so retained runtimes get a trivial kernel execution periodically.
    """
    try:
        if not manager.registry.load():
            return
        manager.reconcile()
        manager.stop_expired()
    except (ColabCliError, OSError, ValueError, KeyError) as exc:
        logger.warning("Colab idle cleanup failed: %s", exc)
        return
    now = manager.clock()
    for lease in manager.registry.load():
        if lease.owner_id != manager.owner_id or not lease.ready_for_work:
            continue
        last_ping = max(
            lease.last_activity_epoch,
            _LAST_KEEPALIVE_EPOCH.get(lease.session_name, 0.0),
        )
        if now - last_ping >= keepalive_interval_seconds:
            _send_keepalive(manager, lease.session_name)


def _send_keepalive(manager: ColabLeaseManager, session_name: str) -> None:
    """Record kernel activity on one runtime, logging rather than raising."""
    try:
        manager.cli.keep_alive(session_name)
    except ColabCliError as exc:
        logger.warning("Colab keepalive failed session=%s: %s", session_name, exc)
        return
    _LAST_KEEPALIVE_EPOCH[session_name] = manager.clock()


def resume_colab_lease_reaper(settings: ModalSyncSettings) -> bool:
    """Restart idle cleanup at startup when runtimes from an earlier run remain.

    Without this, retained runtimes would keep billing after a ComfyUI restart
    until the next Colab workflow constructs a service.
    """
    user_directory = discover_comfyui_user_directory(settings)
    if user_directory is None:
        return False
    registry = ColabLeaseRegistry.for_user_directory(user_directory)
    try:
        if not registry.load():
            return False
        binary = find_colab_binary(user_directory)
        if binary is None:
            raise ColabCliError("the Google Colab CLI is no longer installed")
        cli = ColabCli.from_environment(binary=binary)
    except (ColabCliError, ValueError) as exc:
        logger.warning(
            "Colab runtimes from an earlier session remain but cannot be managed: %s",
            exc,
        )
        return False
    manager = ColabLeaseManager(cli=cli, registry=registry, owner_id=settings.app_name)
    manager.clear_stale_activity()
    start_colab_lease_reaper(manager)
    return True


def start_colab_lease_reaper(
    manager: ColabLeaseManager,
    *,
    interval_seconds: float = COLAB_REAPER_INTERVAL_SECONDS,
) -> threading.Thread:
    """Start one daemon thread per registry that enforces idle retention."""
    with _REAPER_LOCK:
        existing = _REAPER_THREADS.get(manager.registry.config_path)
        if existing is not None and existing.is_alive():
            return existing
        stop_event = threading.Event()

        def loop() -> None:
            """Run cleanup cycles until the interpreter exits."""
            while not stop_event.wait(interval_seconds):
                run_colab_reaper_cycle(manager)

        thread = threading.Thread(
            target=loop,
            name="colab-lease-reaper",
            daemon=True,
        )
        thread.start()
        _REAPER_THREADS[manager.registry.config_path] = thread
        logger.info("Started Colab idle-runtime reaper.")
        return thread


__all__ = [
    "COLAB_KEEPALIVE_INTERVAL_SECONDS",
    "COLAB_REAPER_INTERVAL_SECONDS",
    "ColabService",
    "resume_colab_lease_reaper",
    "run_colab_reaper_cycle",
    "start_colab_lease_reaper",
]
