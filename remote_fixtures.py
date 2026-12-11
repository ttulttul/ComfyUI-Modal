"""Realistic in-process remote backend fixtures for live ComfyUI bench testing.

Activated only when ``COMFYUI_MODAL_USE_REMOTE_FIXTURES=1`` (or ``true``/``yes``).
Optional JSON configuration can be supplied via ``COMFYUI_MODAL_FIXTURE_CONFIG``
(either a raw JSON object string or a path to a JSON file):

- ``colab_slot_delays``: mapping of ``"<config_id>:<slot>"`` or ``"<slot>"`` to seconds
- ``colab_slot_failures``: list of ``"<config_id>:<slot>"`` or ``"<slot>"`` keys that fail
- ``ssh_sync_delay``: float seconds to sleep during SSH asset prep (default 0.0)
- ``modal_sync_delay``: float seconds to sleep during Modal asset prep (default 0.0)
- ``colab_sync_delay``: float seconds to sleep during Colab asset prep (default 0.0)
- ``execution_delay``: float seconds to sleep per remote execution call (default 0.05)
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

if __package__:
    from .colab_leases import ColabLeaseRecord, ColabLeaseState
    from .execution_environments import (
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionProvider,
        GpuCapability,
    )
    from .remote_hosts import SshHostConfig
    from .sync_engine import SyncCancelledError, SyncedAsset
else:  # pragma: no cover - flat import inside the Modal container.
    from colab_leases import ColabLeaseRecord, ColabLeaseState
    from execution_environments import (
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionProvider,
        GpuCapability,
    )
    from remote_hosts import SshHostConfig
    from sync_engine import SyncCancelledError, SyncedAsset

logger = logging.getLogger(__name__)

REMOTE_FIXTURES_ENV_VAR = "COMFYUI_MODAL_USE_REMOTE_FIXTURES"
REMOTE_FIXTURE_CONFIG_ENV_VAR = "COMFYUI_MODAL_FIXTURE_CONFIG"


def use_remote_fixtures() -> bool:
    """Return whether live remote backend fixtures are enabled via environment."""
    raw = os.environ.get(REMOTE_FIXTURES_ENV_VAR, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RemoteFixtureConfig:
    """Configurable timing and failure knobs for bench-test remote fixtures."""

    colab_slot_delays: dict[str, float] = field(default_factory=dict)
    colab_slot_failures: frozenset[str] = frozenset()
    ssh_sync_delay: float = 0.0
    modal_sync_delay: float = 0.0
    colab_sync_delay: float = 0.0
    execution_delay: float = 0.05

    @classmethod
    def from_environment(cls) -> RemoteFixtureConfig:
        """Load fixture configuration from COMFYUI_MODAL_FIXTURE_CONFIG if set."""
        raw = os.environ.get(REMOTE_FIXTURE_CONFIG_ENV_VAR, "").strip()
        if not raw:
            return cls()
        if raw.startswith("{"):
            data = json.loads(raw)
        else:
            data = json.loads(Path(raw).read_text(encoding="utf-8"))
        return cls(
            colab_slot_delays={
                str(k): float(v) for k, v in (data.get("colab_slot_delays") or {}).items()
            },
            colab_slot_failures=frozenset(
                str(item) for item in (data.get("colab_slot_failures") or ())
            ),
            ssh_sync_delay=float(data.get("ssh_sync_delay", 0.0)),
            modal_sync_delay=float(data.get("modal_sync_delay", 0.0)),
            colab_sync_delay=float(data.get("colab_sync_delay", 0.0)),
            execution_delay=float(data.get("execution_delay", 0.05)),
        )


def _sleep_cancellable(
    seconds: float,
    cancellation_check: Callable[[], bool] | None = None,
) -> None:
    """Sleep for ``seconds`` while polling ``cancellation_check``."""
    if seconds <= 0:
        if cancellation_check is not None and cancellation_check():
            raise SyncCancelledError("Fixture operation was cancelled.")
        return
    deadline = time.monotonic() + seconds
    while True:
        if cancellation_check is not None and cancellation_check():
            raise SyncCancelledError("Fixture operation was cancelled.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.05, remaining))


class FixtureAssetSyncEngine:
    """In-process asset sync engine that exercises the real rewrite/sync protocol."""

    def __init__(
        self,
        *,
        environment_id: str,
        sync_delay_seconds: float = 0.0,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> None:
        """Initialize one fixture sync engine for a target environment."""
        self.environment_id = environment_id
        self.sync_delay_seconds = sync_delay_seconds
        self.cancellation_check = cancellation_check
        self.remote_activity = None

    def preflight_r2_access(
        self,
        status_callback: Callable[..., None] | None = None,
    ) -> None:
        """Simulate preflight check with optional delay and cancellation."""
        if status_callback is not None:
            status_callback("Fixture preflight check", None, None)
        _sleep_cancellable(self.sync_delay_seconds, self.cancellation_check)

    def sync_custom_nodes_directory(
        self,
        status_callback: Callable[..., None] | None = None,
    ) -> SyncedAsset:
        """Return a deterministic fake custom_nodes bundle."""
        if status_callback is not None:
            status_callback("Fixture custom_nodes sync", None, None)
        return SyncedAsset(
            local_path=Path("/tmp/fixture-custom-nodes.tar"),
            remote_path="/comfy-cache/fixture-custom-nodes.tar",
            sha256="fixture-custom-nodes-sha256",
            uploaded=False,
        )

    def create_request_asset_cache(self, prompt_input_values: Any) -> dict[str, Any]:
        """Consume the input generator (matching real sync_engine) and return empty cache."""
        list(prompt_input_values)
        return {}

    def sync_prompt_inputs(
        self,
        inputs: Mapping[str, Any],
        *,
        request_cache: Any = None,
        status_callback: Callable[..., None] | None = None,
    ) -> tuple[dict[str, Any], list[SyncedAsset]]:
        """Pass prompt inputs through unchanged with zero uploaded assets."""
        del request_cache, status_callback
        return dict(inputs), []


class FixtureColabService:
    """In-process Google Colab service fixture that produces real ColabLeaseRecords."""

    def __init__(self, config: RemoteFixtureConfig | None = None) -> None:
        """Initialize the fixture Colab service with optional delay/failure config."""
        self.config = config or RemoteFixtureConfig.from_environment()
        self.r2_cache: Any | None = None

    def scheduling_state(self, profile: Any) -> EnvironmentSchedulingState:
        """Return a healthy scheduler state for one Colab profile."""
        vram_bytes = 96 * 1024**3 if str(profile.gpu_type).upper() == "G4" else 24 * 1024**3
        ram_bytes = 176 * 1024**3 if getattr(profile, "high_mem", False) else 52 * 1024**3
        return EnvironmentSchedulingState(
            environment_id=profile.environment_id,
            provider=ExecutionProvider.COLAB,
            enabled=True,
            health=EnvironmentHealth.READY,
            cost_usd_per_second=0.0,
            capabilities=EnvironmentCapabilities(
                architecture="x86_64",
                operating_system="linux",
                cpu_count=8,
                total_ram_bytes=ram_bytes,
                available_ram_bytes=ram_bytes,
                available_disk_bytes=128 * 1024**3,
                docker_version="colab-fixture",
                docker_rootless=False,
                nvidia_container_runtime=True,
                gpus=(
                    GpuCapability(
                        uuid=f"fixture-colab-{profile.gpu_type}",
                        name=f"Colab Fixture {profile.gpu_type}",
                        total_vram_bytes=vram_bytes,
                    ),
                ),
            ),
            maximum_workers=max(1, int(getattr(profile, "instance_count", 1))),
        )

    def acquire_sync(
        self,
        profile: Any,
        *,
        slot: int = 0,
        status_callback: Callable[[str], None] | None = None,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> ColabLeaseRecord:
        """Simulate acquiring one Colab slot with configured delay or failure."""
        config_id = str(getattr(profile, "profile_id", "colab"))
        slot_key = f"{config_id}:{slot}"
        delay = self.config.colab_slot_delays.get(
            slot_key,
            self.config.colab_slot_delays.get(str(slot), 0.5),
        )
        if status_callback is not None:
            status_callback(f"Fixture acquiring Colab {config_id} slot {slot} ({delay:.2f}s)")
        _sleep_cancellable(delay, cancellation_check)
        if slot_key in self.config.colab_slot_failures or str(slot) in self.config.colab_slot_failures:
            raise RuntimeError(f"Fixture simulated Colab refusal for {slot_key}")
        now = time.time()
        vram_bytes = 96 * 1024**3 if str(profile.gpu_type).upper() == "G4" else 24 * 1024**3
        ram_bytes = 176 * 1024**3 if getattr(profile, "high_mem", False) else 52 * 1024**3
        return ColabLeaseRecord(
            session_name=f"fixture-colab-{config_id}-s{slot}",
            owner_id="fixture-owner",
            profile_id=config_id,
            profile_name=str(getattr(profile, "display_name", config_id)),
            profile_fingerprint=f"fixture-fp-{config_id}",
            slot=slot,
            gpu_type=str(profile.gpu_type),
            high_mem=bool(getattr(profile, "high_mem", False)),
            vram_bytes=vram_bytes,
            ram_bytes=ram_bytes,
            hourly_cost_usd=0.0,
            idle_retention_seconds=1200.0,
            runtime_fingerprint="fixture-runtime-fp",
            created_at_epoch=now,
            last_activity_epoch=now,
            idle_deadline_epoch=now + 1200.0,
            state=ColabLeaseState.READY,
        )

    def sync_engine(self, lease: ColabLeaseRecord) -> FixtureAssetSyncEngine:
        """Return a fixture sync engine for one acquired Colab lease."""
        return FixtureAssetSyncEngine(
            environment_id=lease.environment_id,
            sync_delay_seconds=self.config.colab_sync_delay,
        )


def fixture_ssh_host_for_configuration(configuration: Any) -> SshHostConfig:
    """Return a ready fixture SshHostConfig for one workflow SSH configuration."""
    base_host = getattr(configuration, "host", configuration)
    return replace(
        base_host,
        enabled=True,
        capabilities=EnvironmentCapabilities(
            architecture="x86_64",
            operating_system="linux",
            cpu_count=16,
            total_ram_bytes=64 * 1024**3,
            available_ram_bytes=48 * 1024**3,
            available_disk_bytes=256 * 1024**3,
            docker_version="fixture-docker",
            docker_rootless=False,
            nvidia_container_runtime=True,
            gpus=(
                GpuCapability(
                    uuid=f"fixture-ssh-{base_host.environment_id}",
                    name="Fixture RTX 4090",
                    total_vram_bytes=24 * 1024**3,
                ),
            ),
        ),
        health=EnvironmentHealth.READY,
    )


class FixtureRemoteExecutorClient:
    """Execute remote payloads locally while validating real remote-worker contracts."""

    def __init__(self, config: RemoteFixtureConfig | None = None) -> None:
        """Initialize the fixture executor client."""
        self.config = config or RemoteFixtureConfig.from_environment()

    def _validate_worker_contract(self, payload: Mapping[str, Any]) -> None:
        """Enforce the same payload invariants that real remote workers expect."""
        bundle = payload.get("custom_nodes_bundle")
        if bundle is not None:
            if not isinstance(bundle, str):
                raise AttributeError(
                    f"'{type(bundle).__name__}' object has no attribute 'lstrip'"
                )
            _ = bundle.lstrip("/")
        provider = str(payload.get("execution_provider") or "modal").strip().lower()
        if provider == "colab" and not payload.get("colab_session_name"):
            raise RuntimeError("Fixture Colab worker requires colab_session_name in payload.")

    def execute_payload(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Validate payload contract and return deterministic outputs for bench testing."""
        self._validate_worker_contract(payload)
        if self.config.execution_delay > 0:
            time.sleep(self.config.execution_delay)
        logger.info(
            "Fixture remote executor running component=%s provider=%s environment=%s.",
            payload.get("component_id"),
            payload.get("execution_provider"),
            payload.get("execution_environment_id"),
        )
        boundary_outputs = payload.get("boundary_outputs") or []
        first_input = next(iter(kwargs.values()), None)
        outputs: list[Any] = []
        for spec in boundary_outputs:
            io_type = str(spec.get("io_type") or "") if isinstance(spec, Mapping) else ""
            if io_type == "LATENT" and isinstance(first_input, Mapping) and "samples" in first_input:
                outputs.append(first_input)
            elif first_input is not None:
                outputs.append(first_input)
            else:
                outputs.append(f"fixture:{payload.get('component_id')}")
        return tuple(outputs)
