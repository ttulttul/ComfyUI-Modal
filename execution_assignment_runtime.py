"""Runtime backend construction and placement metadata for execution assignments."""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__:
    from .execution_environments import (
        EnvironmentHealth,
        ExecutionAssignment,
        ExecutionProvider,
    )
    from .r2_cache import BackingCacheClient, R2CacheClient
    from .r2_credentials import R2CredentialStore
    from .remote_configurations import (
        ColabRemoteConfiguration,
        ModalRemoteConfiguration,
        GcsStorageBackingConfiguration,
        R2StorageBackingConfiguration,
        RemoteConfigurationSet,
        SshRemoteConfiguration,
    )
    from .remote_hosts import SshHostConfig
    from .remote_plan_types import ComponentExecutionPlan, ModalPromptValidationError
    from .settings import ModalSyncSettings
    from .ssh_docker import SshDockerController, SshDockerVolumeBackend
    from .ssh_runtime import SshRuntimeManager
    from .sync_engine import ModalAssetSyncEngine, ModalVolumeBackend
else:  # pragma: no cover - flat import inside the Modal container.
    from execution_environments import (
        EnvironmentHealth,
        ExecutionAssignment,
        ExecutionProvider,
    )
    from r2_cache import BackingCacheClient, R2CacheClient
    from r2_credentials import R2CredentialStore
    from remote_configurations import (
        ColabRemoteConfiguration,
        ModalRemoteConfiguration,
        GcsStorageBackingConfiguration,
        R2StorageBackingConfiguration,
        RemoteConfigurationSet,
        SshRemoteConfiguration,
    )
    from remote_hosts import SshHostConfig
    from remote_plan_types import ComponentExecutionPlan, ModalPromptValidationError
    from settings import ModalSyncSettings
    from ssh_docker import SshDockerController, SshDockerVolumeBackend
    from ssh_runtime import SshRuntimeManager
    from sync_engine import ModalAssetSyncEngine, ModalVolumeBackend

logger = logging.getLogger(__name__)


def _ssh_sync_engine(
    *,
    host: SshHostConfig,
    settings: ModalSyncSettings,
    r2_cache: BackingCacheClient | None = None,
) -> ModalAssetSyncEngine:
    """Build a content-addressed sync engine for one SSH Docker host."""
    ssh_settings = replace(
        settings,
        execution_mode="ssh_docker",
        volume_name=host.resolved_storage_volume_name,
        local_storage_root=(
            settings.local_storage_root / "ssh" / host.environment_id
        ).resolve(),
        remote_storage_root="/storage",
    )
    resolved_r2_cache = r2_cache or R2CacheClient.from_environment()
    controller = SshDockerController(host)
    runtime_manager = SshRuntimeManager(
        controller=controller,
        repo_root=Path(__file__).resolve().parent,
        settings=settings,
    )
    materializer_spec = runtime_manager.runtime_spec()

    def prepare_materializer_image() -> None:
        """Make the SSH runtime image available before an R2 helper starts."""
        runtime_manager.ensure_image(materializer_spec)

    volume = SshDockerVolumeBackend(
        controller,
        host.resolved_storage_volume_name,
        materializer_image=materializer_spec.image_tag,
        materializer_image_preparer=(
            prepare_materializer_image if resolved_r2_cache is not None else None
        ),
    )
    return ModalAssetSyncEngine(
        volume=volume,
        settings=ssh_settings,
        r2_cache=resolved_r2_cache,
    )


def _workflow_r2_cache(
    configuration_set: RemoteConfigurationSet | None,
) -> BackingCacheClient | None:
    """Resolve the connected shared model cache: R2 or Google Cloud Storage."""
    if configuration_set is None:
        return None
    gcs_configurations = [
        configuration
        for configuration in configuration_set.storage_configurations
        if isinstance(configuration, GcsStorageBackingConfiguration)
    ]
    if gcs_configurations:
        return _workflow_gcs_cache(gcs_configurations[0])
    r2_configurations = [
        configuration
        for configuration in configuration_set.storage_configurations
        if isinstance(configuration, R2StorageBackingConfiguration)
    ]
    if not r2_configurations:
        return None
    storage = r2_configurations[0]
    try:
        configuration = R2CredentialStore().cache_configuration(storage)
    except (RuntimeError, ValueError) as exc:
        raise ModalPromptValidationError(str(exc)) from exc
    return R2CacheClient(configuration)


def _workflow_gcs_cache(storage: GcsStorageBackingConfiguration) -> BackingCacheClient:
    """Build the GCS cache authorized by the Colab CLI's Google sign-in."""
    if __package__:
        from .colab_cli import ColabCli
        from .colab_cli_install import find_colab_binary
        from .gcs_cache import ColabCliAccessTokenSource, GcsCacheClient
        from .settings import discover_comfyui_user_directory, get_settings
    else:  # pragma: no cover - flat import inside the Modal container.
        from colab_cli import ColabCli
        from colab_cli_install import find_colab_binary
        from gcs_cache import ColabCliAccessTokenSource, GcsCacheClient
        from settings import discover_comfyui_user_directory, get_settings

    user_directory = discover_comfyui_user_directory(get_settings())
    binary = find_colab_binary(user_directory) if user_directory is not None else None
    if binary is None:
        raise ModalPromptValidationError(
            "Google Cloud Storage Configuration uses the Google Colab sign-in, but "
            "the Colab CLI is not installed. Click Login on a Google Colab "
            "Configuration node first."
        )
    logger.info(
        "Using Google Cloud Storage cache bucket=%s project=%s.",
        storage.bucket,
        storage.project_id,
    )
    return GcsCacheClient(
        configuration=storage.cache_configuration(),
        token_source=ColabCliAccessTokenSource(ColabCli.from_environment(binary=binary)),
    )


def _stamp_execution_assignment(
    payload: dict[str, Any],
    assignment: ExecutionAssignment,
    worker_index: int = 0,
    execution_history_signature: str | None = None,
    execution_location: str | None = None,
    provider_metadata: Mapping[str, Any] | None = None,
    mapped_lane_placements: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Attach provider placement to a payload and every nested proxy phase."""
    payload["execution_provider"] = assignment.provider.value
    payload["execution_environment_id"] = assignment.environment_id
    payload["execution_worker_index"] = worker_index
    if execution_location:
        payload["execution_location"] = execution_location
    if execution_history_signature:
        payload["execution_history_signature"] = execution_history_signature
    if provider_metadata:
        payload.update(provider_metadata)
    if mapped_lane_placements:
        payload["mapped_lane_placements"] = [
            dict(placement) for placement in mapped_lane_placements
        ]
    split_payloads = payload.get("split_proxy_payloads")
    nested_payloads: list[dict[str, Any]] = []
    if isinstance(split_payloads, dict):
        nested_payloads.extend(
            nested_payload
            for nested_payload in split_payloads.values()
            if isinstance(nested_payload, dict)
        )
    elif isinstance(split_payloads, list):
        nested_payloads.extend(
            nested_payload
            for nested_payload in split_payloads
            if isinstance(nested_payload, dict)
        )
    for nested_payload in nested_payloads:
        _stamp_execution_assignment(
            nested_payload,
            assignment,
            worker_index,
            execution_history_signature,
            execution_location,
            provider_metadata,
            mapped_lane_placements,
        )


def _ssh_hostname(ssh_target: str) -> str:
    """Return the host portion of one validated OpenSSH destination."""
    host = ssh_target.rsplit("@", 1)[-1].strip()
    if host.startswith("[") and "]" in host:
        return host[1 : host.index("]")]
    return host


def _execution_location_for_assignment(
    assignment: ExecutionAssignment,
    ssh_hosts_by_id: Mapping[str, SshHostConfig],
    vast_leases_by_environment: Mapping[str, Any] | None = None,
    colab_leases_by_environment: Mapping[str, Any] | None = None,
) -> str | None:
    """Return the runtime location label known before remote dispatch."""
    if assignment.provider is ExecutionProvider.MODAL:
        return None
    if assignment.provider is ExecutionProvider.COLAB:
        lease = (colab_leases_by_environment or {}).get(assignment.environment_id)
        if lease is not None:
            return f"Colab {lease.gpu_type} ({lease.session_name})"
        return assignment.environment_id
    if assignment.provider is ExecutionProvider.VAST:
        lease = (vast_leases_by_environment or {}).get(assignment.environment_id)
        if lease is not None:
            return str(lease.ssh_host or lease.gpu_name)
        return assignment.environment_id
    host = ssh_hosts_by_id.get(assignment.environment_id)
    return _ssh_hostname(host.ssh_target) if host is not None else assignment.environment_id


def _vast_provider_metadata(lease: Any) -> dict[str, Any]:
    """Return credential-free lease details for execution and local status output."""
    metadata = {
        "vast_instance_id": lease.instance_id,
        "vast_profile_id": lease.profile_id,
        "vast_profile_name": lease.profile_name,
        "vast_gpu_name": lease.gpu_name,
        "vast_gpu_count": lease.gpu_count,
        "vast_gpu_ram_mb": lease.gpu_ram_mb,
        "vast_hourly_cost_usd": lease.hourly_cost_usd,
        "vast_idle_retention_seconds": lease.idle_retention_seconds,
    }
    runtime_fingerprint = getattr(lease, "runtime_fingerprint", None)
    worker_image = getattr(lease, "worker_image", None)
    if runtime_fingerprint is not None and worker_image is not None:
        metadata["vast_runtime_fingerprint"] = runtime_fingerprint
        metadata["vast_worker_image"] = worker_image
    return metadata


def _colab_provider_metadata(
    lease: Any,
    configuration: ColabRemoteConfiguration | None,
) -> dict[str, Any]:
    """Return credential-free runtime details stamped into execution payloads."""
    metadata: dict[str, Any] = {
        "colab_session_name": lease.session_name,
        "colab_profile_id": lease.profile_id,
        "colab_profile_name": lease.profile_name,
        "colab_gpu_type": lease.gpu_type,
        "colab_hourly_cost_usd": lease.hourly_cost_usd,
        "colab_idle_retention_seconds": lease.idle_retention_seconds,
        "colab_runtime_fingerprint": lease.runtime_fingerprint,
    }
    if configuration is not None:
        metadata.update(
            {
                "colab_torch_source": configuration.profile.torch_source.value,
                "remote_configuration_id": configuration.configuration_id,
                "remote_configuration_name": configuration.display_name,
            }
        )
    return metadata


def _configured_provider_metadata(
    *,
    execution_plan: ComponentExecutionPlan,
    assignment: ExecutionAssignment,
    vast_leases_by_environment: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return safe provider metadata needed to execute one prepared assignment."""
    if assignment.provider is ExecutionProvider.VAST:
        return _vast_provider_metadata(
            vast_leases_by_environment[assignment.environment_id]
        )
    configuration_id = assignment.configuration_id
    configuration = (
        execution_plan.configurations_by_id.get(configuration_id)
        if configuration_id is not None
        else None
    )
    if assignment.provider is ExecutionProvider.COLAB:
        lease = execution_plan.colab_leases_by_environment.get(assignment.environment_id)
        if lease is None and assignment.environment_id in execution_plan.deferred_environment_acquirers:
            if isinstance(configuration, ColabRemoteConfiguration):
                return {
                    "remote_configuration_id": configuration.configuration_id,
                    "remote_configuration_name": configuration.display_name,
                }
            return {}
        return _colab_provider_metadata(
            execution_plan.colab_leases_by_environment[assignment.environment_id],
            configuration if isinstance(configuration, ColabRemoteConfiguration) else None,
        )
    if configuration_id is None:
        return None
    if isinstance(configuration, ModalRemoteConfiguration):
        return {
            "remote_configuration_id": configuration.configuration_id,
            "remote_configuration_name": configuration.display_name,
            "modal_gpu": configuration.gpu_type,
            "modal_max_containers": configuration.instance_count,
            **configuration.cooldown.to_payload_fields(),
        }
    if isinstance(configuration, SshRemoteConfiguration):
        host = execution_plan.ssh_hosts_by_id[configuration.configuration_id]
        portable_host = replace(
            host,
            health=EnvironmentHealth.UNKNOWN,
            last_error=None,
        )
        return {
            "remote_configuration_id": configuration.configuration_id,
            "remote_configuration_name": configuration.display_name,
            "ssh_host_config": portable_host.to_dict(),
        }
    return None


def _mapped_lane_placements_for_component(
    *,
    execution_plan: ComponentExecutionPlan,
    assignment: ExecutionAssignment,
    lane_environment_ids: Sequence[str],
    ssh_hosts_by_id: Mapping[str, SshHostConfig],
    vast_leases_by_environment: Mapping[str, Any],
    colab_leases_by_environment: Mapping[str, Any],
    custom_nodes_bundles_by_environment: Mapping[str, Any] | None = None,
    lane_assignments: Sequence[ExecutionAssignment] | None = None,
) -> list[dict[str, Any]]:
    """Build credential-free per-lane placement dicts for one mapped component."""
    resolved_lanes: list[ExecutionAssignment]
    if lane_assignments:
        resolved_lanes = list(lane_assignments)
    elif len(lane_environment_ids) > 1:
        resolved_lanes = [
            replace(assignment, environment_id=environment_id)
            for environment_id in lane_environment_ids
        ]
    else:
        return []
    if len(resolved_lanes) <= 1:
        return []
    placements: list[dict[str, Any]] = []
    for lane_assignment in resolved_lanes:
        environment_id = lane_assignment.environment_id
        location = _execution_location_for_assignment(
            lane_assignment,
            ssh_hosts_by_id,
            vast_leases_by_environment,
            colab_leases_by_environment,
        )
        metadata = _configured_provider_metadata(
            execution_plan=execution_plan,
            assignment=lane_assignment,
            vast_leases_by_environment=vast_leases_by_environment,
        )
        placement: dict[str, Any] = {
            "execution_provider": lane_assignment.provider.value,
            "execution_environment_id": environment_id,
            "execution_worker_index": lane_assignment.capacity_slot_index,
        }
        if location:
            placement["execution_location"] = location
        if metadata:
            placement.update(metadata)
        if custom_nodes_bundles_by_environment is not None:
            bundle = custom_nodes_bundles_by_environment.get(environment_id)
            if bundle is not None:
                placement["custom_nodes_bundle"] = bundle.remote_path
        placements.append(placement)
    return placements


def _ensure_remote_sync_backend(
    settings: ModalSyncSettings,
    sync_engine: ModalAssetSyncEngine,
) -> None:
    """Fail before queueing when remote execution cannot write to Modal-visible storage."""
    if settings.execution_mode == "local":
        return
    if isinstance(sync_engine.volume, ModalVolumeBackend):
        return
    raise ModalPromptValidationError(
        "Remote Modal execution requires asset sync to use the Modal volume backend, "
        f"but the active sync backend is {type(sync_engine.volume).__name__}. "
        "Restart ComfyUI with COMFY_MODAL_EXECUTION_MODE=remote and the Modal SDK available "
        "so synced assets and custom_nodes bundles are visible inside Modal workers."
    )
