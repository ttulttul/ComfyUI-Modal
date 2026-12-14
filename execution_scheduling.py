"""Provider-neutral execution planning, capacity acquisition, and assignment metadata."""

from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping

if __package__:
    from .execution_assignment_runtime import (
        _configured_provider_metadata,
        _ensure_remote_sync_backend,
        _execution_location_for_assignment,
        _ssh_hostname,
        _ssh_sync_engine,
        _stamp_execution_assignment,
        _vast_provider_metadata,
        _workflow_r2_cache,
    )
    from .execution_environments import (
        ComponentResourceRequirements,
        CostAwareEnvironmentScheduler,
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionAssignment,
        ExecutionPolicy,
        ExecutionProvider,
        GpuCapability,
        NoCompatibleExecutionEnvironmentError,
        WorkflowExecutionPreferences,
    )
    from .execution_history import ExecutionHistory
    from .execution_plan_reporting import (
        _assignment_hardware_payload,
        _cached_r2_storage_usage,
        _configuration_field,
        _configuration_host,
        _planned_execution_assignments_payload,
        _r2_storage_from_usage_payload,
        _refresh_r2_storage_usage,
        _safe_remote_configuration_payload,
    )
    from .execution_resource_estimates import (
        _component_execution_signature,
        _component_memory_estimate,
        _component_model_asset_sizes,
        _component_profile_memory_estimate,
        _component_required_provider,
        _is_additive_model_node,
        _iter_prompt_string_values,
        _prompt_llm_model_references,
        _resolve_prompt_llm_profiles,
    )
    from .modal_hardware import (
        _MODAL_GPU_COST_USD_PER_SECOND,
        _MODAL_GPU_VRAM_GB,
    )
    from .remote_configuration_nodes import compile_remote_configuration_set
    from .colab_scheduling import (
        build_deferred_colab_slot_acquirers,
        configured_colab_service,
        colab_candidate_environment,
        prepare_selected_colab_capacity,
    )
    from .remote_configurations import (
        ColabRemoteConfiguration,
        ModalRemoteConfiguration,
        RemoteConfiguration,
        RemoteConfigurationSet,
        SshRemoteConfiguration,
        VastRemoteConfiguration,
    )
    from .remote_graph_analysis import _component_execution_stages
    from .remote_hosts import RemoteHostRegistry, SshHostConfig
    from .remote_plan_types import (
        ComponentExecutionPlan,
        ComponentMemoryEstimate,
        ModalPromptValidationError,
        RemoteComponentPlan,
    )
    from .settings import (
        ModalSyncSettings,
        discover_comfyui_user_directory,
        settings_for_modal_gpu,
    )
    from .ssh_docker import SshDockerController
    from .sync_engine import SyncCancelledError
    from .vast_config_node import extract_vast_profiles
    from .vast_service import VastProfileQuote, VastSearchRequirements, VastService
else:  # pragma: no cover - flat import inside the Modal container.
    from execution_assignment_runtime import (
        _configured_provider_metadata,
        _ensure_remote_sync_backend,
        _execution_location_for_assignment,
        _ssh_hostname,
        _ssh_sync_engine,
        _stamp_execution_assignment,
        _vast_provider_metadata,
        _workflow_r2_cache,
    )
    from execution_environments import (
        ComponentResourceRequirements,
        CostAwareEnvironmentScheduler,
        EnvironmentCapabilities,
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionAssignment,
        ExecutionPolicy,
        ExecutionProvider,
        GpuCapability,
        NoCompatibleExecutionEnvironmentError,
        WorkflowExecutionPreferences,
    )
    from execution_history import ExecutionHistory
    from execution_plan_reporting import (
        _assignment_hardware_payload,
        _cached_r2_storage_usage,
        _configuration_field,
        _configuration_host,
        _planned_execution_assignments_payload,
        _r2_storage_from_usage_payload,
        _refresh_r2_storage_usage,
        _safe_remote_configuration_payload,
    )
    from execution_resource_estimates import (
        _component_execution_signature,
        _component_memory_estimate,
        _component_model_asset_sizes,
        _component_profile_memory_estimate,
        _component_required_provider,
        _is_additive_model_node,
        _iter_prompt_string_values,
        _prompt_llm_model_references,
        _resolve_prompt_llm_profiles,
    )
    from modal_hardware import (
        _MODAL_GPU_COST_USD_PER_SECOND,
        _MODAL_GPU_VRAM_GB,
    )
    from remote_configuration_nodes import compile_remote_configuration_set
    from colab_scheduling import (
        build_deferred_colab_slot_acquirers,
        configured_colab_service,
        colab_candidate_environment,
        prepare_selected_colab_capacity,
    )
    from remote_configurations import (
        ColabRemoteConfiguration,
        ModalRemoteConfiguration,
        RemoteConfiguration,
        RemoteConfigurationSet,
        SshRemoteConfiguration,
        VastRemoteConfiguration,
    )
    from remote_graph_analysis import _component_execution_stages
    from remote_hosts import RemoteHostRegistry, SshHostConfig
    from remote_plan_types import (
        ComponentExecutionPlan,
        ComponentMemoryEstimate,
        ModalPromptValidationError,
        RemoteComponentPlan,
    )
    from settings import (
        ModalSyncSettings,
        discover_comfyui_user_directory,
        settings_for_modal_gpu,
    )
    from ssh_docker import SshDockerController
    from sync_engine import SyncCancelledError
    from vast_config_node import extract_vast_profiles
    from vast_service import VastProfileQuote, VastSearchRequirements, VastService

logger = logging.getLogger(__name__)

SetupStatusCallback = Callable[[str, int | None, int | None], None]
EnvironmentSetupStatusCallback = Callable[
    [str, str, int | None, int | None], None
]
ExecutionPlanStatusCallback = Callable[
    [dict[str, dict[str, Any]], list[dict[str, Any]]], None
]

def _modal_environment_state(settings: ModalSyncSettings) -> EnvironmentSchedulingState:
    """Return the scheduler-facing state of the selected Modal GPU target."""
    modal_gpu = settings.modal_gpu
    vram_bytes = int(_MODAL_GPU_VRAM_GB.get(modal_gpu, 0.0) * 1024**3)
    capabilities = EnvironmentCapabilities(
        architecture="x86_64",
        operating_system="linux",
        cpu_count=1,
        total_ram_bytes=max(vram_bytes, 1),
        available_ram_bytes=None,
        available_disk_bytes=None,
        docker_version="modal-managed",
        docker_rootless=False,
        nvidia_container_runtime=True,
        gpus=(
            GpuCapability(
                uuid=f"modal-{modal_gpu.lower()}",
                name=modal_gpu,
                total_vram_bytes=vram_bytes,
            ),
        ),
    )
    return EnvironmentSchedulingState(
        environment_id=f"modal:{modal_gpu}",
        provider=ExecutionProvider.MODAL,
        enabled=True,
        health=EnvironmentHealth.READY,
        cost_usd_per_second=_MODAL_GPU_COST_USD_PER_SECOND.get(modal_gpu),
        capabilities=capabilities,
        maximum_workers=settings.max_containers or 1,
    )


def _modal_configuration_environment_state(
    configuration: ModalRemoteConfiguration,
    settings: ModalSyncSettings,
) -> EnvironmentSchedulingState:
    """Return one scheduler state for a workflow-declared Modal capacity pool."""
    selected_settings = settings_for_modal_gpu(settings, configuration.gpu_type)
    base_state = _modal_environment_state(selected_settings)
    return replace(
        base_state,
        environment_id=(
            f"modal:{configuration.configuration_id}:{configuration.gpu_type}"
        ),
        configuration_id=configuration.configuration_id,
        display_name=configuration.display_name,
        maximum_workers=configuration.instance_count,
    )


def _ssh_host_registry(settings: ModalSyncSettings) -> RemoteHostRegistry | None:
    """Return the persistent SSH host registry when a user directory exists."""
    user_directory = discover_comfyui_user_directory(settings)
    if user_directory is None:
        return None
    return RemoteHostRegistry.for_user_directory(user_directory)


def _configured_ssh_hosts(settings: ModalSyncSettings) -> tuple[SshHostConfig, ...]:
    """Return configured SSH hosts without probing during queue submission."""
    registry = _ssh_host_registry(settings)
    if registry is None:
        return ()
    return registry.load().hosts


def _schedulable_ssh_hosts(settings: ModalSyncSettings) -> tuple[SshHostConfig, ...]:
    """Probe every enabled host immediately before cost-aware scheduling."""
    hosts = _configured_ssh_hosts(settings)
    registry = _ssh_host_registry(settings)
    if registry is None:
        return hosts
    probe_hosts = [host for host in hosts if host.enabled and not host.draining]
    if not probe_hosts:
        return hosts

    with ThreadPoolExecutor(max_workers=min(8, len(probe_hosts))) as executor:
        refreshed = {
            host.environment_id: future.result()
            for host, future in (
                (host, executor.submit(_refresh_ssh_host, host, registry))
                for host in probe_hosts
            )
        }
    return tuple(refreshed.get(host.environment_id, host) for host in hosts)


def _refresh_ssh_host(
    host: SshHostConfig,
    registry: RemoteHostRegistry,
) -> SshHostConfig:
    """Probe and persist one host without aborting other candidates."""
    try:
        capabilities = SshDockerController(host).probe_capabilities()
        return registry.update_probe_result(
            host.environment_id,
            capabilities=capabilities,
            health=EnvironmentHealth.READY,
            last_error=None,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Remote environment probe failed environment=%s: %s",
            host.environment_id,
            exc,
        )
        try:
            return registry.update_probe_result(
                host.environment_id,
                capabilities=host.capabilities,
                health=EnvironmentHealth.UNAVAILABLE,
                last_error=str(exc),
            )
        except (KeyError, OSError, ValueError):
            return replace(
                host,
                health=EnvironmentHealth.UNAVAILABLE,
                last_error=str(exc),
            )


def _execution_history(settings: ModalSyncSettings) -> ExecutionHistory | None:
    """Return local runtime history when the ComfyUI user directory is known."""
    user_directory = discover_comfyui_user_directory(settings)
    if user_directory is None:
        return None
    return ExecutionHistory.for_user_directory(user_directory)


def _maximum_capacity_state(
    environment: EnvironmentSchedulingState,
) -> EnvironmentSchedulingState:
    """Return an optimistic state used only to identify reclaimable SSH capacity."""
    capabilities = environment.capabilities
    if environment.provider is not ExecutionProvider.SSH_DOCKER or capabilities is None:
        return environment
    return replace(
        environment,
        capabilities=replace(
            capabilities,
            available_ram_bytes=capabilities.total_ram_bytes,
            gpus=tuple(
                replace(gpu, free_vram_bytes=gpu.total_vram_bytes)
                for gpu in capabilities.gpus
            ),
        ),
    )


def _reprobe_reclaimed_ssh_host(
    host: SshHostConfig,
    settings: ModalSyncSettings,
) -> SshHostConfig:
    """Probe a reclaimed host and persist its new free-memory measurements."""
    registry = _ssh_host_registry(settings)
    if registry is not None:
        return _refresh_ssh_host(host, registry)
    try:
        capabilities = SshDockerController(host).probe_capabilities()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Remote environment re-probe failed after worker reclaim "
            "environment=%s: %s",
            host.environment_id,
            exc,
        )
        return replace(
            host,
            health=EnvironmentHealth.UNAVAILABLE,
            last_error=str(exc),
        )
    return replace(
        host,
        capabilities=capabilities,
        health=EnvironmentHealth.READY,
        last_error=None,
    )


def _probe_workflow_ssh_configuration(
    configuration: SshRemoteConfiguration,
) -> SshHostConfig:
    """Probe one workflow-declared SSH host without mutating the global registry."""
    host = configuration.host
    try:
        capabilities = SshDockerController(host).probe_capabilities()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Workflow SSH environment probe failed configuration=%s environment=%s: %s",
            configuration.display_name,
            host.environment_id,
            exc,
        )
        return replace(
            host,
            capabilities=None,
            health=EnvironmentHealth.UNAVAILABLE,
            last_error=str(exc),
        )
    return replace(
        host,
        capabilities=capabilities,
        health=EnvironmentHealth.READY,
        last_error=None,
    )


def _optional_scheduler_choice(
    scheduler: CostAwareEnvironmentScheduler,
    environments: list[EnvironmentSchedulingState],
    requirements: ComponentResourceRequirements,
) -> tuple[
    ExecutionAssignment | None,
    NoCompatibleExecutionEnvironmentError | None,
]:
    """Return a scheduler choice and preserve a compatibility failure for fallback."""
    try:
        return scheduler.choose(environments, requirements), None
    except NoCompatibleExecutionEnvironmentError as exc:
        return None, exc


def _require_scheduler_choice(
    assignment: ExecutionAssignment | None,
    error: NoCompatibleExecutionEnvironmentError | None,
) -> ExecutionAssignment:
    """Return an existing scheduler choice or raise its compatibility detail."""
    if assignment is not None:
        return assignment
    if error is not None:
        raise error
    raise RuntimeError("Scheduler failed without an incompatibility reason.")


def _remove_idle_ssh_workers_for_reclaim(host: SshHostConfig) -> tuple[str, ...]:
    """Recycle idle managed workers without disrupting fallback placement."""
    try:
        return SshDockerController(host).remove_idle_managed_workers()
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Could not reclaim managed SSH worker capacity environment=%s: %s",
            host.environment_id,
            exc,
        )
        return ()


def _reclaim_improves_assignment(
    optimistic: ExecutionAssignment,
    actual: ExecutionAssignment | None,
    requirements: ComponentResourceRequirements,
) -> bool:
    """Return whether reclaim unlocks required or materially better placement."""
    if actual is None:
        return True
    if optimistic.environment_id == actual.environment_id:
        return False
    preferred = requirements.preferred_environment_ids
    if optimistic.environment_id in preferred:
        if actual.environment_id not in preferred:
            return True
        return preferred.index(optimistic.environment_id) < preferred.index(
            actual.environment_id
        )
    if optimistic.predicted_cost_usd is None:
        return False
    if actual.predicted_cost_usd is None:
        return True
    return optimistic.predicted_cost_usd < actual.predicted_cost_usd


def _choose_with_idle_ssh_worker_reclaim(
    *,
    scheduler: CostAwareEnvironmentScheduler,
    environments: list[EnvironmentSchedulingState],
    requirements: ComponentResourceRequirements,
    ssh_hosts_by_id: dict[str, SshHostConfig],
    settings: ModalSyncSettings,
) -> ExecutionAssignment:
    """Choose an environment, recycling a cheaper idle SSH worker when necessary."""
    actual_assignment, actual_error = _optional_scheduler_choice(
        scheduler,
        environments,
        requirements,
    )
    optimistic_assignment, _ = _optional_scheduler_choice(
        scheduler,
        [_maximum_capacity_state(environment) for environment in environments],
        requirements,
    )
    if optimistic_assignment is None:
        return _require_scheduler_choice(actual_assignment, actual_error)

    if (
        optimistic_assignment.provider is not ExecutionProvider.SSH_DOCKER
        or not _reclaim_improves_assignment(
            optimistic_assignment,
            actual_assignment,
            requirements,
        )
    ):
        return _require_scheduler_choice(actual_assignment, actual_error)

    host = ssh_hosts_by_id.get(optimistic_assignment.environment_id)
    if host is None:
        return _require_scheduler_choice(actual_assignment, actual_error)

    removed_workers = _remove_idle_ssh_workers_for_reclaim(host)
    if not removed_workers:
        return _require_scheduler_choice(actual_assignment, actual_error)

    logger.info(
        "Recycled idle managed SSH worker(s) environment=%s containers=%s so the "
        "planner can re-evaluate full host capacity.",
        host.environment_id,
        removed_workers,
    )
    refreshed_host = _reprobe_reclaimed_ssh_host(host, settings)
    ssh_hosts_by_id[host.environment_id] = refreshed_host
    refreshed_environments = [
        (
            refreshed_host.scheduling_state()
            if environment.environment_id == host.environment_id
            else environment
        )
        for environment in environments
    ]
    return scheduler.choose(refreshed_environments, requirements)


def _plan_component_execution_assignments(
    *,
    components: list[RemoteComponentPlan],
    prompt: Mapping[str, Any],
    workflow: Mapping[str, Any] | None,
    settings: ModalSyncSettings,
    status_callback: SetupStatusCallback | None = None,
    resolved_llm_profiles: Mapping[str, Any] | None = None,
) -> dict[str, ExecutionAssignment]:
    """Assign components across Modal, SSH Docker, and workflow-declared Vast pools."""
    preferences = WorkflowExecutionPreferences.from_workflow(workflow)
    active_llm_profiles = (
        dict(resolved_llm_profiles)
        if resolved_llm_profiles is not None
        else _resolve_prompt_llm_profiles(prompt, settings)
    )
    if preferences.policy is ExecutionPolicy.MODAL:
        incompatible_component_ids = [
            component.representative_node_id
            for component in components
            if _component_required_provider(
                component,
                prompt,
                active_llm_profiles,
            )
            is ExecutionProvider.SSH_DOCKER
        ]
        if incompatible_component_ids:
            raise ModalPromptValidationError(
                "Modal-only execution cannot run SSH-only component(s) "
                f"{incompatible_component_ids}. Select Automatic or Self-hosted "
                "execution for the workflow."
            )
        modal_state = _modal_environment_state(settings)
        return {
            component.representative_node_id: ExecutionAssignment(
                environment_id=modal_state.environment_id,
                provider=ExecutionProvider.MODAL,
                predicted_cost_usd=None,
                predicted_completion_seconds=0.0,
                reasons=("workflow policy requires Modal",),
            )
            for component in components
        }

    try:
        vast_profiles = extract_vast_profiles(prompt)
    except ValueError as exc:
        raise ModalPromptValidationError(str(exc)) from exc
    vast_service: VastService | None = None
    if preferences.policy in {ExecutionPolicy.VAST, ExecutionPolicy.AUTOMATIC}:
        if preferences.policy is ExecutionPolicy.VAST and not vast_profiles:
            raise ModalPromptValidationError(
                "Vast.ai-only execution requires at least one disconnected "
                "Vast.ai Lease Configuration node in the workflow."
            )
        if vast_profiles:
            try:
                vast_service = VastService.from_environment(
                    settings,
                    repo_root=Path(__file__).resolve().parent,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                if preferences.policy is ExecutionPolicy.VAST:
                    raise ModalPromptValidationError(str(exc)) from exc
                logger.warning("Skipping Vast.ai automatic placement: %s", exc)

    ssh_hosts = (
        _schedulable_ssh_hosts(settings)
        if preferences.policy in {ExecutionPolicy.SELF_HOSTED, ExecutionPolicy.AUTOMATIC}
        else ()
    )
    ssh_hosts_by_id = {host.environment_id: host for host in ssh_hosts}
    modal_state = (
        _modal_environment_state(settings)
        if preferences.policy is ExecutionPolicy.AUTOMATIC
        else None
    )
    if not ssh_hosts and modal_state is None and vast_service is None:
        raise ModalPromptValidationError(
            "This workflow requests remote execution, but no compatible provider is configured."
        )

    scheduler = CostAwareEnvironmentScheduler()
    history = _execution_history(settings)
    component_signatures: dict[str, str] = {}
    component_memory_estimates: dict[str, ComponentMemoryEstimate] = {}
    component_required_providers: dict[str, ExecutionProvider | None] = {}
    for component in components:
        component_id = component.representative_node_id
        component_signatures[component_id] = _component_execution_signature(
            component,
            prompt,
        )
        memory_estimate = _component_memory_estimate(
            component,
            prompt,
            preferences,
            settings,
            active_llm_profiles,
        )
        component_memory_estimates[component_id] = memory_estimate
        component_required_providers[component_id] = _component_required_provider(
            component,
            prompt,
            active_llm_profiles,
        )
        if memory_estimate.model_asset_count:
            logger.info(
                "Estimated remote component=%s memory floor vram_gib=%.2f ram_gib=%.2f "
                "from model_assets=%d largest_model_gib=%.2f.",
                component_id,
                memory_estimate.minimum_vram_bytes / 1024**3,
                memory_estimate.minimum_ram_bytes / 1024**3,
                memory_estimate.model_asset_count,
                memory_estimate.largest_model_bytes / 1024**3,
            )
    if vast_service is not None:
        try:
            vast_service.prefetch_offers_sync(
                vast_profiles,
                tuple(
                    VastSearchRequirements(
                        minimum_vram_bytes=memory_estimate.minimum_vram_bytes,
                        minimum_ram_bytes=memory_estimate.minimum_ram_bytes,
                    )
                    for memory_estimate in component_memory_estimates.values()
                ),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if preferences.policy is ExecutionPolicy.VAST:
                raise ModalPromptValidationError(str(exc)) from exc
            logger.warning(
                "Unable to prefetch Vast.ai marketplace offers: %s",
                exc,
            )
    assignments: dict[str, ExecutionAssignment] = {}
    for component in components:
        component_id = component.representative_node_id
        environments = [
            host.scheduling_state() for host in ssh_hosts_by_id.values()
        ]
        if modal_state is not None:
            environments.append(modal_state)
        component_signature = component_signatures[component_id]
        memory_estimate = component_memory_estimates[component_id]
        vast_quote: VastProfileQuote | None = None
        if vast_service is not None:
            try:
                vast_quote = vast_service.quote_best_profile_sync(
                    vast_profiles,
                    minimum_vram_bytes=memory_estimate.minimum_vram_bytes,
                    minimum_ram_bytes=memory_estimate.minimum_ram_bytes,
                    predicted_execution_seconds=60.0,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                if preferences.policy is ExecutionPolicy.VAST:
                    raise ModalPromptValidationError(str(exc)) from exc
                logger.warning(
                    "No Vast.ai automatic candidate for component=%s: %s",
                    component.representative_node_id,
                    exc,
                )
            else:
                environments.append(vast_service.scheduling_state(vast_quote))
        environment_ids = [
            environment.environment_id for environment in environments
        ]
        historical_estimates = (
            history.estimates(component_signature, environment_ids)
            if history is not None
            else {}
        )
        component_required_provider = component_required_providers[component_id]
        if preferences.policy is ExecutionPolicy.VAST:
            if component_required_provider is ExecutionProvider.SSH_DOCKER:
                raise ModalPromptValidationError(
                    "Vast.ai-only execution cannot run an SSH-only component. "
                    "Select Automatic or Self-hosted execution for this workflow."
                )
            component_required_provider = ExecutionProvider.VAST
        requirements = ComponentResourceRequirements(
            minimum_vram_bytes=memory_estimate.minimum_vram_bytes,
            minimum_ram_bytes=memory_estimate.minimum_ram_bytes,
            gpu_required=True,
            architecture="x86_64",
            estimated_execution_seconds=60.0,
            estimated_execution_seconds_by_environment={
                environment_id: estimate.execution_seconds
                for environment_id, estimate in historical_estimates.items()
            },
            preferred_environment_ids=preferences.preferred_environment_ids,
            required_provider=component_required_provider,
        )
        try:
            assignment = _choose_with_idle_ssh_worker_reclaim(
                scheduler=scheduler,
                environments=environments,
                requirements=requirements,
                ssh_hosts_by_id=ssh_hosts_by_id,
                settings=settings,
            )
        except NoCompatibleExecutionEnvironmentError as exc:
            raise ModalPromptValidationError(str(exc)) from exc
        if assignment.provider is ExecutionProvider.VAST:
            if vast_service is None or vast_quote is None:
                raise ModalPromptValidationError(
                    "Vast.ai was selected without a current marketplace quote."
                )
            try:
                if status_callback is None:
                    lease = vast_service.acquire_sync(vast_quote)
                else:
                    lease = vast_service.acquire_sync(
                        vast_quote,
                        status_callback=lambda message: status_callback(
                            message,
                            None,
                            None,
                        ),
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                raise ModalPromptValidationError(
                    f"Unable to acquire Vast.ai capacity: {exc}"
                ) from exc
            assignment = replace(
                assignment,
                environment_id=lease.environment_id,
                predicted_cost_usd=vast_quote.predicted_incremental_cost_usd,
                reasons=assignment.reasons
                + (
                    f"Vast profile {vast_quote.profile.profile_name}",
                    f"idle retention {lease.idle_retention_seconds / 3600:.1f}h",
                ),
            )
        assignments[component.representative_node_id] = assignment
        logger.info(
            "Assigned remote component=%s provider=%s environment=%s predicted_cost_usd=%s reasons=%s.",
            component.representative_node_id,
            assignment.provider.value,
            assignment.environment_id,
            assignment.predicted_cost_usd,
            assignment.reasons,
        )
    return assignments


def _plan_component_execution(
    *,
    components: list[RemoteComponentPlan],
    prompt: Mapping[str, Any],
    workflow: Mapping[str, Any] | None,
    settings: ModalSyncSettings,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    plan_callback: ExecutionPlanStatusCallback | None = None,
    occupied_environment_ids: frozenset[str] = frozenset(),
    cancellation_check: Callable[[], bool] | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
) -> ComponentExecutionPlan:
    """Plan through connected configurations or synthesize the legacy behavior."""
    try:
        configuration_set = compile_remote_configuration_set(prompt)
    except (TypeError, ValueError) as exc:
        raise ModalPromptValidationError(str(exc)) from exc
    resolved_llm_profiles = _resolve_prompt_llm_profiles(prompt, settings)
    if configuration_set is None:
        return ComponentExecutionPlan(
            assignments=_plan_component_execution_assignments(
                components=components,
                prompt=prompt,
                workflow=workflow,
                settings=settings,
                status_callback=status_callback,
                resolved_llm_profiles=resolved_llm_profiles,
            ),
            resolved_llm_profiles=resolved_llm_profiles,
        )
    return _plan_configured_component_execution(
        components=components,
        prompt=prompt,
        workflow=workflow,
        settings=settings,
        configuration_set=configuration_set,
        status_callback=status_callback,
        environment_status_callback=environment_status_callback,
        plan_callback=plan_callback,
        occupied_environment_ids=occupied_environment_ids,
        resolved_llm_profiles=resolved_llm_profiles,
        cancellation_check=cancellation_check,
        mapped_component_ids=mapped_component_ids,
        mapped_item_counts=mapped_item_counts,
    )


def _plan_configured_component_execution(
    *,
    components: list[RemoteComponentPlan],
    prompt: Mapping[str, Any],
    workflow: Mapping[str, Any] | None,
    settings: ModalSyncSettings,
    configuration_set: RemoteConfigurationSet,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    plan_callback: ExecutionPlanStatusCallback | None = None,
    occupied_environment_ids: frozenset[str] = frozenset(),
    resolved_llm_profiles: Mapping[str, Any] | None = None,
    cancellation_check: Callable[[], bool] | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
) -> ComponentExecutionPlan:
    """Resolve and prepare a capacity-aware plan from connected configurations."""
    configurations_by_id = {
        configuration.configuration_id: configuration
        for configuration in configuration_set.capacity_configurations
    }
    ssh_hosts_by_id = _probe_configured_ssh_hosts(configuration_set)
    vast_service, vast_unavailable_reason = _configured_vast_service(
        configuration_set,
        settings,
    )
    colab_service, colab_unavailable_reason = configured_colab_service(
        configuration_set,
        settings,
    )
    requirements_by_component = _configured_component_requirements(
        components=components,
        prompt=prompt,
        workflow=workflow,
        settings=settings,
        resolved_llm_profiles=resolved_llm_profiles,
    )
    _prefetch_configured_vast_offers(
        configuration_set=configuration_set,
        requirements_by_component=requirements_by_component,
        vast_service=vast_service,
    )
    environments_by_component, vast_quotes = _configured_candidate_environments(
        configuration_set=configuration_set,
        requirements_by_component=requirements_by_component,
        settings=settings,
        ssh_hosts_by_id=ssh_hosts_by_id,
        vast_service=vast_service,
        vast_unavailable_reason=vast_unavailable_reason,
        occupied_environment_ids=occupied_environment_ids,
        colab_service=colab_service,
        colab_unavailable_reason=colab_unavailable_reason,
    )
    if _reclaim_idle_configured_ssh_capacity(
        configuration_set=configuration_set,
        requirements_by_component=requirements_by_component,
        ssh_hosts_by_id=ssh_hosts_by_id,
        occupied_environment_ids=occupied_environment_ids,
    ):
        environments_by_component, vast_quotes = _configured_candidate_environments(
            configuration_set=configuration_set,
            requirements_by_component=requirements_by_component,
            settings=settings,
            ssh_hosts_by_id=ssh_hosts_by_id,
            vast_service=vast_service,
            vast_unavailable_reason=vast_unavailable_reason,
            occupied_environment_ids=occupied_environment_ids,
            colab_service=colab_service,
            colab_unavailable_reason=colab_unavailable_reason,
        )
    _apply_historical_execution_estimates(
        components=components,
        environments_by_component=environments_by_component,
        requirements_by_component=requirements_by_component,
        prompt=prompt,
        settings=settings,
    )
    execution_stages = _component_execution_stages(
        dict(prompt),
        {
            component.representative_node_id: set(component.node_ids)
            for component in components
        },
    )
    try:
        assignments = CostAwareEnvironmentScheduler().plan(
            execution_stages=execution_stages,
            environments_by_component=environments_by_component,
            requirements_by_component=requirements_by_component,
        )
    except NoCompatibleExecutionEnvironmentError as exc:
        raise ModalPromptValidationError(str(exc)) from exc

    for component_id, assignment in tuple(assignments.items()):
        if assignment.environment_id not in occupied_environment_ids:
            continue
        assignments[component_id] = replace(
            assignment,
            reasons=assignment.reasons
            + ("capacity available after the earlier workflow completes",),
        )

    safe_configurations = _safe_remote_configuration_payload(configuration_set)
    if plan_callback is not None:
        plan_callback(
            _planned_execution_assignments_payload(
                assignments,
                components,
                configurations_by_id=configurations_by_id,
                ssh_hosts_by_id=ssh_hosts_by_id,
                vast_quotes=vast_quotes,
            ),
            safe_configurations,
        )

    effective_mapped_ids = set(mapped_component_ids) | {
        component.representative_node_id
        for component in components
        if component.mapped_boundary_input_name
        or component.mapped_boundary_inputs
        or component.mapped_node_ids
    }
    planned_lane_assignments = _plan_mapped_component_lane_assignments(
        assignments=assignments,
        configurations_by_id=configurations_by_id,
        environments_by_component=environments_by_component,
        requirements_by_component=requirements_by_component,
        mapped_component_ids=effective_mapped_ids,
        mapped_item_counts=mapped_item_counts,
    )
    mapped_lane_environment_ids: dict[str, tuple[str, ...]] = {}
    vast_leases_by_slot: dict[tuple[str, int], Any] = {}
    colab_leases_by_slot: dict[tuple[str, int], Any] = {}
    all_planned_assignments = list(assignments.values()) + [
        lane_assignment
        for lane_assignments in planned_lane_assignments.values()
        for lane_assignment in lane_assignments
    ]
    has_vast = any(
        assignment.provider is ExecutionProvider.VAST
        for assignment in all_planned_assignments
    )
    has_colab = any(
        assignment.provider is ExecutionProvider.COLAB
        for assignment in all_planned_assignments
    )
    deferred_environment_acquirers: dict[str, Any] = {}
    deferred_colab_slot_env_ids: dict[tuple[str, int], str] = {}
    defer_colab_capacity = has_colab and (
        len(
            {
                (assignment.provider, assignment.configuration_id, assignment.capacity_slot_index)
                for assignment in all_planned_assignments
            }
        )
        > 1
    )
    if defer_colab_capacity:
        vast_leases = _prepare_selected_vast_capacity(
            assignments=assignments,
            configuration_set=configuration_set,
            requirements_by_component=requirements_by_component,
            vast_quotes=vast_quotes,
            vast_service=vast_service,
            status_callback=status_callback,
            environment_status_callback=environment_status_callback,
            mapped_component_ids=effective_mapped_ids,
            mapped_item_counts=mapped_item_counts,
            mapped_lane_environment_ids=mapped_lane_environment_ids,
            planned_lane_assignments=planned_lane_assignments,
            acquired_leases_by_slot=vast_leases_by_slot,
        )
        colab_leases = {}
        deferred_colab_acquirers, deferred_colab_slot_env_ids = (
            build_deferred_colab_slot_acquirers(
                assignments=assignments,
                configuration_set=configuration_set,
                colab_service=colab_service,
                status_callback=status_callback,
                environment_status_callback=environment_status_callback,
                cancellation_check=cancellation_check,
                mapped_component_ids=effective_mapped_ids,
                mapped_item_counts=mapped_item_counts,
                mapped_lane_environment_ids=mapped_lane_environment_ids,
                planned_lane_assignments=planned_lane_assignments,
            )
        )
        deferred_environment_acquirers.update(deferred_colab_acquirers)
    elif has_vast and has_colab:
        vast_lane_map: dict[str, tuple[str, ...]] = {}
        colab_lane_map: dict[str, tuple[str, ...]] = {}
        with ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="comfy-provider-capacity",
        ) as executor:
            vast_future = executor.submit(
                _prepare_selected_vast_capacity,
                assignments=assignments,
                configuration_set=configuration_set,
                requirements_by_component=requirements_by_component,
                vast_quotes=vast_quotes,
                vast_service=vast_service,
                status_callback=status_callback,
                environment_status_callback=environment_status_callback,
                mapped_component_ids=effective_mapped_ids,
                mapped_item_counts=mapped_item_counts,
                mapped_lane_environment_ids=vast_lane_map,
                planned_lane_assignments=planned_lane_assignments,
                acquired_leases_by_slot=vast_leases_by_slot,
            )
            colab_future = executor.submit(
                prepare_selected_colab_capacity,
                assignments=assignments,
                configuration_set=configuration_set,
                colab_service=colab_service,
                status_callback=status_callback,
                environment_status_callback=environment_status_callback,
                cancellation_check=cancellation_check,
                mapped_component_ids=effective_mapped_ids,
                mapped_item_counts=mapped_item_counts,
                mapped_lane_environment_ids=colab_lane_map,
                planned_lane_assignments=planned_lane_assignments,
                acquired_leases_by_slot=colab_leases_by_slot,
            )
            vast_leases = vast_future.result()
            colab_leases = colab_future.result()
        mapped_lane_environment_ids.update(vast_lane_map)
        mapped_lane_environment_ids.update(colab_lane_map)
    else:
        vast_leases = _prepare_selected_vast_capacity(
            assignments=assignments,
            configuration_set=configuration_set,
            requirements_by_component=requirements_by_component,
            vast_quotes=vast_quotes,
            vast_service=vast_service,
            status_callback=status_callback,
            environment_status_callback=environment_status_callback,
            mapped_component_ids=effective_mapped_ids,
            mapped_item_counts=mapped_item_counts,
            mapped_lane_environment_ids=mapped_lane_environment_ids,
            planned_lane_assignments=planned_lane_assignments,
            acquired_leases_by_slot=vast_leases_by_slot,
        )
        colab_leases = prepare_selected_colab_capacity(
            assignments=assignments,
            configuration_set=configuration_set,
            colab_service=colab_service,
            status_callback=status_callback,
            environment_status_callback=environment_status_callback,
            cancellation_check=cancellation_check,
            mapped_component_ids=effective_mapped_ids,
            mapped_item_counts=mapped_item_counts,
            mapped_lane_environment_ids=mapped_lane_environment_ids,
            planned_lane_assignments=planned_lane_assignments,
            acquired_leases_by_slot=colab_leases_by_slot,
        )
    mapped_lane_assignments = _resolve_mapped_lane_assignments(
        assignments=assignments,
        planned_lane_assignments=planned_lane_assignments,
        mapped_lane_environment_ids=mapped_lane_environment_ids,
        vast_leases_by_slot=vast_leases_by_slot,
        colab_leases_by_slot=colab_leases_by_slot,
        deferred_colab_slot_env_ids=deferred_colab_slot_env_ids,
    )
    if plan_callback is not None and (vast_leases or colab_leases):
        plan_callback(
            _planned_execution_assignments_payload(
                assignments,
                components,
                configurations_by_id=configurations_by_id,
                ssh_hosts_by_id=ssh_hosts_by_id,
                vast_quotes=vast_quotes,
                vast_leases_by_environment=vast_leases,
                colab_leases_by_environment=colab_leases,
            ),
            safe_configurations,
        )
    return ComponentExecutionPlan(
        assignments=assignments,
        configuration_set=configuration_set,
        configurations_by_id=configurations_by_id,
        safe_configurations=safe_configurations,
        ssh_hosts_by_id=ssh_hosts_by_id,
        vast_service=vast_service,
        vast_leases_by_environment=vast_leases,
        colab_service=colab_service,
        colab_leases_by_environment=colab_leases,
        mapped_lane_environment_ids_by_component=mapped_lane_environment_ids,
        mapped_lane_assignments_by_component=mapped_lane_assignments,
        deferred_environment_acquirers=deferred_environment_acquirers,
        resolved_llm_profiles=dict(resolved_llm_profiles or {}),
    )


def _lane_count_for_configuration(configuration: RemoteConfiguration) -> int:
    """Return how many mapped worker lanes one remote configuration contributes."""
    if isinstance(configuration, SshRemoteConfiguration):
        return 1
    return max(1, configuration.capacity_limit)


def _plan_mapped_component_lane_assignments(
    *,
    assignments: Mapping[str, ExecutionAssignment],
    configurations_by_id: Mapping[str, RemoteConfiguration],
    environments_by_component: Mapping[str, Sequence[EnvironmentSchedulingState]],
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    mapped_component_ids: set[str] | frozenset[str],
    mapped_item_counts: Mapping[str, int] | None = None,
) -> dict[str, list[ExecutionAssignment]]:
    """Expand mapped components across all compatible remote configurations."""
    scheduler = CostAwareEnvironmentScheduler()
    planned: dict[str, list[ExecutionAssignment]] = {}
    for component_id in sorted(mapped_component_ids):
        primary = assignments.get(component_id)
        requirements = requirements_by_component.get(component_id)
        if primary is None or requirements is None:
            continue
        compatible = scheduler.compatible_environments(
            environments_by_component.get(component_id, ()),
            requirements,
        )
        ordered_entries: list[tuple[EnvironmentSchedulingState, RemoteConfiguration]] = []
        seen_config_ids: set[str] = set()
        for env in compatible:
            config_id = env.configuration_id
            if config_id is None or config_id in seen_config_ids:
                continue
            configuration = configurations_by_id.get(config_id)
            if configuration is None:
                continue
            if config_id == primary.configuration_id:
                ordered_entries.insert(0, (env, configuration))
            else:
                ordered_entries.append((env, configuration))
            seen_config_ids.add(config_id)
        if len(ordered_entries) < 2:
            continue
        max_lanes: int | None = None
        if mapped_item_counts is not None:
            known_items = mapped_item_counts.get(component_id)
            if known_items is not None and known_items > 0:
                max_lanes = known_items
        if max_lanes == 1:
            continue
        lanes: list[ExecutionAssignment] = []
        for env, configuration in ordered_entries:
            for slot_index in range(_lane_count_for_configuration(configuration)):
                if max_lanes is not None and len(lanes) >= max_lanes:
                    break
                if (
                    configuration.configuration_id == primary.configuration_id
                    and slot_index == primary.capacity_slot_index
                ):
                    lanes.append(primary)
                else:
                    lanes.append(
                        ExecutionAssignment(
                            environment_id=env.environment_id,
                            provider=env.provider,
                            predicted_cost_usd=primary.predicted_cost_usd,
                            predicted_completion_seconds=primary.predicted_completion_seconds,
                            configuration_id=configuration.configuration_id,
                            capacity_slot_index=slot_index,
                            reasons=primary.reasons,
                        )
                    )
            if max_lanes is not None and len(lanes) >= max_lanes:
                break
        if len(lanes) > 1:
            planned[component_id] = lanes
            logger.info(
                "Distributing mapped component=%s across %d remote configuration(s) "
                "(%d lane(s)): %s.",
                component_id,
                len({lane.configuration_id for lane in lanes}),
                len(lanes),
                [
                    f"{lane.provider.value}:{lane.configuration_id}[{lane.capacity_slot_index}]"
                    for lane in lanes
                ],
            )
    return planned


def _resolve_mapped_lane_assignments(
    *,
    assignments: Mapping[str, ExecutionAssignment],
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]],
    mapped_lane_environment_ids: dict[str, tuple[str, ...]],
    vast_leases_by_slot: Mapping[tuple[str, int], Any],
    colab_leases_by_slot: Mapping[tuple[str, int], Any],
    deferred_colab_slot_env_ids: Mapping[tuple[str, int], str] = (),  # type: ignore[assignment]
) -> dict[str, tuple[ExecutionAssignment, ...]]:
    """Bind acquired Vast/Colab leases into multi-configuration lane assignments."""
    deferred_map = dict(deferred_colab_slot_env_ids) if deferred_colab_slot_env_ids else {}
    resolved: dict[str, tuple[ExecutionAssignment, ...]] = {}
    for component_id, planned_lanes in planned_lane_assignments.items():
        concrete_lanes: list[ExecutionAssignment] = []
        for lane in planned_lanes:
            if lane.provider is ExecutionProvider.VAST and lane.configuration_id:
                lease = vast_leases_by_slot.get(
                    (lane.configuration_id, lane.capacity_slot_index)
                )
                if lease is None:
                    continue
                concrete_lanes.append(replace(lane, environment_id=lease.environment_id))
            elif lane.provider is ExecutionProvider.COLAB and lane.configuration_id:
                slot_key = (lane.configuration_id, lane.capacity_slot_index)
                lease = colab_leases_by_slot.get(slot_key)
                if lease is not None:
                    concrete_lanes.append(replace(lane, environment_id=lease.environment_id))
                elif slot_key in deferred_map:
                    concrete_lanes.append(replace(lane, environment_id=deferred_map[slot_key]))
                else:
                    logger.warning(
                        "Dropping unallocated Colab lane configuration=%s slot=%d "
                        "for mapped component=%s.",
                        lane.configuration_id,
                        lane.capacity_slot_index,
                        component_id,
                    )
                    continue
            else:
                concrete_lanes.append(lane)
        if len(concrete_lanes) > 1:
            resolved[component_id] = tuple(concrete_lanes)
            mapped_lane_environment_ids[component_id] = tuple(
                lane.environment_id for lane in concrete_lanes
            )
    for component_id, env_ids in mapped_lane_environment_ids.items():
        if component_id in resolved or len(env_ids) <= 1:
            continue
        primary = assignments[component_id]
        resolved[component_id] = tuple(
            replace(primary, environment_id=env_id, capacity_slot_index=index)
            for index, env_id in enumerate(env_ids)
        )
    return resolved


def _probe_configured_ssh_hosts(
    configuration_set: RemoteConfigurationSet,
) -> dict[str, SshHostConfig]:
    """Probe all workflow-declared SSH hosts concurrently."""
    ssh_configurations = [
        configuration
        for configuration in configuration_set.configurations
        if isinstance(configuration, SshRemoteConfiguration)
    ]
    if not ssh_configurations:
        return {}
    from .remote_fixtures import fixture_ssh_host_for_configuration, use_remote_fixtures

    if use_remote_fixtures():
        return {
            configuration.configuration_id: fixture_ssh_host_for_configuration(configuration)
            for configuration in ssh_configurations
        }
    with ThreadPoolExecutor(max_workers=min(8, len(ssh_configurations))) as executor:
        probed_hosts = {
            configuration.configuration_id: future.result()
            for configuration, future in (
                (
                    configuration,
                    executor.submit(
                        _probe_workflow_ssh_configuration,
                        configuration,
                    ),
                )
                for configuration in ssh_configurations
            )
        }
    return probed_hosts


def _configured_vast_service(
    configuration_set: RemoteConfigurationSet,
    settings: ModalSyncSettings,
) -> tuple[VastService | None, str | None]:
    """Construct one Vast service only when the connected graph requests it."""
    vast_configured = any(
        isinstance(configuration, VastRemoteConfiguration)
        for configuration in configuration_set.capacity_configurations
    )
    if not vast_configured:
        return None, None
    try:
        return (
            VastService.from_environment(
                settings,
                repo_root=Path(__file__).resolve().parent,
            ),
            None,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        has_fallback_provider = any(
            not isinstance(configuration, VastRemoteConfiguration)
            for configuration in configuration_set.capacity_configurations
        )
        if not has_fallback_provider:
            raise ModalPromptValidationError(str(exc)) from exc
        logger.warning(
            "Skipping unavailable workflow Vast.ai capacity because another "
            "configured provider can be planned: %s",
            exc,
        )
        return None, str(exc)


def _configured_component_requirements(
    *,
    components: list[RemoteComponentPlan],
    prompt: Mapping[str, Any],
    workflow: Mapping[str, Any] | None,
    settings: ModalSyncSettings,
    resolved_llm_profiles: Mapping[str, Any] | None = None,
) -> dict[str, ComponentResourceRequirements]:
    """Build provider-neutral requirements for every remote component."""
    preferences = WorkflowExecutionPreferences.from_workflow(workflow)
    active_llm_profiles = (
        dict(resolved_llm_profiles)
        if resolved_llm_profiles is not None
        else _resolve_prompt_llm_profiles(prompt, settings)
    )
    requirements: dict[str, ComponentResourceRequirements] = {}
    for component in components:
        memory_estimate = _component_memory_estimate(
            component,
            prompt,
            preferences,
            settings,
            active_llm_profiles,
        )
        component_id = component.representative_node_id
        requirements[component_id] = ComponentResourceRequirements(
            minimum_vram_bytes=memory_estimate.minimum_vram_bytes,
            minimum_ram_bytes=memory_estimate.minimum_ram_bytes,
            gpu_required=True,
            architecture="x86_64",
            estimated_execution_seconds=60.0,
            preferred_environment_ids=preferences.preferred_environment_ids,
            required_provider=_component_required_provider(
                component,
                prompt,
                active_llm_profiles,
            ),
        )
    return requirements


def _configured_candidate_environments(
    *,
    configuration_set: RemoteConfigurationSet,
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    settings: ModalSyncSettings,
    ssh_hosts_by_id: Mapping[str, SshHostConfig],
    vast_service: VastService | None,
    vast_unavailable_reason: str | None,
    occupied_environment_ids: frozenset[str] = frozenset(),
    colab_service: Any | None = None,
    colab_unavailable_reason: str | None = None,
) -> tuple[
    dict[str, list[EnvironmentSchedulingState]],
    dict[tuple[str, str], VastProfileQuote],
]:
    """Resolve candidate pool states for every component without acquiring capacity."""
    candidates: dict[str, list[EnvironmentSchedulingState]] = {
        component_id: [] for component_id in requirements_by_component
    }
    vast_quotes: dict[tuple[str, str], VastProfileQuote] = {}
    for component_id, requirements in requirements_by_component.items():
        for configuration in configuration_set.capacity_configurations:
            if isinstance(configuration, ColabRemoteConfiguration):
                candidates[component_id].append(
                    colab_candidate_environment(
                        configuration,
                        colab_service=colab_service,
                        unavailable_reason=colab_unavailable_reason,
                    )
                )
                continue
            state, quote = _configured_candidate_environment(
                configuration=configuration,
                requirements=requirements,
                settings=settings,
                ssh_hosts_by_id=ssh_hosts_by_id,
                vast_service=vast_service,
                vast_unavailable_reason=vast_unavailable_reason,
                occupied_environment_ids=occupied_environment_ids,
            )
            if state is not None:
                candidates[component_id].append(state)
            if quote is not None:
                vast_quotes[(component_id, configuration.configuration_id)] = quote
    return candidates, vast_quotes


def _reclaim_idle_configured_ssh_capacity(
    *,
    configuration_set: RemoteConfigurationSet,
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    ssh_hosts_by_id: dict[str, SshHostConfig],
    occupied_environment_ids: frozenset[str],
) -> bool:
    """Recycle idle configured workers when only their cached memory blocks work."""
    scheduler = CostAwareEnvironmentScheduler()
    reclaimed = False
    for configuration in configuration_set.capacity_configurations:
        if not isinstance(configuration, SshRemoteConfiguration):
            continue
        host = ssh_hosts_by_id[configuration.configuration_id]
        if host.environment_id in occupied_environment_ids:
            continue
        state = replace(
            host.scheduling_state(),
            configuration_id=configuration.configuration_id,
            display_name=configuration.display_name,
        )
        optimistic_state = _maximum_capacity_state(state)
        reclaimable = any(
            _optional_scheduler_choice(scheduler, [state], requirements)[0] is None
            and _optional_scheduler_choice(
                scheduler,
                [optimistic_state],
                requirements,
            )[0]
            is not None
            for requirements in requirements_by_component.values()
        )
        if not reclaimable:
            continue
        removed_workers = _remove_idle_ssh_workers_for_reclaim(host)
        if not removed_workers:
            continue
        refreshed_host = _probe_workflow_ssh_configuration(configuration)
        ssh_hosts_by_id[configuration.configuration_id] = refreshed_host
        reclaimed = True
        logger.info(
            "Recycled idle workflow-configured SSH worker(s) environment=%s "
            "containers=%s and refreshed available memory.",
            host.environment_id,
            removed_workers,
        )
    return reclaimed


def _prefetch_configured_vast_offers(
    *,
    configuration_set: RemoteConfigurationSet,
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    vast_service: VastService | None,
) -> None:
    """Warm distinct Vast searches in parallel before deterministic planning."""
    if vast_service is None:
        return
    profiles = [
        configuration.profile
        for configuration in configuration_set.configurations
        if isinstance(configuration, VastRemoteConfiguration)
    ]
    prefetch = getattr(vast_service, "prefetch_offers_sync", None)
    if not callable(prefetch):
        return
    try:
        prefetch(
            profiles,
            tuple(
                VastSearchRequirements(
                    minimum_vram_bytes=requirements.minimum_vram_bytes,
                    minimum_ram_bytes=requirements.minimum_ram_bytes,
                )
                for requirements in requirements_by_component.values()
            ),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Unable to prefetch configured Vast.ai marketplace offers: %s",
            exc,
        )


def _configured_candidate_environment(
    *,
    configuration: RemoteConfiguration,
    requirements: ComponentResourceRequirements,
    settings: ModalSyncSettings,
    ssh_hosts_by_id: Mapping[str, SshHostConfig],
    vast_service: VastService | None,
    vast_unavailable_reason: str | None,
    occupied_environment_ids: frozenset[str] = frozenset(),
) -> tuple[EnvironmentSchedulingState | None, VastProfileQuote | None]:
    """Resolve one configuration as a candidate for one component."""
    if isinstance(configuration, ModalRemoteConfiguration):
        return _modal_configuration_environment_state(configuration, settings), None
    if isinstance(configuration, SshRemoteConfiguration):
        host = ssh_hosts_by_id[configuration.configuration_id]
        state = replace(
            host.scheduling_state(),
            configuration_id=configuration.configuration_id,
            display_name=configuration.display_name,
        )
        if state.environment_id in occupied_environment_ids:
            state = _maximum_capacity_state(state)
            logger.info(
                "Planning queued work against reclaimable SSH capacity "
                "environment=%s because an earlier workflow owns that host.",
                state.environment_id,
            )
        return state, None
    if not isinstance(configuration, VastRemoteConfiguration):
        raise TypeError(
            f"Unsupported remote configuration type {type(configuration).__name__}."
        )
    if vast_service is None:
        return EnvironmentSchedulingState(
            environment_id=f"vast:{configuration.configuration_id}",
            provider=ExecutionProvider.VAST,
            enabled=True,
            health=EnvironmentHealth.UNAVAILABLE,
            cost_usd_per_second=None,
            capabilities=None,
            configuration_id=configuration.configuration_id,
            display_name=configuration.display_name,
            unavailable_reason=(
                vast_unavailable_reason
                or "Vast.ai controller is unavailable."
            ),
            maximum_workers=configuration.capacity_limit,
        ), None
    try:
        quote = vast_service.quote_best_profile_sync(
            [configuration.profile],
            minimum_vram_bytes=requirements.minimum_vram_bytes,
            minimum_ram_bytes=requirements.minimum_ram_bytes,
            predicted_execution_seconds=requirements.estimated_execution_seconds,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Vast configuration has no candidate configuration=%s: %s",
            configuration.display_name,
            exc,
        )
        return EnvironmentSchedulingState(
            environment_id=f"vast:{configuration.configuration_id}",
            provider=ExecutionProvider.VAST,
            enabled=True,
            health=EnvironmentHealth.UNAVAILABLE,
            cost_usd_per_second=None,
            capabilities=None,
            configuration_id=configuration.configuration_id,
            display_name=configuration.display_name,
            unavailable_reason=str(exc),
            maximum_workers=configuration.capacity_limit,
        ), None
    state = vast_service.scheduling_state(quote)
    return replace(
        state,
        environment_id=f"vast:{configuration.configuration_id}",
        configuration_id=configuration.configuration_id,
        display_name=configuration.display_name,
        maximum_workers=configuration.capacity_limit,
    ), quote


def _apply_historical_execution_estimates(
    *,
    components: list[RemoteComponentPlan],
    environments_by_component: Mapping[str, list[EnvironmentSchedulingState]],
    requirements_by_component: dict[str, ComponentResourceRequirements],
    prompt: Mapping[str, Any],
    settings: ModalSyncSettings,
) -> None:
    """Add environment-specific historical timing estimates in place."""
    history = _execution_history(settings)
    if history is None:
        return
    for component in components:
        component_id = component.representative_node_id
        environment_ids = [
            environment.environment_id
            for environment in environments_by_component.get(component_id, [])
        ]
        estimates = history.estimates(
            _component_execution_signature(component, prompt),
            environment_ids,
        )
        requirements_by_component[component_id] = replace(
            requirements_by_component[component_id],
            estimated_execution_seconds_by_environment={
                environment_id: estimate.execution_seconds
                for environment_id, estimate in estimates.items()
            },
        )


def _selected_vast_slots(
    assignments: Mapping[str, ExecutionAssignment],
    *,
    configurations_by_id: Mapping[str, VastRemoteConfiguration],
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]] | None = None,
) -> tuple[dict[tuple[str, int], list[str]], dict[str, list[tuple[str, int]]]]:
    """Group planned Vast components by configuration and capacity slot."""
    selected_slots: dict[tuple[str, int], list[str]] = defaultdict(list)
    component_slots: dict[str, list[tuple[str, int]]] = {}
    for component_id, assignment in assignments.items():
        if planned_lane_assignments and component_id in planned_lane_assignments:
            vast_lanes = [
                lane
                for lane in planned_lane_assignments[component_id]
                if lane.provider is ExecutionProvider.VAST
                and lane.configuration_id is not None
            ]
            if vast_lanes:
                slots_for_component = [
                    (lane.configuration_id, lane.capacity_slot_index)
                    for lane in vast_lanes
                    if lane.configuration_id is not None
                ]
                component_slots[component_id] = slots_for_component
                for slot_key in slots_for_component:
                    selected_slots[slot_key].append(component_id)
            continue
        if assignment.provider is not ExecutionProvider.VAST:
            continue
        if assignment.configuration_id is None:
            raise ModalPromptValidationError(
                "Vast assignment is missing its configuration identity."
            )
        primary_slot = (assignment.configuration_id, assignment.capacity_slot_index)
        slots_for_component = [primary_slot]
        configuration = configurations_by_id.get(assignment.configuration_id)
        if component_id in mapped_component_ids and configuration is not None:
            desired_lanes = max(1, configuration.capacity_limit)
            if mapped_item_counts is not None:
                known_items = mapped_item_counts.get(component_id)
                if known_items is not None and known_items > 0:
                    desired_lanes = min(desired_lanes, known_items)
            for candidate_slot in range(configuration.capacity_limit):
                if len(slots_for_component) >= desired_lanes:
                    break
                slot_key = (assignment.configuration_id, candidate_slot)
                if slot_key not in slots_for_component:
                    slots_for_component.append(slot_key)
            if len(slots_for_component) > 1:
                logger.info(
                    "Expanding mapped Vast.ai component=%s configuration=%s to %d capacity slot(s).",
                    component_id,
                    configuration.display_name,
                    len(slots_for_component),
                )
        component_slots[component_id] = slots_for_component
        for slot_key in slots_for_component:
            selected_slots[slot_key].append(component_id)
    return selected_slots, component_slots


def _prepare_selected_vast_capacity(
    *,
    assignments: dict[str, ExecutionAssignment],
    configuration_set: RemoteConfigurationSet,
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    vast_quotes: Mapping[tuple[str, str], VastProfileQuote],
    vast_service: VastService | None,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
    mapped_lane_environment_ids: dict[str, tuple[str, ...]] | None = None,
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]] | None = None,
    acquired_leases_by_slot: dict[tuple[str, int], Any] | None = None,
) -> dict[str, Any]:
    """Acquire only Vast slots selected by the completed provider-neutral plan."""
    configurations_by_id = {
        configuration.configuration_id: configuration
        for configuration in configuration_set.configurations
        if isinstance(configuration, VastRemoteConfiguration)
    }
    selected_slots, component_slots = _selected_vast_slots(
        assignments,
        configurations_by_id=configurations_by_id,
        mapped_component_ids=mapped_component_ids,
        mapped_item_counts=mapped_item_counts,
        planned_lane_assignments=planned_lane_assignments,
    )
    if not selected_slots:
        return {}
    if vast_service is None:
        raise ModalPromptValidationError(
            "Vast capacity was selected without an initialized Vast service."
        )

    leases_by_environment: dict[str, Any] = {}
    ordered_slots = sorted(selected_slots.items())
    total_slots = len(ordered_slots)
    leases_by_slot: dict[tuple[str, int], Any] = {}

    def acquire_one(
        slot_number: int,
        slot_key: tuple[str, int],
        component_ids: list[str],
    ) -> tuple[Any, VastProfileQuote]:
        """Acquire one Vast capacity slot and emit setup progress."""
        configuration_id, slot_index = slot_key
        configuration = configurations_by_id[configuration_id]
        planned_environment_id = assignments[component_ids[0]].environment_id
        quote = _quote_selected_vast_slot(
            configuration=configuration,
            component_ids=component_ids,
            requirements_by_component=requirements_by_component,
            vast_quotes=vast_quotes,
            vast_service=vast_service,
        )
        try:
            _emit_vast_capacity_status(
                environment_id=planned_environment_id,
                message=f"Acquiring Vast.ai capacity {slot_number} of {total_slots}",
                current=slot_number - 1,
                total=total_slots,
                status_callback=status_callback,
                environment_status_callback=environment_status_callback,
            )
            if status_callback is None and environment_status_callback is None:
                lease = vast_service.acquire_sync(quote, slot=slot_index)
            else:
                lease = vast_service.acquire_sync(
                    quote,
                    slot=slot_index,
                    status_callback=(
                        lambda message, environment_id=planned_environment_id,
                        current=slot_number - 1: _emit_vast_capacity_status(
                            environment_id=environment_id,
                            message=message,
                            current=current,
                            total=total_slots,
                            status_callback=status_callback,
                            environment_status_callback=environment_status_callback,
                        )
                    ),
                )
        except SyncCancelledError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModalPromptValidationError(
                f"Unable to acquire Vast.ai capacity for configuration "
                f"{configuration.display_name!r} slot {slot_index}: {exc}"
            ) from exc
        _emit_vast_capacity_status(
            environment_id=lease.environment_id,
            message=f"Vast.ai capacity {slot_number} of {total_slots} is ready",
            environment_message="Vast.ai worker ready; preparing remote assets next",
            current=slot_number,
            total=total_slots,
            status_callback=status_callback,
            environment_status_callback=environment_status_callback,
        )
        return lease, quote

    if total_slots == 1:
        slot_key, component_ids = ordered_slots[0]
        results_by_slot = {slot_key: acquire_one(1, slot_key, component_ids)}
    else:
        logger.info(
            "Acquiring %d Vast.ai capacity slot(s) concurrently.",
            total_slots,
        )
        with ThreadPoolExecutor(
            max_workers=min(8, total_slots),
            thread_name_prefix="comfy-vast-acquire",
        ) as executor:
            futures = {
                slot_key: executor.submit(
                    acquire_one, slot_number, slot_key, component_ids
                )
                for slot_number, (slot_key, component_ids) in enumerate(
                    ordered_slots,
                    start=1,
                )
            }
            results_by_slot = {
                slot_key: future.result() for slot_key, future in futures.items()
            }

    for (configuration_id, slot_index), component_ids in ordered_slots:
        lease, quote = results_by_slot[(configuration_id, slot_index)]
        leases_by_slot[(configuration_id, slot_index)] = lease
        leases_by_environment[lease.environment_id] = lease
        configuration = configurations_by_id[configuration_id]
        primary_component_ids = [
            component_id
            for component_id in component_ids
            if assignments[component_id].provider is ExecutionProvider.VAST
            and assignments[component_id].configuration_id == configuration_id
            and assignments[component_id].capacity_slot_index == slot_index
        ]
        if primary_component_ids:
            cost_share = quote.predicted_incremental_cost_usd / len(primary_component_ids)
            for component_id in primary_component_ids:
                assignment = assignments[component_id]
                assignments[component_id] = replace(
                    assignment,
                    environment_id=lease.environment_id,
                    predicted_cost_usd=cost_share,
                    reasons=assignment.reasons
                    + (
                        f"Vast profile {configuration.display_name}",
                        f"Vast capacity slot {slot_index}",
                    ),
                )
    if acquired_leases_by_slot is not None:
        acquired_leases_by_slot.update(leases_by_slot)
    if mapped_lane_environment_ids is not None:
        for component_id, slots in component_slots.items():
            if (
                assignments[component_id].provider is ExecutionProvider.VAST
                and len(slots) > 1
            ):
                mapped_lane_environment_ids[component_id] = tuple(
                    leases_by_slot[slot_key].environment_id for slot_key in slots
                )
    return leases_by_environment


def _emit_vast_capacity_status(
    *,
    environment_id: str,
    message: str,
    environment_message: str | None = None,
    current: int,
    total: int,
    status_callback: SetupStatusCallback | None,
    environment_status_callback: EnvironmentSetupStatusCallback | None,
) -> None:
    """Publish one Vast setup update at prompt and environment scopes."""
    if status_callback is not None:
        status_callback(message, current, total)
    if environment_status_callback is not None:
        environment_status_callback(
            environment_id,
            environment_message or message,
            None,
            None,
        )


def _quote_selected_vast_slot(
    *,
    configuration: VastRemoteConfiguration,
    component_ids: list[str],
    requirements_by_component: Mapping[str, ComponentResourceRequirements],
    vast_quotes: Mapping[tuple[str, str], VastProfileQuote],
    vast_service: VastService,
) -> VastProfileQuote:
    """Quote aggregate slot requirements immediately before acquisition."""
    minimum_vram_bytes = max(
        requirements_by_component[component_id].minimum_vram_bytes
        for component_id in component_ids
    )
    minimum_ram_bytes = max(
        requirements_by_component[component_id].minimum_ram_bytes
        for component_id in component_ids
    )
    predicted_execution_seconds = sum(
        requirements_by_component[component_id].estimated_execution_seconds
        for component_id in component_ids
    )
    if len(component_ids) == 1:
        existing_quote = vast_quotes.get(
            (component_ids[0], configuration.configuration_id)
        )
        if existing_quote is not None:
            return existing_quote
    return vast_service.quote_best_profile_sync(
        [configuration.profile],
        minimum_vram_bytes=minimum_vram_bytes,
        minimum_ram_bytes=minimum_ram_bytes,
        predicted_execution_seconds=predicted_execution_seconds,
    )
