"""Queue-time planning and capacity acquisition for Google Colab configurations."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Callable

if __package__:
    from .colab_leases import ColabLeaseRecord
    from .colab_service import ColabService
    from .execution_environments import (
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionAssignment,
        ExecutionProvider,
    )
    from .remote_configurations import ColabRemoteConfiguration, RemoteConfigurationSet
    from .remote_plan_types import ModalPromptValidationError
    from .settings import ModalSyncSettings
    from .sync_engine import SyncCancelledError
else:  # pragma: no cover - flat import inside the Modal container.
    from colab_leases import ColabLeaseRecord
    from colab_service import ColabService
    from execution_environments import (
        EnvironmentHealth,
        EnvironmentSchedulingState,
        ExecutionAssignment,
        ExecutionProvider,
    )
    from remote_configurations import ColabRemoteConfiguration, RemoteConfigurationSet
    from remote_plan_types import ModalPromptValidationError
    from settings import ModalSyncSettings
    from sync_engine import SyncCancelledError

logger = logging.getLogger(__name__)

SetupStatusCallback = Callable[[str, int | None, int | None], None]
EnvironmentSetupStatusCallback = Callable[[str, str, int | None, int | None], None]


def configured_colab_service(
    configuration_set: RemoteConfigurationSet,
    settings: ModalSyncSettings,
) -> tuple[ColabService | None, str | None]:
    """Construct one Colab service only when the connected graph requests it."""
    if not any(
        isinstance(configuration, ColabRemoteConfiguration)
        for configuration in configuration_set.capacity_configurations
    ):
        return None, None
    try:
        return (
            ColabService.from_environment(
                settings,
                repo_root=Path(__file__).resolve().parent,
            ),
            None,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        has_fallback_provider = any(
            not isinstance(configuration, ColabRemoteConfiguration)
            for configuration in configuration_set.capacity_configurations
        )
        if not has_fallback_provider:
            raise ModalPromptValidationError(str(exc)) from exc
        logger.warning(
            "Skipping unavailable workflow Google Colab capacity because another "
            "configured provider can be planned: %s",
            exc,
        )
        return None, str(exc)


def colab_candidate_environment(
    configuration: ColabRemoteConfiguration,
    *,
    colab_service: ColabService | None,
    unavailable_reason: str | None,
) -> EnvironmentSchedulingState:
    """Return one Colab pool as a scheduler candidate without allocating it."""
    if colab_service is None:
        return EnvironmentSchedulingState(
            environment_id=configuration.profile.environment_id,
            provider=ExecutionProvider.COLAB,
            enabled=True,
            health=EnvironmentHealth.UNAVAILABLE,
            cost_usd_per_second=None,
            capabilities=None,
            configuration_id=configuration.configuration_id,
            display_name=configuration.display_name,
            unavailable_reason=unavailable_reason or "Google Colab CLI is unavailable.",
            maximum_workers=configuration.capacity_limit,
        )
    return replace(
        colab_service.scheduling_state(configuration.profile),
        configuration_id=configuration.configuration_id,
        display_name=configuration.display_name,
    )


def prepare_selected_colab_capacity(
    *,
    assignments: dict[str, ExecutionAssignment],
    configuration_set: RemoteConfigurationSet,
    colab_service: ColabService | None,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    cancellation_check: Callable[[], bool] | None = None,
) -> dict[str, ColabLeaseRecord]:
    """Acquire only the Colab slots chosen by the provider-neutral plan."""
    selected_slots = _selected_colab_slots(assignments)
    if not selected_slots:
        return {}
    if colab_service is None:
        raise ModalPromptValidationError(
            "Google Colab capacity was selected without an initialized Colab service."
        )
    configurations_by_id = {
        configuration.configuration_id: configuration
        for configuration in configuration_set.configurations
        if isinstance(configuration, ColabRemoteConfiguration)
    }
    leases_by_environment: dict[str, ColabLeaseRecord] = {}
    ordered_slots = sorted(selected_slots.items())
    for slot_number, ((configuration_id, slot_index), component_ids) in enumerate(
        ordered_slots,
        start=1,
    ):
        configuration = configurations_by_id[configuration_id]
        reporter = _SlotStatusReporter(
            environment_id=assignments[component_ids[0]].environment_id,
            current=slot_number - 1,
            total=len(ordered_slots),
            status_callback=status_callback,
            environment_status_callback=environment_status_callback,
        )
        lease = _acquire_slot(
            colab_service,
            configuration,
            slot_index,
            reporter,
            cancellation_check,
        )
        leases_by_environment[lease.environment_id] = lease
        _bind_assignments_to_lease(assignments, component_ids, lease, configuration)
        reporter.environment_id = lease.environment_id
        reporter.current = slot_number
        reporter("Colab worker ready; preparing remote assets next")
    return leases_by_environment


def _selected_colab_slots(
    assignments: dict[str, ExecutionAssignment],
) -> dict[tuple[str, int], list[str]]:
    """Group planned Colab components by configuration and capacity slot."""
    selected: dict[tuple[str, int], list[str]] = defaultdict(list)
    for component_id, assignment in assignments.items():
        if assignment.provider is not ExecutionProvider.COLAB:
            continue
        if assignment.configuration_id is None:
            raise ModalPromptValidationError(
                "Google Colab assignment is missing its configuration identity."
            )
        selected[(assignment.configuration_id, assignment.capacity_slot_index)].append(
            component_id
        )
    return selected


class _SlotStatusReporter:
    """Publish one slot's setup progress at prompt and environment scopes."""

    def __init__(
        self,
        *,
        environment_id: str,
        current: int,
        total: int,
        status_callback: SetupStatusCallback | None,
        environment_status_callback: EnvironmentSetupStatusCallback | None,
    ) -> None:
        """Remember the slot's planned identity and the destination callbacks."""
        self.environment_id = environment_id
        self.current = current
        self.total = total
        self.status_callback = status_callback
        self.environment_status_callback = environment_status_callback

    def __call__(self, message: str) -> None:
        """Forward one status message to both callbacks when present."""
        if self.status_callback is not None:
            self.status_callback(message, self.current, self.total)
        if self.environment_status_callback is not None:
            self.environment_status_callback(self.environment_id, message, None, None)


def _acquire_slot(
    colab_service: ColabService,
    configuration: ColabRemoteConfiguration,
    slot_index: int,
    reporter: _SlotStatusReporter,
    cancellation_check: Callable[[], bool] | None,
) -> ColabLeaseRecord:
    """Acquire one runtime and translate provider failures for the queue handler."""
    try:
        return colab_service.acquire_sync(
            configuration.profile,
            slot=slot_index,
            status_callback=reporter,
            cancellation_check=cancellation_check,
        )
    except SyncCancelledError:
        raise
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        raise ModalPromptValidationError(
            f"Unable to acquire Google Colab capacity for configuration "
            f"{configuration.display_name!r} slot {slot_index}: {exc}"
        ) from exc


def _bind_assignments_to_lease(
    assignments: dict[str, ExecutionAssignment],
    component_ids: list[str],
    lease: ColabLeaseRecord,
    configuration: ColabRemoteConfiguration,
) -> None:
    """Point every component of one slot at its concrete runtime."""
    for component_id in component_ids:
        assignment = assignments[component_id]
        assignments[component_id] = replace(
            assignment,
            environment_id=lease.environment_id,
            reasons=assignment.reasons
            + (
                f"Colab profile {configuration.display_name}",
                f"Colab capacity slot {lease.slot}",
            ),
        )


__all__ = [
    "colab_candidate_environment",
    "configured_colab_service",
    "prepare_selected_colab_capacity",
]
