"""Queue-time planning and capacity acquisition for Google Colab configurations."""

from __future__ import annotations

import logging
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Callable, Mapping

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
    from .remote_fixtures import FixtureColabService, use_remote_fixtures

    if use_remote_fixtures():
        return FixtureColabService(), None  # type: ignore[return-value]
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


def planned_colab_slot_environment_id(
    configuration_id: str,
    slot_index: int,
) -> str:
    """Return a deterministic placeholder environment ID for a deferred Colab slot."""
    return f"colab:{configuration_id}:slot-{slot_index}"


def build_deferred_colab_slot_acquirers(
    *,
    assignments: dict[str, ExecutionAssignment],
    configuration_set: RemoteConfigurationSet,
    colab_service: ColabService | None,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    cancellation_check: Callable[[], bool] | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
    mapped_lane_environment_ids: dict[str, tuple[str, ...]] | None = None,
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]] | None = None,
) -> tuple[dict[str, Callable[[], ColabLeaseRecord]], dict[tuple[str, int], str]]:
    """Build deferred per-slot Colab acquirers without blocking at queue time."""
    configurations_by_id = {
        configuration.configuration_id: configuration
        for configuration in configuration_set.configurations
        if isinstance(configuration, ColabRemoteConfiguration)
    }
    selected_slots, component_slots = _selected_colab_slots(
        assignments,
        configurations_by_id=configurations_by_id,
        mapped_component_ids=mapped_component_ids,
        mapped_item_counts=mapped_item_counts,
        planned_lane_assignments=planned_lane_assignments,
    )
    if not selected_slots:
        return {}, {}
    if colab_service is None:
        raise ModalPromptValidationError(
            "Google Colab capacity was selected without an initialized Colab service."
        )

    ordered_slots = sorted(selected_slots.items())
    total_slots = len(ordered_slots)
    acquirers: dict[str, Callable[[], ColabLeaseRecord]] = {}
    slot_env_ids: dict[tuple[str, int], str] = {}

    for slot_number, (slot_key, _component_ids) in enumerate(ordered_slots, start=1):
        configuration_id, slot_index = slot_key
        configuration = configurations_by_id[configuration_id]
        planned_env_id = planned_colab_slot_environment_id(configuration_id, slot_index)
        slot_env_ids[slot_key] = planned_env_id

        def _make_acquirer(
            *,
            cfg: ColabRemoteConfiguration = configuration,
            s_idx: int = slot_index,
            s_num: int = slot_number,
            p_env_id: str = planned_env_id,
        ) -> Callable[[], ColabLeaseRecord]:
            def _acquire() -> ColabLeaseRecord:
                reporter = _SlotStatusReporter(
                    environment_id=p_env_id,
                    current=s_num - 1,
                    total=total_slots,
                    status_callback=status_callback,
                    environment_status_callback=environment_status_callback,
                )
                lease = _acquire_slot(
                    colab_service,
                    cfg,
                    s_idx,
                    reporter,
                    cancellation_check,
                )
                reporter.environment_id = lease.environment_id
                reporter.current = s_num
                reporter("Colab worker ready; preparing remote assets next")
                return lease

            return _acquire

        acquirers[planned_env_id] = _make_acquirer()

    for component_id, slots in component_slots.items():
        if assignments[component_id].provider is not ExecutionProvider.COLAB:
            continue
        primary_slot = slots[0]
        assignments[component_id] = replace(
            assignments[component_id],
            environment_id=slot_env_ids[primary_slot],
            capacity_slot_index=primary_slot[1],
        )
        if mapped_lane_environment_ids is not None and len(slots) > 1:
            mapped_lane_environment_ids[component_id] = tuple(
                slot_env_ids[slot_key] for slot_key in slots
            )

    return acquirers, slot_env_ids


def prepare_selected_colab_capacity(
    *,
    assignments: dict[str, ExecutionAssignment],
    configuration_set: RemoteConfigurationSet,
    colab_service: ColabService | None,
    status_callback: SetupStatusCallback | None = None,
    environment_status_callback: EnvironmentSetupStatusCallback | None = None,
    cancellation_check: Callable[[], bool] | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
    mapped_lane_environment_ids: dict[str, tuple[str, ...]] | None = None,
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]] | None = None,
    acquired_leases_by_slot: dict[tuple[str, int], ColabLeaseRecord] | None = None,
) -> dict[str, ColabLeaseRecord]:
    """Acquire only the Colab slots chosen by the provider-neutral plan."""
    configurations_by_id = {
        configuration.configuration_id: configuration
        for configuration in configuration_set.configurations
        if isinstance(configuration, ColabRemoteConfiguration)
    }
    selected_slots, component_slots = _selected_colab_slots(
        assignments,
        configurations_by_id=configurations_by_id,
        mapped_component_ids=mapped_component_ids,
        mapped_item_counts=mapped_item_counts,
        planned_lane_assignments=planned_lane_assignments,
    )
    if not selected_slots:
        return {}
    if colab_service is None:
        raise ModalPromptValidationError(
            "Google Colab capacity was selected without an initialized Colab service."
        )
    ordered_slots = sorted(selected_slots.items())
    leases_by_slot, failures_by_slot = _acquire_colab_slots(
        ordered_slots=ordered_slots,
        assignments=assignments,
        configurations_by_id=configurations_by_id,
        colab_service=colab_service,
        status_callback=status_callback,
        environment_status_callback=environment_status_callback,
        cancellation_check=cancellation_check,
    )
    if acquired_leases_by_slot is not None:
        acquired_leases_by_slot.update(leases_by_slot)
    for component_id, slots in component_slots.items():
        if assignments[component_id].provider is not ExecutionProvider.COLAB:
            continue
        acquired_slots = _acquired_component_slots(
            component_id, slots, leases_by_slot, failures_by_slot
        )
        lease = leases_by_slot[acquired_slots[0]]
        _bind_assignments_to_lease(
            assignments,
            [component_id],
            lease,
            configurations_by_id[acquired_slots[0][0]],
        )
        if mapped_lane_environment_ids is not None and len(acquired_slots) > 1:
            mapped_lane_environment_ids[component_id] = tuple(
                leases_by_slot[slot_key].environment_id for slot_key in acquired_slots
            )
    return {lease.environment_id: lease for lease in leases_by_slot.values()}


def _acquired_component_slots(
    component_id: str,
    slots: list[tuple[str, int]],
    leases_by_slot: Mapping[tuple[str, int], ColabLeaseRecord],
    failures_by_slot: Mapping[tuple[str, int], ModalPromptValidationError],
) -> list[tuple[str, int]]:
    """Return the component's slots that got a runtime, or raise when none did.

    A list component spread over several runtimes carries on with however many
    Colab granted; it fails only when it got none.
    """
    acquired = [slot_key for slot_key in slots if slot_key in leases_by_slot]
    if not acquired:
        raise failures_by_slot[slots[0]]
    if len(acquired) < len(slots):
        logger.warning(
            "Continuing mapped Colab component=%s on %d of %d planned runtime(s); "
            "slot(s) %s could not be allocated.",
            component_id,
            len(acquired),
            len(slots),
            [slot_key[1] for slot_key in slots if slot_key not in leases_by_slot],
        )
    return acquired


def _acquire_colab_slots(
    *,
    ordered_slots: list[tuple[tuple[str, int], list[str]]],
    assignments: Mapping[str, ExecutionAssignment],
    configurations_by_id: Mapping[str, ColabRemoteConfiguration],
    colab_service: ColabService,
    status_callback: SetupStatusCallback | None,
    environment_status_callback: EnvironmentSetupStatusCallback | None,
    cancellation_check: Callable[[], bool] | None,
) -> tuple[
    dict[tuple[str, int], ColabLeaseRecord],
    dict[tuple[str, int], ModalPromptValidationError],
]:
    """Acquire every selected Colab slot, concurrently when more than one is needed.

    Returns the leases that were granted and the failure of each slot that was
    not, so the caller can carry on with a partial set. Cancellation still stops
    the whole preparation.
    """
    total_slots = len(ordered_slots)

    def acquire_one(
        slot_number: int,
        slot_key: tuple[str, int],
        component_ids: list[str],
    ) -> ColabLeaseRecord:
        """Acquire one Colab slot and emit its setup progress."""
        configuration_id, slot_index = slot_key
        configuration = configurations_by_id[configuration_id]
        reporter = _SlotStatusReporter(
            environment_id=assignments[component_ids[0]].environment_id,
            current=slot_number - 1,
            total=total_slots,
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
        reporter.environment_id = lease.environment_id
        reporter.current = slot_number
        reporter("Colab worker ready; preparing remote assets next")
        return lease

    if total_slots == 1:
        slot_key, component_ids = ordered_slots[0]
        return {slot_key: acquire_one(1, slot_key, component_ids)}, {}

    logger.info(
        "Acquiring %d Google Colab capacity slot(s) concurrently.",
        total_slots,
    )
    with ThreadPoolExecutor(
        max_workers=min(8, total_slots),
        thread_name_prefix="comfy-colab-acquire",
    ) as executor:
        futures = {
            slot_key: executor.submit(acquire_one, slot_number, slot_key, component_ids)
            for slot_number, (slot_key, component_ids) in enumerate(
                ordered_slots,
                start=1,
            )
        }
        wait(tuple(futures.values()))
    return _collect_slot_outcomes(futures)


def _collect_slot_outcomes(
    futures: Mapping[tuple[str, int], Future[ColabLeaseRecord]],
) -> tuple[
    dict[tuple[str, int], ColabLeaseRecord],
    dict[tuple[str, int], ModalPromptValidationError],
]:
    """Split finished slot acquisitions into granted leases and failures."""
    leases: dict[tuple[str, int], ColabLeaseRecord] = {}
    failures: dict[tuple[str, int], ModalPromptValidationError] = {}
    for slot_key, future in futures.items():
        exc = future.exception()
        if isinstance(exc, SyncCancelledError):
            raise exc
        if isinstance(exc, ModalPromptValidationError):
            logger.warning("Colab slot %d was not allocated: %s", slot_key[1], exc)
            failures[slot_key] = exc
        elif exc is not None:
            raise exc
        else:
            leases[slot_key] = future.result()
    return leases, failures


def _desired_mapped_slot_count(
    *,
    component_id: str,
    capacity_limit: int,
    mapped_item_counts: Mapping[str, int] | None,
) -> int:
    """Return how many distinct runtimes to acquire for one mapped component."""
    desired = max(1, capacity_limit)
    if mapped_item_counts is not None:
        known_items = mapped_item_counts.get(component_id)
        if known_items is not None and known_items > 0:
            desired = min(desired, known_items)
    return desired


def _selected_colab_slots(
    assignments: dict[str, ExecutionAssignment],
    *,
    configurations_by_id: Mapping[str, ColabRemoteConfiguration] | None = None,
    mapped_component_ids: set[str] | frozenset[str] = frozenset(),
    mapped_item_counts: Mapping[str, int] | None = None,
    planned_lane_assignments: Mapping[str, list[ExecutionAssignment]] | None = None,
) -> tuple[dict[tuple[str, int], list[str]], dict[str, list[tuple[str, int]]]]:
    """Group planned Colab components by configuration and capacity slot."""
    selected: dict[tuple[str, int], list[str]] = defaultdict(list)
    component_slots: dict[str, list[tuple[str, int]]] = {}
    for component_id, assignment in assignments.items():
        if planned_lane_assignments and component_id in planned_lane_assignments:
            colab_lanes = [
                lane
                for lane in planned_lane_assignments[component_id]
                if lane.provider is ExecutionProvider.COLAB
                and lane.configuration_id is not None
            ]
            if colab_lanes:
                slots_for_component = [
                    (lane.configuration_id, lane.capacity_slot_index)
                    for lane in colab_lanes
                    if lane.configuration_id is not None
                ]
                component_slots[component_id] = slots_for_component
                for slot_key in slots_for_component:
                    selected[slot_key].append(component_id)
            continue
        if assignment.provider is not ExecutionProvider.COLAB:
            continue
        if assignment.configuration_id is None:
            raise ModalPromptValidationError(
                "Google Colab assignment is missing its configuration identity."
            )
        primary_slot = (assignment.configuration_id, assignment.capacity_slot_index)
        slots_for_component = [primary_slot]
        configuration = (
            configurations_by_id.get(assignment.configuration_id)
            if configurations_by_id is not None
            else None
        )
        if component_id in mapped_component_ids and configuration is not None:
            desired_lanes = _desired_mapped_slot_count(
                component_id=component_id,
                capacity_limit=configuration.capacity_limit,
                mapped_item_counts=mapped_item_counts,
            )
            for candidate_slot in range(configuration.capacity_limit):
                if len(slots_for_component) >= desired_lanes:
                    break
                slot_key = (assignment.configuration_id, candidate_slot)
                if slot_key not in slots_for_component:
                    slots_for_component.append(slot_key)
            if len(slots_for_component) > 1:
                logger.info(
                    "Expanding mapped Colab component=%s configuration=%s to %d capacity slot(s).",
                    component_id,
                    configuration.display_name,
                    len(slots_for_component),
                )
        component_slots[component_id] = slots_for_component
        for slot_key in slots_for_component:
            selected[slot_key].append(component_id)
    return selected, component_slots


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
