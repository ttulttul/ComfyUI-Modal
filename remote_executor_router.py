"""Provider router and client protocol for remote proxy execution."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

if __package__:
    from .environment_readiness import (
        DEFERRED_READINESS_TOKEN_KEY,
        apply_prepared_environment_to_payload,
        get_prompt_readiness,
    )
    from .serialization import (
        deserialize_node_inputs,
        deserialize_node_outputs,
        serialize_node_inputs,
        serialize_node_outputs,
    )
else:  # pragma: no cover - flat import inside the Modal container.
    from environment_readiness import (
        DEFERRED_READINESS_TOKEN_KEY,
        apply_prepared_environment_to_payload,
        get_prompt_readiness,
    )
    from serialization import (
        deserialize_node_inputs,
        deserialize_node_outputs,
        serialize_node_inputs,
        serialize_node_outputs,
    )

logger = logging.getLogger(__name__)

class RemoteExecutorClient(Protocol):
    """Execution client interface used by Modal proxy nodes."""

    def execute_payload(self, payload: Mapping[str, Any], kwargs: Mapping[str, Any]) -> Sequence[Any]:
        """Execute a serialized Modal payload and return its outputs."""

    async def execute_payload_async(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Execute a serialized Modal payload asynchronously and return its outputs."""


class ModalRemoteExecutorClient:
    """Default execution client backed by the remote Modal app module."""

    def execute_payload(self, payload: Mapping[str, Any], kwargs: Mapping[str, Any]) -> Sequence[Any]:
        """Serialize inputs, invoke the remote engine, and deserialize outputs."""
        from .remote.modal_app import invoke_remote_engine

        response = invoke_remote_engine(dict(payload), serialize_node_inputs(kwargs))
        return deserialize_node_outputs(response)

    async def execute_payload_async(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Serialize inputs, invoke the remote engine asynchronously, and deserialize outputs."""
        from .remote.modal_app import invoke_remote_engine_async

        response = await invoke_remote_engine_async(dict(payload), serialize_node_inputs(kwargs))
        return deserialize_node_outputs(response)


def _has_multiple_mapped_lanes(payload: Mapping[str, Any]) -> bool:
    """Return whether one payload fans out across multiple mapped lane placements."""
    raw = payload.get("mapped_lane_placements")
    return isinstance(raw, list) and len(raw) > 1


class RemoteExecutorRouterClient:
    """Route one proxy payload to its selected execution provider."""

    def execute_payload(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Execute one payload through Modal or an assigned SSH Docker host."""
        resolved_payload = (
            payload
            if _has_multiple_mapped_lanes(payload)
            else _resolve_deferred_payload(payload)
        )
        client = self._client_for_payload(resolved_payload)
        started_at = time.monotonic()
        if _requires_provider_mapped_fan_out(client, resolved_payload, kwargs):
            result = asyncio.run(
                _execute_provider_mapped_fan_out(
                    self._client_for_payload, resolved_payload, kwargs
                )
            )
        elif _replica_lane_placements(resolved_payload):
            result = asyncio.run(
                _execute_on_every_lane_runtime(
                    self._client_for_payload, resolved_payload, kwargs
                )
            )
        else:
            resolved_payload = _resolve_deferred_payload(resolved_payload)
            result = client.execute_payload(resolved_payload, kwargs)
        self._record_success(resolved_payload, time.monotonic() - started_at)
        return result

    async def execute_payload_async(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Execute one payload asynchronously through its selected provider."""
        resolved_payload = (
            payload
            if _has_multiple_mapped_lanes(payload)
            else await _resolve_deferred_payload_async(payload)
        )
        client = self._client_for_payload(resolved_payload)
        started_at = time.monotonic()
        if _requires_provider_mapped_fan_out(client, resolved_payload, kwargs):
            result = await _execute_provider_mapped_fan_out(
                self._client_for_payload, resolved_payload, kwargs
            )
        elif _replica_lane_placements(resolved_payload):
            result = await _execute_on_every_lane_runtime(
                self._client_for_payload, resolved_payload, kwargs
            )
        else:
            resolved_payload = await _resolve_deferred_payload_async(resolved_payload)
            result = await _execute_client_payload_async(
                client, resolved_payload, kwargs
            )
        self._record_success(resolved_payload, time.monotonic() - started_at)
        return result

    def _record_success(
        self,
        payload: Mapping[str, Any],
        elapsed_seconds: float,
    ) -> None:
        """Best-effort persist timing feedback for future cost-aware placement."""
        from .execution_history import ExecutionHistory, record_completed_execution
        from .settings import discover_comfyui_user_directory, get_settings

        settings = get_settings()
        user_directory = discover_comfyui_user_directory(settings)
        history = (
            ExecutionHistory.for_user_directory(user_directory)
            if user_directory is not None
            else None
        )
        provider = str(payload.get("execution_provider") or "modal").strip().lower()
        environment_id = str(
            payload.get("execution_environment_id")
            or f"modal:{settings.modal_gpu}"
        ).strip()
        signature = payload.get("execution_history_signature")
        record_completed_execution(
            history=history,
            component_signature=(str(signature) if signature is not None else None),
            environment_id=environment_id,
            provider=provider,
            elapsed_seconds=elapsed_seconds,
        )

    def _client_for_payload(self, payload: Mapping[str, Any]) -> RemoteExecutorClient:
        """Instantiate the provider client selected by one planned payload."""
        from .remote_fixtures import FixtureRemoteExecutorClient, use_remote_fixtures

        if use_remote_fixtures():
            return FixtureRemoteExecutorClient()
        provider = str(payload.get("execution_provider") or "modal").strip().lower()
        if provider == "modal":
            return ModalRemoteExecutorClient()
        if provider == "vast":
            from pathlib import Path

            from .settings import get_settings
            from .vast_service import VastService

            settings = get_settings()
            return VastService.from_environment(
                settings,
                repo_root=Path(__file__).resolve().parent,
                runtime_fingerprint=_vast_payload_value(
                    payload,
                    "vast_runtime_fingerprint",
                ),
                worker_image=_vast_payload_value(payload, "vast_worker_image"),
            ).executor()
        if provider == "colab":
            return _colab_executor_for_payload(payload)
        if provider != "ssh_docker":
            raise ValueError(f"Unsupported remote execution provider {provider!r}.")

        from pathlib import Path

        from .remote_hosts import RemoteHostRegistry
        from .settings import discover_comfyui_user_directory, get_settings
        from .ssh_executor import SshDockerExecutorClient

        settings = get_settings()
        user_directory = discover_comfyui_user_directory(settings)
        return SshDockerExecutorClient(
            registry=(
                RemoteHostRegistry.for_user_directory(user_directory)
                if user_directory is not None
                else None
            ),
            repo_root=Path(__file__).resolve().parent,
            settings=settings,
        )


def _has_multi_lane_placements(payload: Mapping[str, Any]) -> bool:
    """Return whether a payload carries explicit multi-runtime lane placements."""
    raw = payload.get("mapped_lane_placements")
    return isinstance(raw, list) and len(raw) > 1


def _requires_provider_mapped_fan_out(
    client: RemoteExecutorClient,
    payload: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> bool:
    """Return whether the host router must fan out zipped mapped inputs.

    A single-configuration Modal component performs its fan-out natively inside
    ``invoke_remote_engine_async``. Non-Modal providers and multi-configuration
    components with explicit ``mapped_lane_placements`` fan out on the host so
    every configured remote receives items from the shared queue.
    """
    if isinstance(client, ModalRemoteExecutorClient) and not _has_multi_lane_placements(
        payload
    ):
        return False
    if payload.get("payload_kind") not in {"subgraph", "mapped_subgraph"}:
        return False
    from .remote.modal_app import _split_batch_boundary_inputs

    return _split_batch_boundary_inputs(dict(payload), dict(kwargs)) is not None


async def _execute_provider_mapped_fan_out(
    client_for_payload: Callable[[Mapping[str, Any]], RemoteExecutorClient],
    payload: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> Sequence[Any]:
    """Run the shared mapped orchestration, routing each lane to its provider client."""
    from .remote.modal_app import (
        _invoke_implicitly_mapped_subgraph_async,
        invoke_remote_engine_async,
    )

    async def invoke_with_client(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        """Execute one phase, item, or cleanup payload on the lane's provider client."""
        lane_client = client_for_payload(phase_payload)
        if isinstance(lane_client, ModalRemoteExecutorClient):
            return await invoke_remote_engine_async(
                dict(phase_payload),
                phase_inputs,
                allow_implicit_mapping=False,
            )
        outputs = await _execute_client_payload_async(
            lane_client,
            phase_payload,
            deserialize_node_inputs(phase_inputs),
        )
        return serialize_node_outputs(tuple(outputs))

    logger.info(
        "Fanning out mapped component=%s on provider=%s through the host orchestrator.",
        payload.get("component_id"),
        payload.get("execution_provider"),
    )
    response = await _invoke_implicitly_mapped_subgraph_async(
        dict(payload),
        serialize_node_inputs(kwargs),
        invoker=invoke_with_client,
    )
    return deserialize_node_outputs(response)


def _replica_lane_placements(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the other distinct runtimes a run-once split part must also run on.

    A list component spread over several runtimes is split into a run-once part
    and a per-item part. The run-once part leaves its results on the runtime it
    ran on as provider-local references, so it must run once on every distinct
    lane runtime for that lane's items to find them. The per-item part itself
    (``clear_remote_session``) is fanned out separately and never replicated.
    """
    raw = payload.get("mapped_lane_placements")
    if not isinstance(raw, list) or len(raw) <= 1:
        return []
    if payload.get("clear_remote_session") or payload.get("remote_session") is None:
        return []
    primary_environment_id = payload.get("execution_environment_id")
    seen_environments: set[Any] = {primary_environment_id}
    replicas: list[dict[str, Any]] = []
    for placement in raw:
        if not isinstance(placement, Mapping):
            continue
        environment_id = placement.get("execution_environment_id")
        if environment_id in seen_environments:
            continue
        seen_environments.add(environment_id)
        replicas.append(dict(placement))
    return replicas


_REPLICA_STRIP_KEYS = frozenset(
    {
        "execution_provider",
        "execution_environment_id",
        "execution_worker_index",
        "execution_location",
        "execution_history_signature",
        "remote_configuration_id",
        "remote_configuration_name",
        "ssh_host_config",
        "modal_gpu",
        "modal_max_containers",
        "modal_scaledown_window_seconds",
        "modal_min_containers",
        "modal_buffer_containers",
    }
)
_REPLICA_STRIP_PREFIXES = ("colab_", "vast_")


def _replica_payload(
    payload: Mapping[str, Any],
    placement: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a quiet copy of one run-once payload routed to another lane runtime."""
    replica = dict(payload)
    replica.pop("mapped_lane_placements", None)
    for key in list(replica):
        if key in _REPLICA_STRIP_KEYS or key.startswith(_REPLICA_STRIP_PREFIXES):
            replica.pop(key, None)
    replica.update(placement)
    replica["suppress_status_stream"] = True
    replica["capture_remote_outputs"] = False
    return replica


async def _execute_on_every_lane_runtime(
    client_for_payload: Callable[[Mapping[str, Any]], RemoteExecutorClient],
    payload: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> Sequence[Any]:
    """Run one run-once split part on its own runtime and every other lane runtime.

    Only the primary runtime's outputs are returned; the replicas exist so each
    lane holds the same provider-local references under the same bridge keys.
    """
    replicas = [
        _replica_payload(payload, placement)
        for placement in _replica_lane_placements(payload)
    ]
    primary = dict(payload)
    primary.pop("mapped_lane_placements", None)
    logger.info(
        "Running component=%s on its runtime and %d other lane runtime(s) so every "
        "lane holds its results.",
        payload.get("component_id"),
        len(replicas),
    )
    all_payloads = [primary, *replicas]
    raw_results = await asyncio.gather(
        *(
            _execute_client_payload_async(client_for_payload(lane_payload), lane_payload, kwargs)
            for lane_payload in all_payloads
        ),
        return_exceptions=True,
    )
    first_success: Sequence[Any] | None = None
    first_error: BaseException | None = None
    for lane_payload, outcome in zip(all_payloads, raw_results, strict=True):
        if isinstance(outcome, BaseException):
            if first_error is None:
                first_error = outcome
            logger.warning(
                "Skipping failed lane runtime environment=%s for run-once component=%s: %s",
                lane_payload.get("execution_environment_id"),
                payload.get("component_id"),
                outcome,
            )
            continue
        if first_success is None:
            first_success = outcome
    if first_success is not None:
        return first_success
    assert first_error is not None
    raise first_error


async def _execute_client_payload_async(
    client: RemoteExecutorClient,
    payload: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> Sequence[Any]:
    """Execute one payload on a client, adapting synchronous clients to a thread."""
    resolved_payload = await _resolve_deferred_payload_async(payload)
    execute_async = getattr(client, "execute_payload_async", None)
    if callable(execute_async):
        result = execute_async(resolved_payload, kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result
    return await asyncio.to_thread(client.execute_payload, resolved_payload, kwargs)


def _resolve_deferred_payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Wait for deferred environment readiness when one payload is still pending."""
    token = payload.get(DEFERRED_READINESS_TOKEN_KEY)
    if not isinstance(token, str) or not token:
        return payload
    readiness = get_prompt_readiness(token)
    if readiness is None:
        raise RuntimeError(
            f"Deferred remote environment readiness token {token!r} is no longer active."
        )
    environment_id = str(payload.get("execution_environment_id") or "").strip()
    if not environment_id:
        raise RuntimeError(
            "Deferred remote payload is missing execution_environment_id."
        )
    logger.info(
        "Waiting for deferred environment readiness environment=%s component=%s.",
        environment_id,
        payload.get("component_id"),
    )
    prepared = readiness.wait_for_environment(environment_id)
    return apply_prepared_environment_to_payload(payload, prepared)


async def _resolve_deferred_payload_async(
    payload: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Await deferred environment readiness without blocking the event loop."""
    token = payload.get(DEFERRED_READINESS_TOKEN_KEY)
    if not isinstance(token, str) or not token:
        return payload
    readiness = get_prompt_readiness(token)
    if readiness is None:
        raise RuntimeError(
            f"Deferred remote environment readiness token {token!r} is no longer active."
        )
    environment_id = str(payload.get("execution_environment_id") or "").strip()
    if not environment_id:
        raise RuntimeError(
            "Deferred remote payload is missing execution_environment_id."
        )
    logger.info(
        "Awaiting deferred environment readiness environment=%s component=%s.",
        environment_id,
        payload.get("component_id"),
    )
    prepared = await readiness.wait_for_environment_async(environment_id)
    return apply_prepared_environment_to_payload(payload, prepared)


_REMOTE_EXECUTOR_CLIENT_FACTORY: Callable[[], RemoteExecutorClient] = RemoteExecutorRouterClient


def _colab_executor_for_payload(payload: Mapping[str, Any]) -> RemoteExecutorClient:
    """Build the Colab executor with the queue-time runtime expectations."""
    from pathlib import Path

    from .colab_models import ColabTorchSource
    from .colab_service import ColabService
    from .settings import get_settings

    service = ColabService.from_environment(
        get_settings(),
        repo_root=Path(__file__).resolve().parent,
        runtime_fingerprint=_vast_payload_value(payload, "colab_runtime_fingerprint"),
    )
    torch_source = ColabTorchSource(
        _vast_payload_value(payload, "colab_torch_source")
        or ColabTorchSource.COLAB.value
    )
    return service.executor(torch_source)


def _vast_payload_value(payload: Mapping[str, Any], key: str) -> str | None:
    """Return one non-empty queue-time Vast runtime expectation value."""
    value = str(payload.get(key) or "").strip()
    return value or None


def set_remote_executor_client_factory(
    factory: Callable[[], RemoteExecutorClient] | None,
) -> None:
    """Install a custom client factory, primarily for tests."""
    global _REMOTE_EXECUTOR_CLIENT_FACTORY
    _REMOTE_EXECUTOR_CLIENT_FACTORY = factory or RemoteExecutorRouterClient


def get_remote_executor_client() -> RemoteExecutorClient:
    """Instantiate the configured execution client."""
    return _REMOTE_EXECUTOR_CLIENT_FACTORY()
