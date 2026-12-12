"""Deferred per-environment readiness tracking for multi-environment workflows."""

from __future__ import annotations

import asyncio
import copy
import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any

if __package__:
    from .execution_environments import ExecutionProvider
    from .remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY
    from .synchronized_folders import synchronized_files_payload
else:  # pragma: no cover - flat import inside the Modal container.
    from execution_environments import ExecutionProvider
    from remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY
    from synchronized_folders import synchronized_files_payload

logger = logging.getLogger(__name__)

DEFERRED_READINESS_TOKEN_KEY = "deferred_readiness_token"
_MAX_REGISTERED_READINESS_ENTRIES = 128
_READINESS_REGISTRY_LOCK = threading.Lock()
_READINESS_BY_TOKEN: OrderedDict[str, PromptEnvironmentReadiness] = OrderedDict()
_TOKENS_BY_PROMPT_ID: dict[str, set[str]] = {}


@dataclass(frozen=True)
class PreparedEnvironmentState:
    """Resolved execution metadata and synced assets for one remote environment."""

    environment_id: str
    provider: ExecutionProvider
    execution_location: str | None = None
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    custom_nodes_bundle: Any | None = None
    synchronized_files: tuple[Any, ...] = ()
    component_prompts: dict[str, dict[str, Any]] = field(default_factory=dict)
    assets_by_component_id: dict[str, list[Any]] = field(default_factory=dict)
    requires_volume_reload: bool = False
    volume_reload_marker: str | None = None
    uploaded_volume_paths_by_component_id: dict[str, list[str]] = field(
        default_factory=dict
    )


class PromptEnvironmentReadiness:
    """Track background preparation futures for all environments in one prompt."""

    def __init__(
        self,
        *,
        token: str,
        prompt_id: str | None,
        environment_ids: tuple[str, ...],
        executor: ThreadPoolExecutor,
        futures: dict[str, Future[PreparedEnvironmentState]],
        cancelled: threading.Event,
    ) -> None:
        """Initialize one prompt readiness tracker."""
        self.token = token
        self.prompt_id = prompt_id
        self.environment_ids = environment_ids
        self._executor = executor
        self._futures = futures
        self._cancelled = cancelled
        self._lock = threading.Lock()
        self._closed = False

    @classmethod
    def start(
        cls,
        preparers: Mapping[str, Callable[[], PreparedEnvironmentState]],
        *,
        prompt_id: str | None = None,
        max_workers: int = 8,
    ) -> PromptEnvironmentReadiness:
        """Start concurrent background preparation for every environment."""
        environment_ids = tuple(preparers.keys())
        if not environment_ids:
            raise ValueError("Cannot start environment readiness without environments.")
        token = uuid.uuid4().hex
        cancelled = threading.Event()
        worker_count = max(1, min(max_workers, len(environment_ids)))
        executor = ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="comfy-env-readiness",
        )
        futures: dict[str, Future[PreparedEnvironmentState]] = {}
        for environment_id in environment_ids:
            futures[environment_id] = executor.submit(preparers[environment_id])
        logger.info(
            "Started background environment readiness token=%s prompt_id=%s environments=%s.",
            token,
            prompt_id,
            list(environment_ids),
        )
        return cls(
            token=token,
            prompt_id=prompt_id,
            environment_ids=environment_ids,
            executor=executor,
            futures=futures,
            cancelled=cancelled,
        )

    @property
    def is_cancelled(self) -> bool:
        """Return whether this prompt's background preparation was cancelled."""
        return self._cancelled.is_set()

    def wait_for_first_ready(
        self,
        timeout: float | None = None,
    ) -> PreparedEnvironmentState:
        """Block until the first environment succeeds; raise if all fail or time out."""
        deadline = None if timeout is None else time.monotonic() + timeout
        pending: set[Future[PreparedEnvironmentState]] = set(self._futures.values())
        first_error: BaseException | None = None

        while pending:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if remaining is not None and remaining == 0.0:
                self.shutdown(wait=False)
                raise TimeoutError(
                    "Timed out waiting for the first remote environment to become ready."
                )
            done, pending = wait(
                pending,
                timeout=remaining,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                self.shutdown(wait=False)
                raise TimeoutError(
                    "Timed out waiting for the first remote environment to become ready."
                )
            for completed in done:
                exc = completed.exception()
                if exc is None:
                    result = completed.result()
                    logger.info(
                        "First remote environment is ready token=%s environment=%s pending=%d.",
                        self.token,
                        result.environment_id,
                        len(pending),
                    )
                    return result
                if first_error is None:
                    first_error = exc
                logger.warning(
                    "Remote environment preparation failed while waiting for first ready token=%s error=%s.",
                    self.token,
                    exc,
                )

        assert first_error is not None
        self.shutdown(wait=False)
        raise first_error

    def is_ready(self, environment_id: str) -> bool:
        """Return whether one environment has finished preparing successfully."""
        future = self._futures.get(environment_id)
        return future is not None and future.done() and future.exception() is None

    def get_if_ready(self, environment_id: str) -> PreparedEnvironmentState | None:
        """Return the prepared state if already done and successful, else None."""
        future = self._futures.get(environment_id)
        if future is None or not future.done():
            return None
        if future.exception() is not None:
            return None
        return future.result()

    def ready_environment_ids(self) -> list[str]:
        """Return all environment IDs that have already succeeded."""
        return [
            environment_id
            for environment_id in self.environment_ids
            if self.is_ready(environment_id)
        ]

    def pending_environment_ids(self) -> list[str]:
        """Return all environment IDs whose preparation is still in flight."""
        return [
            environment_id
            for environment_id in self.environment_ids
            if not self._futures[environment_id].done()
        ]

    def wait_for_environment(
        self,
        environment_id: str,
        timeout: float | None = None,
    ) -> PreparedEnvironmentState:
        """Block until one specific environment finishes preparing."""
        future = self._futures.get(environment_id)
        if future is None:
            for candidate in self._futures.values():
                if candidate.done() and candidate.exception() is None:
                    result = candidate.result()
                    if result.environment_id == environment_id:
                        return result
            raise KeyError(
                f"Environment {environment_id!r} is not tracked by readiness token {self.token!r}."
            )
        return future.result(timeout=timeout)

    async def wait_for_environment_async(
        self,
        environment_id: str,
        timeout: float | None = None,
    ) -> PreparedEnvironmentState:
        """Await one specific environment without blocking the event loop."""
        ready = self.get_if_ready(environment_id)
        if ready is not None:
            return ready
        return await asyncio.to_thread(
            self.wait_for_environment,
            environment_id,
            timeout,
        )

    def wait_for_all(
        self,
        timeout: float | None = None,
    ) -> dict[str, PreparedEnvironmentState]:
        """Wait for every tracked environment and return all prepared states."""
        deadline = None if timeout is None else time.monotonic() + timeout
        results: dict[str, PreparedEnvironmentState] = {}
        for environment_id in self.environment_ids:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            results[environment_id] = self.wait_for_environment(
                environment_id,
                timeout=remaining,
            )
        return results

    def cancel(self) -> None:
        """Signal cancellation and cancel any unstarted preparation futures."""
        self._cancelled.set()
        for future in self._futures.values():
            future.cancel()
        self.shutdown(wait=False)
        logger.info(
            "Cancelled background environment readiness token=%s prompt_id=%s.",
            self.token,
            self.prompt_id,
        )

    def shutdown(self, *, wait: bool = False) -> None:
        """Shut down the background preparation executor once."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait)


def register_prompt_readiness(readiness: PromptEnvironmentReadiness) -> str:
    """Register a prompt readiness tracker in the bounded global registry."""
    with _READINESS_REGISTRY_LOCK:
        _READINESS_BY_TOKEN[readiness.token] = readiness
        _READINESS_BY_TOKEN.move_to_end(readiness.token)
        if readiness.prompt_id is not None:
            _TOKENS_BY_PROMPT_ID.setdefault(readiness.prompt_id, set()).add(
                readiness.token
            )
        while len(_READINESS_BY_TOKEN) > _MAX_REGISTERED_READINESS_ENTRIES:
            evicted_token, evicted = _READINESS_BY_TOKEN.popitem(last=False)
            if evicted.prompt_id is not None:
                tokens = _TOKENS_BY_PROMPT_ID.get(evicted.prompt_id)
                if tokens is not None:
                    tokens.discard(evicted_token)
                    if not tokens:
                        _TOKENS_BY_PROMPT_ID.pop(evicted.prompt_id, None)
            evicted.shutdown(wait=False)
    return readiness.token


def get_prompt_readiness(token: str) -> PromptEnvironmentReadiness | None:
    """Look up a registered prompt readiness tracker by token."""
    with _READINESS_REGISTRY_LOCK:
        return _READINESS_BY_TOKEN.get(token)


def unregister_prompt_readiness(token: str) -> None:
    """Remove and shut down one registered prompt readiness tracker."""
    with _READINESS_REGISTRY_LOCK:
        readiness = _READINESS_BY_TOKEN.pop(token, None)
        if readiness is not None and readiness.prompt_id is not None:
            tokens = _TOKENS_BY_PROMPT_ID.get(readiness.prompt_id)
            if tokens is not None:
                tokens.discard(token)
                if not tokens:
                    _TOKENS_BY_PROMPT_ID.pop(readiness.prompt_id, None)
    if readiness is not None:
        readiness.shutdown(wait=False)


def finish_prompt_readiness(prompt_id: str | None) -> None:
    """Unregister and shut down readiness trackers after one prompt finishes."""
    if not prompt_id:
        return
    with _READINESS_REGISTRY_LOCK:
        tokens = list(_TOKENS_BY_PROMPT_ID.pop(prompt_id, ()))
        trackers = [
            readiness
            for token in tokens
            if (readiness := _READINESS_BY_TOKEN.pop(token, None)) is not None
        ]
    for readiness in trackers:
        readiness.shutdown(wait=False)


def cancel_prompt_readiness(prompt_id: str | None) -> None:
    """Cancel and remove all readiness trackers associated with one prompt."""
    if not prompt_id:
        return
    with _READINESS_REGISTRY_LOCK:
        tokens = list(_TOKENS_BY_PROMPT_ID.pop(prompt_id, ()))
        trackers = [
            readiness
            for token in tokens
            if (readiness := _READINESS_BY_TOKEN.pop(token, None)) is not None
        ]
    for readiness in trackers:
        readiness.cancel()


def clear_prompt_readiness_registry() -> None:
    """Cancel and clear every registered readiness tracker (primarily for tests)."""
    with _READINESS_REGISTRY_LOCK:
        trackers = list(_READINESS_BY_TOKEN.values())
        _READINESS_BY_TOKEN.clear()
        _TOKENS_BY_PROMPT_ID.clear()
    for readiness in trackers:
        readiness.cancel()


def _serialize_custom_nodes_bundle(bundle: Any) -> str | None:
    """Return the remote path string expected by remote workers for custom_nodes_bundle."""
    if bundle is None:
        return None
    if isinstance(bundle, str):
        return bundle
    if isinstance(bundle, Mapping):
        remote_path = bundle.get("remote_path")
        return str(remote_path) if remote_path is not None else None
    remote_path = getattr(bundle, "remote_path", None)
    return str(remote_path) if remote_path is not None else None


def apply_prepared_environment_to_payload(
    payload: Mapping[str, Any],
    prepared: PreparedEnvironmentState,
) -> dict[str, Any]:
    """Return a copy of one proxy payload stamped with resolved environment state."""
    resolved = copy.deepcopy(dict(payload))
    resolved.pop(DEFERRED_READINESS_TOKEN_KEY, None)
    resolved["execution_environment_id"] = prepared.environment_id
    if prepared.execution_location is not None:
        resolved["execution_location"] = prepared.execution_location
    for key, value in prepared.provider_metadata.items():
        resolved[key] = copy.deepcopy(value)
    if prepared.custom_nodes_bundle is not None:
        resolved["custom_nodes_bundle"] = _serialize_custom_nodes_bundle(
            prepared.custom_nodes_bundle
        )
    if prepared.synchronized_files:
        resolved[SYNCHRONIZED_FILES_PAYLOAD_KEY] = synchronized_files_payload(
            prepared.synchronized_files
        )
    component_id = str(resolved.get("component_id") or "")
    if component_id and component_id in prepared.component_prompts:
        resolved["subgraph_prompt"] = copy.deepcopy(
            prepared.component_prompts[component_id]
        )
    if prepared.provider is ExecutionProvider.MODAL:
        uploaded_paths = prepared.uploaded_volume_paths_by_component_id.get(
            component_id,
            [],
        )
        resolved["requires_volume_reload"] = bool(
            prepared.requires_volume_reload and uploaded_paths
        )
        if prepared.volume_reload_marker is not None:
            resolved["volume_reload_marker"] = prepared.volume_reload_marker
        resolved["uploaded_volume_paths"] = list(uploaded_paths)
    return resolved
