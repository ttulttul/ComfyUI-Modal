"""Prompt-scoped remote session helpers for split Modal proxy execution."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping
from uuid import uuid4

try:
    from .durable_state import DurableObjectRef
except ImportError:  # pragma: no cover - stable cloud entry imports this module top-level.
    from durable_state import DurableObjectRef

logger = logging.getLogger(__name__)

_REMOTE_SESSION_HANDLE_MARKER = "__comfy_modal_remote_session_handle__"
_REMOTE_SESSION_VALUE_REF_MARKER = "__comfy_modal_remote_session_value_ref__"
_REMOTE_SESSION_BRIDGE_REF_MARKER = "__comfy_modal_remote_session_bridge_ref__"
_REMOTE_SESSION_BRIDGE_RECORD_MARKER = "__comfy_modal_remote_session_bridge_record__"


class RemoteSessionStateError(RuntimeError):
    """Raised when remote session metadata is invalid or missing."""


class RemoteSessionBridgeRecoveryKind(str, Enum):
    """Describe the durable mechanism used to restore one bridge output."""

    SERIALIZED_OUTPUT = "serialized_output"
    SINGLE_NODE_PLAN = "single_node_plan"
    SUBGRAPH_PLAN = "subgraph_plan"
    PRODUCER_REPLAY = "producer_replay"


@dataclass(frozen=True)
class RemoteSessionHandle:
    """Opaque prompt-scoped handle used to group remote-only runtime state."""

    session_id: str
    prompt_id: str | None = None
    owner_component_id: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this handle into a JSON-safe payload mapping."""
        return {
            _REMOTE_SESSION_HANDLE_MARKER: True,
            "session_id": self.session_id,
            "prompt_id": self.prompt_id,
            "owner_component_id": self.owner_component_id,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RemoteSessionHandle":
        """Deserialize a previously serialized handle payload."""
        session_id = str(payload.get("session_id") or "").strip()
        if not session_id:
            raise RemoteSessionStateError("Remote session handles must define session_id.")
        prompt_id = payload.get("prompt_id")
        owner_component_id = payload.get("owner_component_id")
        return cls(
            session_id=session_id,
            prompt_id=(str(prompt_id) if prompt_id is not None else None),
            owner_component_id=(
                str(owner_component_id) if owner_component_id is not None else None
            ),
        )


@dataclass(frozen=True)
class RemoteSessionValueRef:
    """Reference one remote-only value stored inside a prompt-scoped session."""

    session_id: str
    node_id: str
    output_index: int

    def to_payload(self) -> dict[str, Any]:
        """Serialize this value reference into a JSON-safe payload mapping."""
        return {
            _REMOTE_SESSION_VALUE_REF_MARKER: True,
            "session_id": self.session_id,
            "node_id": self.node_id,
            "output_index": self.output_index,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RemoteSessionValueRef":
        """Deserialize a previously serialized value-reference payload."""
        session_id = str(payload.get("session_id") or "").strip()
        node_id = str(payload.get("node_id") or "").strip()
        if not session_id or not node_id:
            raise RemoteSessionStateError(
                "Remote session value refs must define session_id and node_id."
            )
        output_index = payload.get("output_index")
        if output_index is None:
            raise RemoteSessionStateError("Remote session value refs must define output_index.")
        return cls(
            session_id=session_id,
            node_id=node_id,
            output_index=int(output_index),
        )


@dataclass(frozen=True)
class RemoteSessionBridgeRef:
    """Durable reference to one replayable remote-only value.

    ``item_count`` is set when the producer's ComfyUI output slot held several
    items (for example downstream of ``CreateList``); the bridged value is then
    the ordered list of those items. ``item_index`` selects one of them, so a
    host fan-out can hand each mapped lane a single item.
    """

    bridge_key: str
    node_id: str
    output_index: int
    session_id: str | None = None
    item_count: int | None = None
    item_index: int | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this durable bridge ref into a JSON-safe payload mapping."""
        payload: dict[str, Any] = {
            _REMOTE_SESSION_BRIDGE_REF_MARKER: True,
            "bridge_key": self.bridge_key,
            "node_id": self.node_id,
            "output_index": self.output_index,
            "session_id": self.session_id,
        }
        if self.item_count is not None:
            payload["item_count"] = self.item_count
        if self.item_index is not None:
            payload["item_index"] = self.item_index
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RemoteSessionBridgeRef":
        """Deserialize a previously serialized durable bridge ref payload."""
        bridge_key = str(payload.get("bridge_key") or "").strip()
        node_id = str(payload.get("node_id") or "").strip()
        if not bridge_key or not node_id:
            raise RemoteSessionStateError(
                "Remote session bridge refs must define bridge_key and node_id."
            )
        output_index = payload.get("output_index")
        if output_index is None:
            raise RemoteSessionStateError("Remote session bridge refs must define output_index.")
        session_id = payload.get("session_id")
        item_count = payload.get("item_count")
        item_index = payload.get("item_index")
        return cls(
            bridge_key=bridge_key,
            node_id=node_id,
            output_index=int(output_index),
            session_id=(str(session_id) if session_id is not None and str(session_id).strip() else None),
            item_count=int(item_count) if item_count is not None else None,
            item_index=int(item_index) if item_index is not None else None,
        )

    def is_multi_item(self) -> bool:
        """Return whether this ref covers several slot items and selects none of them."""
        return (
            self.item_index is None
            and self.item_count is not None
            and self.item_count > 1
        )

    def split_items(self) -> list["RemoteSessionBridgeRef"]:
        """Return one ref per slot item, each selecting its own item index."""
        if not self.is_multi_item():
            return [self]
        return [
            dataclasses.replace(self, item_index=item_index)
            for item_index in range(int(self.item_count or 0))
        ]

    def select_item(self, value: Any) -> Any:
        """Return the selected slot item from one resolved multi-item bridge value."""
        if self.item_index is None:
            return value
        if not isinstance(value, list | tuple):
            raise RemoteSessionStateError(
                f"Remote session bridge {self.bridge_key!r} selects item {self.item_index} "
                f"but resolved to {type(value).__name__}, not a list of slot items."
            )
        if not 0 <= self.item_index < len(value):
            raise RemoteSessionStateError(
                f"Remote session bridge {self.bridge_key!r} selects item {self.item_index} "
                f"but only {len(value)} items were resolved."
            )
        return value[self.item_index]


def slot_item_count(slot_values: Any, is_list: bool) -> int | None:
    """Return the item count of one ComfyUI output slot that holds several items.

    Returns ``None`` for declared list outputs and single-item slots, whose
    collapsed value is the node's value itself.
    """
    if is_list or not isinstance(slot_values, list) or len(slot_values) <= 1:
        return None
    return len(slot_values)


def split_multi_item_bridge_ref(value: Any) -> list[Any] | None:
    """Expand one multi-item bridge ref (optionally singleton-wrapped) into per-item refs.

    Returns ``None`` when ``value`` is not a multi-item bridge ref.
    """
    candidate = value
    if isinstance(candidate, list) and len(candidate) == 1:
        candidate = candidate[0]
    if (
        not is_remote_session_bridge_ref_payload(candidate)
        or candidate.get("item_count") is None
    ):
        return None
    ref = RemoteSessionBridgeRef.from_payload(candidate)
    if not ref.is_multi_item():
        return None
    return [item_ref.to_payload() for item_ref in ref.split_items()]


@dataclass(frozen=True)
class RemoteSessionBridgeRecord:
    """Replay metadata for one durable remote-only output reference."""

    bridge_key: str
    node_id: str
    output_index: int
    producer_payload: dict[str, Any]
    producer_inputs: dict[str, Any]
    recovery_kind: RemoteSessionBridgeRecoveryKind | None = None
    producer_inputs_retained: bool | None = None
    producer_inputs_object: DurableObjectRef | None = None
    serialized_output: Any | None = None
    serialized_output_object: DurableObjectRef | None = None
    serialized_output_io_type: str | None = None
    rehydration_plan: dict[str, Any] | None = None
    rehydration_plan_io_type: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize this bridge record into a JSON-safe payload mapping."""
        return {
            _REMOTE_SESSION_BRIDGE_RECORD_MARKER: True,
            "bridge_key": self.bridge_key,
            "node_id": self.node_id,
            "output_index": self.output_index,
            "producer_payload": self.producer_payload,
            "producer_inputs": self.producer_inputs,
            "recovery_kind": (
                self.recovery_kind.value if self.recovery_kind is not None else None
            ),
            "producer_inputs_retained": self.producer_inputs_retained,
            "producer_inputs_object": (
                self.producer_inputs_object.to_payload()
                if self.producer_inputs_object is not None
                else None
            ),
            "serialized_output": self.serialized_output,
            "serialized_output_object": (
                self.serialized_output_object.to_payload()
                if self.serialized_output_object is not None
                else None
            ),
            "serialized_output_io_type": self.serialized_output_io_type,
            "rehydration_plan": self.rehydration_plan,
            "rehydration_plan_io_type": self.rehydration_plan_io_type,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "RemoteSessionBridgeRecord":
        """Deserialize a previously serialized bridge record payload."""
        bridge_key = str(payload.get("bridge_key") or "").strip()
        node_id = str(payload.get("node_id") or "").strip()
        if not bridge_key or not node_id:
            raise RemoteSessionStateError(
                "Remote session bridge records must define bridge_key and node_id."
            )
        output_index = payload.get("output_index")
        if output_index is None:
            raise RemoteSessionStateError(
                "Remote session bridge records must define output_index."
            )
        producer_payload = payload.get("producer_payload")
        producer_inputs = payload.get("producer_inputs")
        if not isinstance(producer_payload, Mapping) or not isinstance(producer_inputs, Mapping):
            raise RemoteSessionStateError(
                "Remote session bridge records must define mapping producer_payload and producer_inputs."
            )
        serialized_output_io_type = payload.get("serialized_output_io_type")
        recovery_kind_payload = payload.get("recovery_kind")
        try:
            recovery_kind = (
                RemoteSessionBridgeRecoveryKind(str(recovery_kind_payload))
                if recovery_kind_payload is not None
                and str(recovery_kind_payload).strip()
                else None
            )
        except ValueError as exc:
            raise RemoteSessionStateError(
                f"Unsupported remote session bridge recovery kind {recovery_kind_payload!r}."
            ) from exc
        producer_inputs_retained = payload.get("producer_inputs_retained")
        if producer_inputs_retained is not None and not isinstance(
            producer_inputs_retained,
            bool,
        ):
            raise RemoteSessionStateError(
                "Remote session bridge producer_inputs_retained must be a boolean or null."
            )
        producer_inputs_object_payload = payload.get("producer_inputs_object")
        serialized_output_object_payload = payload.get("serialized_output_object")
        rehydration_plan = payload.get("rehydration_plan")
        rehydration_plan_io_type = payload.get("rehydration_plan_io_type")
        return cls(
            bridge_key=bridge_key,
            node_id=node_id,
            output_index=int(output_index),
            producer_payload=dict(producer_payload),
            producer_inputs=dict(producer_inputs),
            recovery_kind=recovery_kind,
            producer_inputs_retained=producer_inputs_retained,
            producer_inputs_object=(
                DurableObjectRef.from_payload(producer_inputs_object_payload)
                if isinstance(producer_inputs_object_payload, Mapping)
                else None
            ),
            serialized_output=payload.get("serialized_output"),
            serialized_output_object=(
                DurableObjectRef.from_payload(serialized_output_object_payload)
                if isinstance(serialized_output_object_payload, Mapping)
                else None
            ),
            serialized_output_io_type=(
                str(serialized_output_io_type)
                if serialized_output_io_type is not None and str(serialized_output_io_type).strip()
                else None
            ),
            rehydration_plan=(
                dict(rehydration_plan)
                if isinstance(rehydration_plan, Mapping)
                else None
            ),
            rehydration_plan_io_type=(
                str(rehydration_plan_io_type)
                if rehydration_plan_io_type is not None and str(rehydration_plan_io_type).strip()
                else None
            ),
        )


def is_remote_session_handle_payload(payload: Any) -> bool:
    """Return whether one arbitrary value looks like a session-handle payload."""
    return isinstance(payload, Mapping) and bool(payload.get(_REMOTE_SESSION_HANDLE_MARKER))


def is_remote_session_value_ref_payload(payload: Any) -> bool:
    """Return whether one arbitrary value looks like a session-value-ref payload."""
    return isinstance(payload, Mapping) and bool(payload.get(_REMOTE_SESSION_VALUE_REF_MARKER))


def is_remote_session_bridge_ref_payload(payload: Any) -> bool:
    """Return whether one arbitrary value looks like a durable bridge-ref payload."""
    return isinstance(payload, Mapping) and bool(payload.get(_REMOTE_SESSION_BRIDGE_REF_MARKER))


def _canonicalize_bridge_key_value(value: Any) -> Any:
    """Normalize transient session metadata out of one bridge-key value."""
    if isinstance(value, list):
        return [_canonicalize_bridge_key_value(item) for item in value]
    if not isinstance(value, Mapping):
        return value

    if is_remote_session_handle_payload(value):
        return {
            _REMOTE_SESSION_HANDLE_MARKER: True,
            "owner_component_id": value.get("owner_component_id"),
        }
    if is_remote_session_value_ref_payload(value):
        return {
            _REMOTE_SESSION_VALUE_REF_MARKER: True,
            "node_id": value.get("node_id"),
            "output_index": value.get("output_index"),
        }
    if is_remote_session_bridge_ref_payload(value):
        canonical_ref = {
            _REMOTE_SESSION_BRIDGE_REF_MARKER: True,
            "bridge_key": value.get("bridge_key"),
            "node_id": value.get("node_id"),
            "output_index": value.get("output_index"),
        }
        if value.get("item_index") is not None:
            canonical_ref["item_index"] = value.get("item_index")
        return canonical_ref
    return {
        str(key): _canonicalize_bridge_key_value(item)
        for key, item in value.items()
    }


_BRIDGE_KEY_PLACEMENT_FIELDS = frozenset(
    {
        "execution_provider",
        "execution_environment_id",
        "execution_worker_index",
        "execution_location",
        "execution_history_signature",
        "remote_configuration_id",
        "remote_configuration_name",
        "ssh_host_config",
        "custom_nodes_bundle",
        "mapped_lane_placements",
        "capture_remote_outputs",
        "suppress_status_stream",
        "invocation_id",
    }
)
_BRIDGE_KEY_PLACEMENT_PREFIXES = ("colab_", "vast_", "modal_")


def _bridge_key_producer_payload(producer_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Drop which-machine fields so the same work yields the same key anywhere.

    A list component spread over several Colab or Vast runtimes runs its
    bridge-producing part on each of them; their items must find the bridge
    under the key the first runtime reported.
    """
    return {
        key: value
        for key, value in producer_payload.items()
        if key not in _BRIDGE_KEY_PLACEMENT_FIELDS
        and not str(key).startswith(_BRIDGE_KEY_PLACEMENT_PREFIXES)
    }


def stable_session_bridge_key(
    *,
    producer_payload: Mapping[str, Any],
    producer_inputs: Mapping[str, Any],
    node_id: str,
    output_index: int,
) -> str:
    """Return a stable digest for one replayable remote bridge output."""
    canonical_payload = {
        "producer_payload": _canonicalize_bridge_key_value(
            _bridge_key_producer_payload(producer_payload)
        ),
        "producer_inputs": _canonicalize_bridge_key_value(dict(producer_inputs)),
        "node_id": str(node_id),
        "output_index": int(output_index),
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"RSB_{hashlib.sha256(encoded).hexdigest()}"


@dataclass
class _RemoteSessionBucket:
    """Hold the live values cached for one prompt-scoped remote session."""

    handle: RemoteSessionHandle
    values: dict[tuple[str, int], Any] = field(default_factory=dict)
    bridge_values: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


@dataclass
class _RemoteSessionBridgeBucket:
    """Hold one durable bridge record stored for later replay."""

    record: RemoteSessionBridgeRecord
    created_at: float = field(default_factory=time.time)


class InMemoryRemoteSessionStore:
    """Thread-safe in-memory store for remote-only values shared across proxy calls."""

    def __init__(self) -> None:
        """Initialize the empty session store."""
        self._lock = threading.Lock()
        self._sessions: dict[str, _RemoteSessionBucket] = {}

    def ensure_session(self, handle: RemoteSessionHandle) -> RemoteSessionHandle:
        """Create one session bucket when it does not yet exist."""
        with self._lock:
            bucket = self._sessions.get(handle.session_id)
            if bucket is None:
                self._sessions[handle.session_id] = _RemoteSessionBucket(handle=handle)
                logger.info(
                    "Created remote session session_id=%s prompt_id=%s owner_component_id=%s.",
                    handle.session_id,
                    handle.prompt_id,
                    handle.owner_component_id,
                )
                return handle
            logger.info(
                "Reusing remote session session_id=%s prompt_id=%s owner_component_id=%s age_seconds=%.3f value_count=%d.",
                bucket.handle.session_id,
                bucket.handle.prompt_id,
                bucket.handle.owner_component_id,
                max(0.0, time.time() - bucket.created_at),
                len(bucket.values),
            )
            return bucket.handle

    def put_output(
        self,
        handle: RemoteSessionHandle,
        *,
        node_id: str,
        output_index: int,
        value: Any,
    ) -> RemoteSessionValueRef:
        """Store one output value under a prompt-scoped session and return its ref."""
        self.ensure_session(handle)
        ref = RemoteSessionValueRef(
            session_id=handle.session_id,
            node_id=str(node_id),
            output_index=int(output_index),
        )
        with self._lock:
            bucket = self._sessions[handle.session_id]
            value_key = (ref.node_id, ref.output_index)
            replacing_existing = value_key in bucket.values
            bucket.values[value_key] = value
        logger.info(
            "Stored remote session value session_id=%s node_id=%s output_index=%d result=%s value_type=%s total_value_count=%d.",
            ref.session_id,
            ref.node_id,
            ref.output_index,
            "replace" if replacing_existing else "create",
            type(value).__name__,
            len(bucket.values),
        )
        return ref

    def put_bridge_output(
        self,
        handle: RemoteSessionHandle,
        *,
        bridge_key: str,
        node_id: str,
        output_index: int,
        value: Any,
    ) -> RemoteSessionValueRef:
        """Store one bridge value under both its durable key and node output coordinates."""
        ref = self.put_output(
            handle,
            node_id=node_id,
            output_index=output_index,
            value=value,
        )
        normalized_bridge_key = str(bridge_key or "").strip()
        if not normalized_bridge_key:
            raise RemoteSessionStateError("Remote session bridge values must define bridge_key.")
        with self._lock:
            bucket = self._sessions[handle.session_id]
            replacing_existing = normalized_bridge_key in bucket.bridge_values
            bucket.bridge_values[normalized_bridge_key] = value
        logger.info(
            "Stored remote session bridge value session_id=%s bridge_key=%s node_id=%s output_index=%d result=%s bridge_value_count=%d.",
            ref.session_id,
            normalized_bridge_key,
            ref.node_id,
            ref.output_index,
            "replace" if replacing_existing else "create",
            len(bucket.bridge_values),
        )
        return ref

    def get_output(self, ref: RemoteSessionValueRef) -> Any:
        """Return one stored output value or raise when it no longer exists."""
        with self._lock:
            bucket = self._sessions.get(ref.session_id)
            if bucket is None:
                logger.warning(
                    "Remote session lookup missed session_id=%s node_id=%s output_index=%d reason=session-missing.",
                    ref.session_id,
                    ref.node_id,
                    ref.output_index,
                )
                raise RemoteSessionStateError(
                    f"Remote session {ref.session_id!r} was not found."
                )
            value_key = (ref.node_id, ref.output_index)
            if value_key not in bucket.values:
                logger.warning(
                    "Remote session lookup missed session_id=%s node_id=%s output_index=%d reason=value-missing age_seconds=%.3f value_count=%d.",
                    ref.session_id,
                    ref.node_id,
                    ref.output_index,
                    max(0.0, time.time() - bucket.created_at),
                    len(bucket.values),
                )
                raise RemoteSessionStateError(
                    "Remote session value was not found for "
                    f"session_id={ref.session_id!r} node_id={ref.node_id!r} "
                    f"output_index={ref.output_index}."
                )
            logger.info(
                "Resolved remote session value session_id=%s node_id=%s output_index=%d age_seconds=%.3f value_count=%d.",
                ref.session_id,
                ref.node_id,
                ref.output_index,
                max(0.0, time.time() - bucket.created_at),
                len(bucket.values),
            )
            return bucket.values[value_key]

    def try_get_output(self, ref: RemoteSessionValueRef) -> tuple[bool, Any | None]:
        """Return whether a live output exists without logging benign cache misses."""
        with self._lock:
            bucket = self._sessions.get(ref.session_id)
            if bucket is None:
                return False, None
            value_key = (ref.node_id, ref.output_index)
            if value_key not in bucket.values:
                return False, None
            return True, bucket.values[value_key]

    def try_get_bridge_output(
        self,
        handle: RemoteSessionHandle,
        bridge_key: str,
    ) -> tuple[bool, Any | None]:
        """Return whether a bridge-keyed live output exists without falling back to node coordinates."""
        normalized_bridge_key = str(bridge_key or "").strip()
        if not normalized_bridge_key:
            return False, None
        with self._lock:
            bucket = self._sessions.get(handle.session_id)
            if bucket is None:
                return False, None
            if normalized_bridge_key not in bucket.bridge_values:
                return False, None
            return True, bucket.bridge_values[normalized_bridge_key]

    def clear_session(self, handle: RemoteSessionHandle) -> None:
        """Drop one prompt-scoped session and every value stored inside it."""
        with self._lock:
            removed = self._sessions.pop(handle.session_id, None)
        if removed is not None:
            logger.info(
                "Cleared remote session session_id=%s prompt_id=%s owner_component_id=%s age_seconds=%.3f value_count=%d.",
                handle.session_id,
                removed.handle.prompt_id,
                removed.handle.owner_component_id,
                max(0.0, time.time() - removed.created_at),
                len(removed.values),
            )
            return
        logger.warning(
            "Remote session clear skipped session_id=%s prompt_id=%s owner_component_id=%s reason=session-missing.",
            handle.session_id,
            handle.prompt_id,
            handle.owner_component_id,
        )

    def resolve_value(self, value: Any) -> Any:
        """Resolve one possible session reference back into the underlying live value."""
        return self.resolve_value_with_bridges(value)

    def resolve_value_with_bridges(
        self,
        value: Any,
        *,
        target_session_handle: RemoteSessionHandle | None = None,
        bridge_resolver: Callable[[RemoteSessionBridgeRef], Any] | None = None,
        resolution_callback: Callable[[str, Mapping[str, Any]], None] | None = None,
    ) -> Any:
        """Resolve one possible live or durable session reference into the underlying value."""
        if isinstance(value, list):
            return [
                self.resolve_value_with_bridges(
                    item,
                    target_session_handle=target_session_handle,
                    bridge_resolver=bridge_resolver,
                    resolution_callback=resolution_callback,
                )
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                self.resolve_value_with_bridges(
                    item,
                    target_session_handle=target_session_handle,
                    bridge_resolver=bridge_resolver,
                    resolution_callback=resolution_callback,
                )
                for item in value
            )

        if is_remote_session_value_ref_payload(value):
            ref = RemoteSessionValueRef.from_payload(value)
            logger.info(
                "Resolving remote session ref session_id=%s node_id=%s output_index=%d.",
                ref.session_id,
                ref.node_id,
                ref.output_index,
            )
            if resolution_callback is not None:
                resolution_callback(
                    "session-value-hit",
                    {
                        "session_id": ref.session_id,
                        "node_id": ref.node_id,
                        "output_index": ref.output_index,
                    },
                )
            return self.get_output(ref)

        if not is_remote_session_bridge_ref_payload(value):
            if isinstance(value, Mapping):
                return {
                    str(key): self.resolve_value_with_bridges(
                        item,
                        target_session_handle=target_session_handle,
                        bridge_resolver=bridge_resolver,
                        resolution_callback=resolution_callback,
                    )
                    for key, item in value.items()
                }
            return value

        ref = RemoteSessionBridgeRef.from_payload(value)
        logger.info(
            "Resolving remote session bridge ref bridge_key=%s node_id=%s output_index=%d item_index=%s target_session_id=%s source_session_id=%s.",
            ref.bridge_key,
            ref.node_id,
            ref.output_index,
            ref.item_index,
            target_session_handle.session_id if target_session_handle is not None else None,
            ref.session_id,
        )
        return ref.select_item(
            self._resolve_bridge_ref_value(
                ref,
                target_session_handle=target_session_handle,
                bridge_resolver=bridge_resolver,
                resolution_callback=resolution_callback,
            )
        )

    def _resolve_bridge_ref_value(
        self,
        ref: RemoteSessionBridgeRef,
        *,
        target_session_handle: RemoteSessionHandle | None,
        bridge_resolver: Callable[[RemoteSessionBridgeRef], Any] | None,
        resolution_callback: Callable[[str, Mapping[str, Any]], None] | None,
    ) -> Any:
        """Return the whole bridged value from live session caches or the bridge resolver."""
        if target_session_handle is not None:
            found, live_value = self.try_get_bridge_output(target_session_handle, ref.bridge_key)
            if found:
                logger.info(
                    "Resolved remote session bridge ref bridge_key=%s via target session bridge cache session_id=%s.",
                    ref.bridge_key,
                    target_session_handle.session_id,
                )
                if resolution_callback is not None:
                    resolution_callback(
                        "bridge-target-hit",
                        {
                            "bridge_key": ref.bridge_key,
                            "session_id": target_session_handle.session_id,
                            "node_id": ref.node_id,
                            "output_index": ref.output_index,
                        },
                    )
                return live_value
        if ref.session_id:
            source_handle = RemoteSessionHandle(session_id=ref.session_id)
            found, live_value = self.try_get_bridge_output(source_handle, ref.bridge_key)
            if found:
                logger.info(
                    "Resolved remote session bridge ref bridge_key=%s via source session bridge cache session_id=%s.",
                    ref.bridge_key,
                    ref.session_id,
                )
                if resolution_callback is not None:
                    resolution_callback(
                        "bridge-source-hit",
                        {
                            "bridge_key": ref.bridge_key,
                            "session_id": ref.session_id,
                            "node_id": ref.node_id,
                            "output_index": ref.output_index,
                        },
                    )
                return live_value
        if bridge_resolver is None:
            raise RemoteSessionStateError(
                "Remote session bridge value was not found and no bridge_resolver was provided "
                f"for bridge_key={ref.bridge_key!r}."
            )
        logger.info(
            "Rehydrating remote session bridge ref bridge_key=%s into target_session_id=%s.",
            ref.bridge_key,
            target_session_handle.session_id if target_session_handle is not None else None,
        )
        if resolution_callback is not None:
            resolution_callback(
                "bridge-rehydrate",
                {
                    "bridge_key": ref.bridge_key,
                    "target_session_id": (
                        target_session_handle.session_id if target_session_handle is not None else None
                    ),
                    "node_id": ref.node_id,
                    "output_index": ref.output_index,
                },
            )
        return bridge_resolver(ref)


class InMemoryRemoteSessionBridgeStore:
    """Thread-safe in-memory store for durable replay metadata."""

    def __init__(self) -> None:
        """Initialize the empty bridge-record store."""
        self._lock = threading.Lock()
        self._records: dict[str, _RemoteSessionBridgeBucket] = {}

    def put_record(self, record: RemoteSessionBridgeRecord) -> None:
        """Store or replace one durable bridge record."""
        with self._lock:
            replaced = record.bridge_key in self._records
            self._records[record.bridge_key] = _RemoteSessionBridgeBucket(record=record)
        logger.info(
            "Stored remote session bridge record bridge_key=%s node_id=%s output_index=%d result=%s.",
            record.bridge_key,
            record.node_id,
            record.output_index,
            "replace" if replaced else "create",
        )

    def get_record(self, bridge_key: str) -> RemoteSessionBridgeRecord:
        """Return one stored durable bridge record or raise when it does not exist."""
        with self._lock:
            bucket = self._records.get(bridge_key)
        if bucket is None:
            logger.warning(
                "Remote session bridge lookup missed bridge_key=%s reason=record-missing.",
                bridge_key,
            )
            raise RemoteSessionStateError(
                f"Remote session bridge record {bridge_key!r} was not found."
            )
        logger.info(
            "Resolved remote session bridge record bridge_key=%s node_id=%s output_index=%d age_seconds=%.3f.",
            bridge_key,
            bucket.record.node_id,
            bucket.record.output_index,
            max(0.0, time.time() - bucket.created_at),
        )
        return bucket.record


_BRIDGE_KEY_FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,200}$")


class FileRemoteSessionBridgeStore:
    """Disk-backed store for durable remote session bridge records.

    Survives worker process restarts on single-machine SSH/Colab/Vast runtimes
    where no external shared Dict exists.
    """

    def __init__(self, root: Path) -> None:
        """Initialize the file-backed bridge store rooted at ``root``."""
        self.root = root.expanduser().resolve()
        self._lock = threading.Lock()
        self._cache: dict[str, RemoteSessionBridgeRecord] = {}

    def _record_path(self, bridge_key: str) -> Path:
        """Return the safe JSON file path for one validated bridge key."""
        normalized = str(bridge_key).strip()
        if not normalized or not _BRIDGE_KEY_FILENAME_PATTERN.match(normalized):
            raise RemoteSessionStateError(
                f"Invalid remote session bridge key {bridge_key!r}."
            )
        return self.root / f"{normalized}.json"

    def put_record(self, record: RemoteSessionBridgeRecord) -> None:
        """Atomically persist one durable bridge record to disk and cache it."""
        target = self._record_path(record.bridge_key)
        encoded = json.dumps(
            record.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            replaced = target.exists()
            temp_path = target.with_suffix(f".{uuid4().hex}.tmp")
            try:
                temp_path.write_bytes(encoded)
                os.replace(temp_path, target)
            except OSError:
                temp_path.unlink(missing_ok=True)
                raise
            self._cache[record.bridge_key] = record
        logger.info(
            "Persisted remote session bridge record bridge_key=%s node_id=%s output_index=%d result=%s.",
            record.bridge_key,
            record.node_id,
            record.output_index,
            "replace" if replaced else "create",
        )

    def get_record(self, bridge_key: str) -> RemoteSessionBridgeRecord:
        """Return one bridge record from cache or disk, raising when missing."""
        target = self._record_path(bridge_key)
        with self._lock:
            cached = self._cache.get(bridge_key)
        if cached is not None:
            return cached
        try:
            raw_payload = json.loads(target.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.warning(
                "Remote session bridge lookup missed bridge_key=%s reason=file-missing.",
                bridge_key,
            )
            raise RemoteSessionStateError(
                f"Remote session bridge record {bridge_key!r} was not found."
            ) from None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Remote session bridge lookup failed bridge_key=%s error=%s.",
                bridge_key,
                exc,
            )
            raise RemoteSessionStateError(
                f"Remote session bridge record {bridge_key!r} could not be read: {exc}"
            ) from exc
        if not isinstance(raw_payload, Mapping):
            raise RemoteSessionStateError(
                f"Remote session bridge record {bridge_key!r} payload must be a mapping."
            )
        record = RemoteSessionBridgeRecord.from_payload(raw_payload)
        with self._lock:
            self._cache[bridge_key] = record
        logger.info(
            "Resolved remote session bridge record from disk bridge_key=%s node_id=%s output_index=%d.",
            bridge_key,
            record.node_id,
            record.output_index,
        )
        return record
