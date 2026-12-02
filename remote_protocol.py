"""Length-prefixed binary protocol shared by SSH controller and workers."""

from __future__ import annotations

import json
import struct
from enum import IntEnum
from collections.abc import Iterable
from typing import Any, BinaryIO, Mapping

REMOTE_PROTOCOL_MAGIC = b"CRMTRPC1"
REMOTE_PROTOCOL_VERSION = 1
BOUNDARY_INPUT_SIGNATURES_KEY = "__comfy_modal_boundary_input_signatures__"
COMFY_LIST_INPUT_COUNTS_KEY = "comfy_list_input_counts"
SYNCHRONIZED_FILES_PAYLOAD_KEY = "synchronized_files"
PRIMITIVE_WIDGET_INPUT_TYPES = frozenset({"INT", "FLOAT", "BOOLEAN", "STRING"})
_FRAME_HEADER = struct.Struct(">8sBQ")
_MAX_FRAME_BYTES = 16 * 1024**3


def carry_comfy_list_input_counts(
    source_payload: Mapping[str, Any],
    target_payload: dict[str, Any],
    *,
    excluded_input_names: Iterable[str] = (),
    restrict_to_received: bool = True,
) -> None:
    """Copy empty and multi-item list counts into a derived phase, item, or static payload.

    Only inputs the target actually receives keep their counts. Inputs split per
    mapped item arrive as single items and must lose them, or the remote side
    would expect a whole list where one item arrives.

    Pass ``restrict_to_received=False`` for an intermediate payload whose phases
    declare their own boundary inputs: a phase-only input does not appear in the
    intermediate payload's top-level ``boundary_inputs``.
    """
    target_payload.pop(COMFY_LIST_INPUT_COUNTS_KEY, None)
    counts = source_payload.get(COMFY_LIST_INPUT_COUNTS_KEY)
    if not isinstance(counts, Mapping):
        return
    excluded = {str(name) for name in excluded_input_names}
    excluded.update(_mapped_input_names(source_payload))
    received = {
        str(boundary_input.get("proxy_input_name"))
        for boundary_input in target_payload.get("boundary_inputs") or []
        if isinstance(boundary_input, Mapping)
    }
    kept = {
        str(name): count
        for name, count in counts.items()
        if (str(name) in received or not restrict_to_received)
        and str(name) not in excluded
    }
    if kept:
        target_payload[COMFY_LIST_INPUT_COUNTS_KEY] = kept


def _mapped_input_names(payload: Mapping[str, Any]) -> set[str]:
    """Return proxy input names split per item by explicit Modal Map Inputs."""
    specs = payload.get("mapped_inputs")
    if not isinstance(specs, list) or not specs:
        mapped_input = payload.get("mapped_input")
        specs = [mapped_input] if isinstance(mapped_input, Mapping) else []
    return {
        str(spec.get("proxy_input_name"))
        for spec in specs
        if isinstance(spec, Mapping) and spec.get("proxy_input_name")
    }


class RemoteFrameKind(IntEnum):
    """Identify one frame carried between the controller and a worker."""

    REQUEST = 1
    INPUTS = 2
    PROGRESS = 3
    RESULT = 4
    ERROR = 5
    CANCEL = 6
    ACKNOWLEDGEMENT = 7
    RUNTIME_INFO = 8


class RemoteProtocolError(RuntimeError):
    """Raised when a remote protocol stream is malformed or truncated."""


def encode_frame(kind: RemoteFrameKind, payload: bytes) -> bytes:
    """Encode one complete binary protocol frame."""
    if len(payload) > _MAX_FRAME_BYTES:
        raise RemoteProtocolError(
            f"Remote protocol frame exceeds {_MAX_FRAME_BYTES} bytes."
        )
    return _FRAME_HEADER.pack(REMOTE_PROTOCOL_MAGIC, int(kind), len(payload)) + payload


def write_frame(stream: BinaryIO, kind: RemoteFrameKind, payload: bytes) -> None:
    """Write and flush one complete frame."""
    stream.write(encode_frame(kind, payload))
    stream.flush()


def read_frame(stream: BinaryIO) -> tuple[RemoteFrameKind, bytes] | None:
    """Read one complete frame, returning ``None`` at a clean end of stream."""
    header = _read_exact(stream, _FRAME_HEADER.size, allow_clean_eof=True)
    if header is None:
        return None
    magic, raw_kind, payload_length = _FRAME_HEADER.unpack(header)
    if magic != REMOTE_PROTOCOL_MAGIC:
        raise RemoteProtocolError("Remote protocol frame has an invalid magic value.")
    try:
        kind = RemoteFrameKind(raw_kind)
    except ValueError as exc:
        raise RemoteProtocolError(f"Unknown remote frame kind {raw_kind}.") from exc
    if payload_length > _MAX_FRAME_BYTES:
        raise RemoteProtocolError(
            f"Remote protocol payload length {payload_length} exceeds the safety limit."
        )
    payload = _read_exact(stream, payload_length, allow_clean_eof=False)
    if payload is None:
        raise RemoteProtocolError("Remote protocol payload was truncated.")
    return kind, payload


def encode_json_frame(kind: RemoteFrameKind, payload: Mapping[str, Any]) -> bytes:
    """Encode one canonical JSON protocol frame."""
    serialized = json.dumps(
        dict(payload),
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return encode_frame(kind, serialized)


def decode_json_payload(payload: bytes) -> dict[str, Any]:
    """Decode one protocol JSON payload into a mapping."""
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemoteProtocolError("Remote protocol JSON payload is invalid.") from exc
    if not isinstance(decoded, dict):
        raise RemoteProtocolError("Remote protocol JSON payload must be an object.")
    return decoded


def _read_exact(
    stream: BinaryIO,
    length: int,
    *,
    allow_clean_eof: bool,
) -> bytes | None:
    """Read exactly ``length`` bytes from a binary stream."""
    if length == 0:
        return b""
    chunks: list[bytes] = []
    remaining = length
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            if allow_clean_eof and remaining == length:
                return None
            raise RemoteProtocolError(
                f"Remote protocol stream ended with {remaining} bytes outstanding."
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
