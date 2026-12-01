"""Deliver ComfyUI list boundary inputs to remote nodes as real lists.

The host proxy is an ``INPUT_IS_LIST`` node, so it sees every input as a list
of scheduler items. When an input holds zero or several items, the proxy records
its item count in the payload. The cloud injects such values into the remote
prompt as a :class:`ComfyListInput` constant. ComfyUI's ``get_input_data``
normally wraps every constant as ``[value]``, which would hand an
``INPUT_IS_LIST`` node ``[[item, item, ...]]``; the wrapper installed here
expands the marker back into the item list, exactly as if the value had come
from an upstream node with a list output.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

_GET_INPUT_DATA_WRAPPER_LOCK = threading.Lock()
_LIST_INPUT_PLACEHOLDER = "__comfy_modal_list_input__"


class ComfyListInput(list[Any]):
    """Prompt constant holding zero or several scheduler items for one node input."""


def comfy_list_input_count(counts: Any, proxy_input_name: str) -> int | None:
    """Return the recorded scheduler list count for one proxy input, if any."""
    if not isinstance(counts, Mapping):
        return None
    count = counts.get(proxy_input_name)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0 or count == 1:
        return None
    return count


def as_comfy_list_input(
    value: Any,
    *,
    proxy_input_name: str,
    expected_count: int | None,
) -> ComfyListInput | None:
    """Return `value` as a list marker when it matches its recorded item count."""
    if expected_count is None:
        return None
    if not isinstance(value, list) or len(value) != expected_count:
        logger.warning(
            "Boundary input %s was recorded as a %d-item ComfyUI list but resolved to %s; "
            "injecting it as a single value.",
            proxy_input_name,
            expected_count,
            f"a {len(value)}-item list" if isinstance(value, list) else type(value).__name__,
        )
        return None
    return ComfyListInput(value)


def _split_list_inputs(
    inputs: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, ComfyListInput]]:
    """Replace list markers with a non-link placeholder and return the markers."""
    list_inputs = {
        str(name): value
        for name, value in inputs.items()
        if isinstance(value, ComfyListInput)
    }
    if not list_inputs:
        return dict(inputs), {}
    placeholder_inputs = {
        name: (_LIST_INPUT_PLACEHOLDER if name in list_inputs else value)
        for name, value in inputs.items()
    }
    return placeholder_inputs, list_inputs


def _wrap_get_input_data(original: Callable[..., Any]) -> Callable[..., Any]:
    """Return a `get_input_data` that expands list markers into scheduler lists."""

    def get_input_data(inputs: Any, *args: Any, **kwargs: Any) -> Any:
        """Delegate to ComfyUI, then substitute the items of each list marker."""
        if not isinstance(inputs, Mapping):
            return original(inputs, *args, **kwargs)
        placeholder_inputs, list_inputs = _split_list_inputs(inputs)
        if not list_inputs:
            return original(inputs, *args, **kwargs)
        result = original(placeholder_inputs, *args, **kwargs)
        input_data_all = result[0]
        for name, items in list_inputs.items():
            if name in input_data_all:
                input_data_all[name] = list(items)
        return result

    get_input_data._comfy_modal_list_inputs = True  # type: ignore[attr-defined]
    return get_input_data


def install_list_input_expansion(execution: Any) -> None:
    """Patch ComfyUI's execution module once so list markers reach nodes as lists."""
    with _GET_INPUT_DATA_WRAPPER_LOCK:
        original = getattr(execution, "get_input_data", None)
        if original is None:
            raise RuntimeError(
                "The ComfyUI execution module does not expose get_input_data."
            )
        if getattr(original, "_comfy_modal_list_inputs", False):
            return
        execution.get_input_data = _wrap_get_input_data(original)
        logger.info("Installed ComfyUI list-input expansion for remote boundary inputs.")
