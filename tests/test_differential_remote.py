"""Compare plain and proxy-rewritten execution over workflow placements."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from differential_test_support import Harness, Prompt, differential_harness, node, placements


def diamond() -> Prompt:
    """Fan out and rejoin, with an independent output on one branch."""
    return {
        "530:12": node("Add", a=10, b=3),
        "2": node("Add", a=["530:12", 0], b=20),
        "3": node("Add", a=["530:12", 0], b=30),
        "4": node("Add", a=["2", 0], b=["3", 0]),
        "5": node("Save", value=["4", 0]),
        "6": node("Save", value=["2", 0]),
    }


def list_boundary(count: int) -> Prompt:
    """Feed a scheduler list to a whole-list consumer."""
    return {
        "1": node("ProduceList", count=count),
        "2": node("Fold", values=["1", 0]),
        "3": node("Save", value=["2", 0]),
    }


def larger_diamond() -> Prompt:
    """Extend the diamond with a longer chain for pairwise sample coverage."""
    prompt = diamond()
    source = "4"
    for target in ("7", "8", "9"):
        prompt[target] = node("Add", a=[source, 0], b=1)
        source = target
    prompt["5"]["inputs"]["value"] = [source, 0]
    return prompt


def image_list() -> Prompt:
    """Send heterogeneous IMAGE values across scheduler boundaries."""
    return {
        "1": node("ProduceList", count=3),
        "2": node("Image", index=["1", 0]),
        "3": node("InspectImages", images=["2", 0]),
        "4": node("Fold", values=["3", 0]),
        "5": node("Save", value=["4", 0]),
    }


WORKFLOWS = {
    "diamond": diamond(),
    "large-diamond": larger_diamond(),
    "images": image_list(),
    "whole-list": list_boundary(3),
    "singleton": list_boundary(1),
    "empty-list": list_boundary(0),
}


@pytest.mark.parametrize("name", WORKFLOWS)
def test_representative_placements(differential_harness: Harness, name: str) -> None:
    """Compare individual nodes, their complements, and the complete graph."""
    prompt = WORKFLOWS[name]
    expected = differential_harness.run(prompt)
    assert expected
    for remote in placements(prompt, exhaustive=False):
        assert differential_harness.run(prompt, remote) == expected, sorted(remote)


@pytest.mark.exhaustive
@pytest.mark.parametrize("name", WORKFLOWS)
def test_exhaustive_placements(differential_harness: Harness, name: str) -> None:
    """Compare every assignment on small workflow graphs."""
    prompt = WORKFLOWS[name]
    expected = differential_harness.run(prompt)
    for remote in placements(prompt, exhaustive=True):
        assert differential_harness.run(prompt, remote) == expected, sorted(remote)


def test_persisted_sampler_cache(differential_harness: Harness) -> None:
    """Restore a latent on a cold worker with a literal None in its ancestry."""
    from differential_test_support import KSampler

    prompt = model_workflow()
    expected = differential_harness.run(prompt)
    marked = frozenset({"1", "2"})
    before = KSampler.calls
    assert differential_harness.run(prompt, marked) == expected == {"4": [23]}
    assert KSampler.calls == before + 1
    assert differential_harness.run(prompt, marked, reuse_cache=True) == expected
    assert KSampler.calls == before + 1


def zipped(count: int, *, explicit: bool) -> Prompt:
    """Build two lists consumed by a scalar node and collected by a local output."""
    prompt = {
        "1": node("ProduceList", count=3),
        "2": node("ProduceList", count=count),
        "3": node("Add", a=["1", 0], b=["2", 0]),
        "4": node("Save", value=["3", 0]),
    }
    if explicit:
        prompt["5"] = {"class_type": "ModalInputChannel", "inputs": {"name": "zipped"}}
        for marker, source, input_name in (("6", "1", "a"), ("7", "2", "b")):
            prompt[marker] = {
                "class_type": "ModalMapInput",
                "inputs": {"value": [source, 0], "channel": ["5", 0]},
            }
            prompt["3"]["inputs"][input_name] = [marker, 0]
    return prompt


@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit-zipped"])
def test_mapped_lists(differential_harness: Harness, explicit: bool) -> None:
    """Preserve scalar list mapping over an implicit or explicitly zipped axis."""
    prompt = zipped(3, explicit=explicit)
    expected = differential_harness.run(prompt)
    marked = frozenset({"3", "6", "7"} if explicit else {"3"})
    assert differential_harness.run(prompt, marked) == expected == {"4": [2, 4, 6]}


def test_unequal_implicit_lists(differential_harness: Harness) -> None:
    """ComfyUI pads a shorter list, while implicit fan-out reports mismatched lengths."""
    prompt = zipped(2, explicit=False)
    assert differential_harness.run(prompt) == {"4": [2, 4, 5]}
    with pytest.raises(AssertionError, match="must all have the same item count"):
        differential_harness.run(prompt, frozenset({"3"}))


def model_workflow() -> Prompt:
    """Produce an opaque model, sample on CPU, and decode its latent."""
    return {
        "1": node("LoadRuntime", value=23),
        "2": node("KSampler", model=["1", 0], bias=None),
        "3": node("Decode", latent=["2", 0]),
        "4": node("Save", value=["3", 0]),
    }


def test_empty_boundary_list(differential_harness: Harness) -> None:
    """A whole-list consumer should receive an empty list across a proxy."""
    prompt = list_boundary(0)
    assert differential_harness.run(prompt) == {"3": [0]}
    assert differential_harness.run(prompt, frozenset({"2"})) == {"3": [0]}


def test_synchronized_model_file(
    differential_harness: Harness,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    settings_module: Any,
    remote_configuration_nodes_module: Any,
) -> None:
    """Read a synchronized file from a separate worker models directory."""
    import cloud_synchronized_files as synchronized
    import folder_paths
    from test_synchronized_folders import _configured_prompt

    local = tmp_path / "controller"
    remote = tmp_path / "worker"
    storage = tmp_path / "storage"
    model = local / "models/differential/value.txt"
    model.parent.mkdir(parents=True)
    model.write_text("42")
    monkeypatch.setattr(folder_paths, "models_dir", str(local / "models"))
    monkeypatch.setattr(synchronized, "_active_comfyui_root", lambda: remote)
    monkeypatch.setattr(
        synchronized, "_resolve_runtime_asset_path", lambda path: str(storage / path.lstrip("/"))
    )
    differential_harness.rewrite_settings = replace(
        settings_module.get_settings(), comfyui_root=local, local_storage_root=storage
    )
    differential_harness.worker_models = remote / "models"
    prompt = _configured_prompt(remote_configuration_nodes_module, "models/differential")
    prompt["99"]["inputs"] = {
        f"configurations.{key}": value for key, value in prompt["99"]["inputs"].items()
    }
    prompt.update({"1": node("ReadFixture"), "2": node("Save", value=["1", 0])})
    for kind in ("ModalConfiguration", "SynchronizeFolder", "RemoteExecutionConfigurator"):
        cls = getattr(remote_configuration_nodes_module, kind)
        monkeypatch.setitem(differential_harness.nodes.NODE_CLASS_MAPPINGS, cls.define_schema().node_id, cls)
    expected = differential_harness.run(prompt)
    assert differential_harness.run(prompt, frozenset({"1"})) == expected == {"2": [42]}
    assert (remote / "models/differential/value.txt").is_symlink()


@pytest.mark.parametrize("linked", [False, True], ids=["single-node", "subgraph"])
def test_rebuild_custom_runtime(differential_harness: Harness, linked: bool) -> None:
    """Restore an opaque runtime object across a cold worker and a local gap."""
    prompt = {
        "1": node("LoadCustom", value=11),
        "2": node("Add", a=["1", 1], b=3),
        "3": node("UseCustom", runtime=["1", 0], bias=["2", 0]),
        "4": node("Save", value=["3", 0]),
    }
    remote = {"1", "3"}
    if linked:
        prompt["5"] = node("Add", a=5, b=6)
        prompt["1"]["inputs"]["value"] = ["5", 0]
        remote.add("5")
    expected = differential_harness.run(prompt)
    assert differential_harness.run(prompt, frozenset(remote)) == expected == {"4": [25]}
    kinds = {
        plan["kind"]
        for record in differential_harness.bridge_records.values()
        if (plan := record.get("rehydration_plan")) is not None
    }
    assert ("subgraph_output" if linked else "single_node_output") in kinds


def test_static_whole_list_with_mapped_axis(differential_harness: Harness) -> None:
    """Keep all broadcast inputs when a static phase feeds mapped work."""
    prompt = {
        "1": node("ProduceList", count=4),
        "2": node("Fold", values=["1", 0]),
        "3": node("ProduceList", count=3),
        "4": {"class_type": "ModalMapInput", "inputs": {"value": ["3", 0]}},
        "5": node("Add", a=["4", 0], b=["2", 0]),
        "6": node("Save", value=["5", 0]),
    }
    expected = differential_harness.run(prompt)
    assert differential_harness.run(prompt, frozenset({"2", "4", "5"})) == expected
    assert expected == {"6": [4322, 4323, 4324]}
    assert any(payload.get("static_phase") for payload in differential_harness.dispatches)


def test_multiple_image_results_per_mapped_item(differential_harness: Harness) -> None:
    """Flatten multiple IMAGE results within each mapped item in input order."""
    prompt = {
        "1": node("ProduceList", count=3),
        "2": {"class_type": "ModalMapInput", "inputs": {"value": ["1", 0]}},
        "3": node("ProduceList", count=["2", 0]),
        "4": node("Image", index=["3", 0]),
        "5": node("InspectImages", images=["4", 0]),
        "6": node("Save", value=["5", 0]),
    }
    expected = differential_harness.run(prompt)
    assert differential_harness.run(prompt, frozenset({"2", "3", "4"})) == expected
    assert expected == {"6": [241, 241, 332, 241, 332, 443]}


@pytest.mark.parametrize(
    "remote",
    [
        pytest.param(
            frozenset({"1"}),
            id="loader-only",
            marks=pytest.mark.xfail(
                strict=True,
                reason="A remote MODEL loader cannot export its runtime model to a local sampler",
            ),
        ),
        pytest.param(frozenset({"2"}), id="sampler-only"),
    ],
)
def test_split_model_placement(differential_harness: Harness, remote: frozenset[str]) -> None:
    """Check whether an opaque model link can cross the host/worker boundary."""
    prompt = model_workflow()
    expected = differential_harness.run(prompt)
    assert differential_harness.run(prompt, remote) == expected
