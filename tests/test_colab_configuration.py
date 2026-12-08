"""Tests for Google Colab profiles, the configuration node, CLI, and SSH transport."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest


def _profile(colab_models_module: Any, **overrides: Any) -> Any:
    """Return one representative Colab profile."""
    values: dict[str, Any] = {
        "profile_id": "12",
        "profile_name": "colab-l4",
        "gpu_type": "L4",
    }
    values.update(overrides)
    return colab_models_module.ColabResourceProfile(**values)


def test_profile_prices_catalog_rate_and_honors_overrides(
    colab_models_module: Any,
) -> None:
    """Hourly cost is compute units per hour times the configured unit price."""
    default = _profile(colab_models_module)
    overridden = _profile(
        colab_models_module,
        compute_units_per_hour=4.0,
        usd_per_compute_unit=0.5,
    )

    assert default.hourly_cost_usd == pytest.approx(1.9 * 0.0999)
    assert overridden.hourly_cost_usd == pytest.approx(2.0)
    assert default.environment_id == "colab:12"
    assert default.vram_bytes == int(22.5 * 1024**3)


def test_high_mem_only_applies_to_accelerators_with_a_second_shape(
    colab_models_module: Any,
) -> None:
    """L4 has one shape, so requesting high RAM must not change its identity."""
    l4 = _profile(colab_models_module, high_mem=True)
    a100 = _profile(colab_models_module, gpu_type="a100", high_mem=True)

    assert l4.effective_high_mem is False
    assert l4.fingerprint() == _profile(colab_models_module).fingerprint()
    assert a100.gpu_type == "A100"
    assert a100.effective_high_mem is True
    assert a100.ram_bytes == int(167.0 * 1024**3)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"gpu_type": "V100"}, "Unsupported Colab GPU"),
        ({"maximum_instances": 0}, "maximum_instances"),
        ({"compute_units_per_hour": 0.0}, "compute_units_per_hour"),
        ({"idle_retention_seconds": float("inf")}, "idle_retention_seconds"),
    ],
)
def test_profile_rejects_invalid_values(
    colab_models_module: Any,
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Invalid workflow values fail before any runtime is allocated."""
    with pytest.raises(ValueError, match=message):
        _profile(colab_models_module, **overrides)


def test_configuration_node_schema_defaults(
    remote_configuration_nodes_module: Any,
) -> None:
    """The node exposes GPU, pool size, and retention with advanced cost controls."""
    schema = remote_configuration_nodes_module.ColabConfiguration.define_schema()
    defaults = {item.id: item.default for item in schema.inputs}
    advanced = {item.id for item in schema.inputs if getattr(item, "advanced", False)}

    assert schema.node_id == "ColabRemoteConfiguration"
    assert schema.display_name == "Google Colab Configuration"
    assert defaults["gpu_type"] == "L4"
    assert defaults["instance_count"] == 1
    assert defaults["idle_retention_minutes"] == 30.0
    assert defaults["compute_units_per_hour"] == "Auto"
    assert advanced == {
        "high_mem",
        "compute_units_per_hour",
        "usd_per_compute_unit",
        "torch_source",
    }


def test_configuration_from_inputs_builds_profile(
    remote_configuration_nodes_module: Any,
    execution_environments_module: Any,
) -> None:
    """Widget values convert to a typed capacity configuration."""
    configuration = remote_configuration_nodes_module.colab_configuration_from_inputs(
        "7",
        {
            "configuration_name": "colab-a100",
            "gpu_type": "A100",
            "instance_count": 2,
            "idle_retention_minutes": 10.0,
            "high_mem": True,
            "compute_units_per_hour": "6.5",
            "usd_per_compute_unit": 0.0,
            "torch_source": "pinned",
        },
    )

    assert configuration.provider is execution_environments_module.ExecutionProvider.COLAB
    assert configuration.capacity_limit == 2
    assert configuration.profile.idle_retention_seconds == 600.0
    assert configuration.profile.compute_units_per_hour == 6.5
    assert configuration.profile.hourly_cost_usd == 0.0
    assert configuration.profile.torch_source.value == "pinned"
    assert configuration.to_safe_dict()["colab"]["gpu_type"] == "A100"


def test_configuration_rejects_non_numeric_compute_unit_rate(
    remote_configuration_nodes_module: Any,
) -> None:
    """A typo in the rate must not silently fall back to the catalog."""
    with pytest.raises(ValueError, match="Auto or a positive number"):
        remote_configuration_nodes_module.colab_configuration_from_inputs(
            "7",
            {"compute_units_per_hour": "fast"},
        )


def test_configurator_compiles_connected_colab_node(
    remote_configuration_nodes_module: Any,
) -> None:
    """Queue-time compilation recognizes the Colab configuration class."""
    prompt = {
        "1": {
            "class_type": "ColabRemoteConfiguration",
            "inputs": {"configuration_name": "colab", "gpu_type": "T4"},
        },
        "2": {
            "class_type": "RemoteExecutionConfigurator",
            "inputs": {"configurations.configuration_0": ["1", 0]},
        },
    }

    configuration_set = remote_configuration_nodes_module.compile_remote_configuration_set(
        prompt
    )

    assert configuration_set is not None
    (configuration,) = configuration_set.capacity_configurations
    assert configuration.profile.gpu_type == "T4"
    assert "ColabRemoteConfiguration" in (
        remote_configuration_nodes_module.REMOTE_CONFIGURATION_NODE_IDS
    )


def test_parse_session_listing_reads_named_and_orphaned_sessions(
    colab_cli_module: Any,
) -> None:
    """`colab sessions` output maps to typed listings."""
    output = (
        "[comfy-a-s0-abc123] gpu-l4-s-xyz | Hardware: L4 | Shape: Standard | "
        "Variant: GPU\n"
        "[?] gpu-t4-s-orphan | Hardware: T4 | Shape: Standard | Variant: GPU\n"
        "[colab] No active sessions found on server.\n"
    )

    listings = colab_cli_module.parse_session_listing(output)

    assert [(item.name, item.endpoint, item.hardware) for item in listings] == [
        ("comfy-a-s0-abc123", "gpu-l4-s-xyz", "L4"),
        (None, "gpu-t4-s-orphan", "T4"),
    ]


class _RecordingRun:
    """Record Colab CLI subprocess calls and return scripted results."""

    def __init__(self, *results: subprocess.CompletedProcess[str]) -> None:
        """Queue the results returned by successive calls."""
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Record one invocation."""
        self.calls.append({"argv": argv, **kwargs})
        return self.results.pop(0)


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> Any:
    """Return one completed CLI process."""
    return subprocess.CompletedProcess([], returncode, stdout=stdout, stderr=stderr)


def _cli(colab_cli_module: Any, run: _RecordingRun, **kwargs: Any) -> Any:
    """Return a ColabCli backed by a recording subprocess runner."""
    return colab_cli_module.ColabCli(
        binary=Path("/opt/bin/colab"),
        run_subprocess=run,
        **kwargs,
    )


def test_create_session_passes_gpu_and_global_options(colab_cli_module: Any) -> None:
    """Allocation forwards the accelerator and keeps global auth/config options."""
    run = _RecordingRun(_completed())
    cli = _cli(
        colab_cli_module,
        run,
        auth_mode="adc",
        config_path=Path("/tmp/colab-sessions.json"),
    )

    cli.create_session("comfy-pool-s0-abc123", gpu_type="A100", high_mem=True)

    assert run.calls[0]["argv"] == [
        "/opt/bin/colab",
        "--auth",
        "adc",
        "--config",
        "/tmp/colab-sessions.json",
        "new",
        "-s",
        "comfy-pool-s0-abc123",
        "--gpu",
        "A100",
        "--high-mem",
    ]


def test_allocation_refusal_is_classified_as_capacity_error(
    colab_cli_module: Any,
) -> None:
    """A refused allocation is distinguishable from a broken CLI."""
    run = _RecordingRun(
        _completed(1, stderr="[colab] Allocation refused (precondition failed).")
    )

    with pytest.raises(colab_cli_module.ColabCapacityUnavailableError):
        _cli(colab_cli_module, run).create_session(
            "comfy-pool-s0-abc123",
            gpu_type="H100",
            high_mem=False,
        )


def test_stop_session_tolerates_already_released_runtime(colab_cli_module: Any) -> None:
    """Stopping a vanished session reports False rather than failing cleanup."""
    run = _RecordingRun(_completed(1, stderr="[colab] Session 'x' not found."))

    assert _cli(colab_cli_module, run).stop_session("comfy-pool-s0-abc123") is False


def test_keep_alive_executes_trivial_kernel_code(colab_cli_module: Any) -> None:
    """Keepalive pipes a no-op statement to `colab exec`."""
    run = _RecordingRun(_completed())

    _cli(colab_cli_module, run).keep_alive("comfy-pool-s0-abc123")

    assert run.calls[0]["argv"][-3:] == ["exec", "-s", "comfy-pool-s0-abc123"]
    assert run.calls[0]["input"] == "pass\n"


def test_session_names_reject_shell_metacharacters(colab_cli_module: Any) -> None:
    """Session names are embedded in ProxyCommand strings and must stay inert."""
    with pytest.raises(ValueError):
        colab_cli_module.validate_colab_session_name("comfy;rm -rf /")


def test_resolve_binary_reports_installation_hint(
    colab_cli_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing CLI explains how to install it."""
    monkeypatch.setattr(colab_cli_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(colab_cli_module.Path, "home", lambda: tmp_path)

    with pytest.raises(colab_cli_module.ColabCliError, match="uv tool install"):
        colab_cli_module.resolve_colab_binary({})


def test_ssh_runner_bridges_through_colab_proxy_with_multiplexing(
    colab_cli_module: Any,
    colab_ssh_module: Any,
    tmp_path: Path,
) -> None:
    """Every command shares one ControlMaster bridge and loads the worker env."""
    identity = tmp_path / "id_ed25519.pub"
    identity.write_text("ssh-ed25519 AAAA test\n", encoding="utf-8")
    (tmp_path / "id_ed25519").write_text("private", encoding="utf-8")
    runner = colab_ssh_module.colab_ssh_runner(
        session_name="comfy-pool-s0-abc123",
        colab_cli=_cli(colab_cli_module, _RecordingRun()),
        user_directory=tmp_path,
        identity_file=identity,
    )

    command = runner.command(("python", "-m", "remote.ssh_worker", "runtime-info"))
    options = [command[index + 1] for index, value in enumerate(command) if value == "-o"]

    assert (
        "ProxyCommand=/opt/bin/colab ssh --proxy-mode -s comfy-pool-s0-abc123 -i "
        f"{identity}"
    ) in options
    assert "ControlMaster=auto" in options
    assert "HostKeyAlias=colab-comfy-pool-s0-abc123" in options
    assert command[command.index("-i") + 1] == str(tmp_path / "id_ed25519")
    assert command[-2] == "root@colab-comfy-pool-s0-abc123"
    assert command[-1] == (
        "if [ -f /opt/comfy-remote/colab-env.sh ]; then . "
        "/opt/comfy-remote/colab-env.sh; fi; exec python -m remote.ssh_worker "
        "runtime-info"
    )
