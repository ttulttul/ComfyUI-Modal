"""Live ComfyUI bench-testing harness using COMFYUI_MODAL_USE_REMOTE_FIXTURES=1.

Launches an isolated ephemeral ComfyUI server on a free port (--cpu, temp dirs),
submits synthetic multi-environment workflows to /modal/queue_prompt, verifies
execution timing, dynamic lane joining, and outputs, and tears down cleanly.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _free_port() -> int:
    """Reserve and return an available localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(base_url: str, timeout_seconds: float = 45.0) -> None:
    """Poll ComfyUI /system_stats until the server responds."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/system_stats", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Bench ComfyUI server at {base_url} did not start within {timeout_seconds}s")


def _queue_and_wait(
    base_url: str,
    prompt: dict[str, Any],
    workflow: dict[str, Any],
    *,
    timeout_seconds: float = 60.0,
) -> tuple[float, float, dict[str, Any]]:
    """Submit one prompt to /modal/queue_prompt and wait for completion in /history."""
    payload = {
        "prompt": prompt,
        "extra_data": {"extra_pnginfo": {"workflow": workflow}},
    }
    req = urllib.request.Request(
        f"{base_url}/modal/queue_prompt",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            resp_data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"/modal/queue_prompt HTTP {exc.code}: {body}") from exc
    queue_elapsed = time.monotonic() - t0
    prompt_id = str(resp_data["prompt_id"])

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{base_url}/history/{prompt_id}", timeout=5) as resp:
            history = json.loads(resp.read())
        if prompt_id in history:
            total_elapsed = time.monotonic() - t0
            entry = history[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") != "success":
                errors = [
                    msg[1]
                    for msg in status.get("messages", [])
                    if isinstance(msg, list) and msg and msg[0] == "execution_error"
                ]
                raise RuntimeError(f"Workflow {prompt_id} failed: {errors}")
            return queue_elapsed, total_elapsed, entry
        time.sleep(0.25)
    raise TimeoutError(f"Workflow {prompt_id} did not finish within {timeout_seconds}s")


def _ssh_and_slow_colab_workflow() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a synthetic SSH + 2-slot Colab workflow using built-in ComfyUI nodes."""
    prompt: dict[str, Any] = {
        "10": {
            "class_type": "SshRemoteConfiguration",
            "inputs": {
                "environment_id": "lambda",
                "display_name": "lambda · RTX 4090",
                "ssh_target": "lambda",
                "cost_usd_per_hour": "Unknown",
                "maximum_workers": 1,
                "reserve_vram_gb": 0.0,
                "tags": "",
                "docker_env_file": "",
            },
        },
        "11": {
            "class_type": "ColabRemoteConfiguration",
            "inputs": {
                "configuration_name": "colab-g4",
                "gpu_type": "G4",
                "instance_count": 2,
                "idle_retention_minutes": 20,
                "high_mem": True,
                "compute_units_per_hour": "Auto",
                "usd_per_compute_unit": 0.0,
                "torch_source": "colab",
            },
        },
        "12": {
            "class_type": "RemoteExecutionConfigurator",
            "inputs": {
                "configurations.configuration_0": ["10", 0],
                "configurations.configuration_1": ["11", 0],
            },
        },
        "20": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 64, "height": 64, "batch_size": 1},
        },
        "21": {
            "class_type": "LatentUpscale",
            "inputs": {
                "samples": ["20", 0],
                "upscale_method": "nearest-exact",
                "width": 128,
                "height": 128,
                "crop": "disabled",
            },
        },
    }
    workflow: dict[str, Any] = {
        "nodes": [
            {"id": 10, "type": "SshRemoteConfiguration", "properties": {}},
            {"id": 11, "type": "ColabRemoteConfiguration", "properties": {}},
            {"id": 12, "type": "RemoteExecutionConfigurator", "properties": {}},
            {"id": 20, "type": "EmptyLatentImage", "properties": {"is_modal_remote": True}},
            {"id": 21, "type": "LatentUpscale", "properties": {"is_modal_remote": True}},
        ]
    }
    return prompt, workflow


def _prod_like_32_item_mapped_workflow() -> tuple[dict[str, Any], dict[str, Any]]:
    """Emulate production: 1 SSH + 2 Colab configs (4x G4 + 4x L4) + 32-item ModalMapInput."""
    prompt: dict[str, Any] = {
        "10": {
            "class_type": "SshRemoteConfiguration",
            "inputs": {
                "environment_id": "lambda",
                "display_name": "lambda · RTX 4090",
                "ssh_target": "lambda",
                "cost_usd_per_hour": "Unknown",
                "maximum_workers": 1,
                "reserve_vram_gb": 0.0,
                "tags": "",
                "docker_env_file": "",
            },
        },
        "11": {
            "class_type": "ColabRemoteConfiguration",
            "inputs": {
                "configuration_name": "colab-g4",
                "gpu_type": "G4",
                "instance_count": 4,
                "idle_retention_minutes": 20,
                "high_mem": True,
                "compute_units_per_hour": "Auto",
                "usd_per_compute_unit": 0.0,
                "torch_source": "colab",
            },
        },
        "12": {
            "class_type": "ColabRemoteConfiguration",
            "inputs": {
                "configuration_name": "colab-l4",
                "gpu_type": "L4",
                "instance_count": 4,
                "idle_retention_minutes": 20,
                "high_mem": True,
                "compute_units_per_hour": "Auto",
                "usd_per_compute_unit": 0.0,
                "torch_source": "colab",
            },
        },
        "13": {
            "class_type": "RemoteExecutionConfigurator",
            "inputs": {
                "configurations.configuration_0": ["10", 0],
                "configurations.configuration_1": ["11", 0],
                "configurations.configuration_2": ["12", 0],
            },
        },
        "20": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 64, "height": 64, "batch_size": 32},
        },
        "21": {
            "class_type": "ModalMapInput",
            "inputs": {"value": ["20", 0]},
        },
        "22": {
            "class_type": "LatentUpscale",
            "inputs": {
                "samples": ["21", 0],
                "upscale_method": "nearest-exact",
                "width": 128,
                "height": 128,
                "crop": "disabled",
            },
        },
        "23": {
            "class_type": "SaveLatent",
            "inputs": {
                "samples": ["22", 0],
                "filename_prefix": "bench_mapped",
            },
        },
    }
    workflow: dict[str, Any] = {
        "nodes": [
            {"id": 10, "type": "SshRemoteConfiguration", "properties": {}},
            {"id": 11, "type": "ColabRemoteConfiguration", "properties": {}},
            {"id": 12, "type": "ColabRemoteConfiguration", "properties": {}},
            {"id": 13, "type": "RemoteExecutionConfigurator", "properties": {}},
            {"id": 20, "type": "EmptyLatentImage", "properties": {}},
            {"id": 21, "type": "ModalMapInput", "properties": {}},
            {"id": 22, "type": "LatentUpscale", "properties": {"is_modal_remote": True}},
            {"id": 23, "type": "SaveLatent", "properties": {}},
        ]
    }
    return prompt, workflow


def main() -> int:
    """Launch bench ComfyUI with remote fixtures and run acceptance scenarios."""
    comfyui_root = Path(os.environ.get("COMFYUI_ROOT", str(Path.home() / "git" / "ComfyUI"))).resolve()
    python_bin = comfyui_root / ".venv" / "bin" / "python"
    if not python_bin.exists():
        raise SystemExit(f"ComfyUI venv python not found at {python_bin}")

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    fixture_config = {
        "colab_slot_delays": {
            "11:0": 0.6,
            "11:1": 1.2,
            "11:2": 1.8,
            "11:3": 2.4,
            "12:0": 0.9,
            "12:1": 0.4,
            "12:2": 2.1,
            "12:3": 2.8,
        },
        "colab_slot_failures": ["12:1"],
        "ssh_sync_delay": 0.05,
        "colab_sync_delay": 0.05,
        "execution_delay": 0.15,
    }

    with tempfile.TemporaryDirectory(prefix="comfy-modal-bench-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for sub in ("output", "temp", "user"):
            (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        log_path = tmp_path / "bench_comfyui.log"
        env = os.environ.copy()
        env["COMFY_MODAL_EXECUTION_MODE"] = "remote"
        env["COMFYUI_MODAL_USE_REMOTE_FIXTURES"] = "1"
        env["COMFYUI_MODAL_FIXTURE_CONFIG"] = json.dumps(fixture_config)
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            str(python_bin),
            str(comfyui_root / "main.py"),
            "--listen", "127.0.0.1",
            "--port", str(port),
            "--cpu",
            "--disable-auto-launch",
            "--whitelist-custom-nodes", "ComfyUI-Modal",
            "--base-directory", str(comfyui_root),
            "--output-directory", str(tmp_path / "output"),
            "--temp-directory", str(tmp_path / "temp"),
            "--user-directory", str(tmp_path / "user"),
        ]
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        try:
            _wait_for_server(base_url)
            print(f"[bench] ComfyUI up at {base_url}")

            prompt, workflow = _ssh_and_slow_colab_workflow()
            queue_s, total_s, _entry = _queue_and_wait(base_url, prompt, workflow)
            print(
                f"[bench] PASS ssh+slow-colab: queue_elapsed={queue_s:.2f}s total_elapsed={total_s:.2f}s"
            )

            mapped_prompt, mapped_workflow = _prod_like_32_item_mapped_workflow()
            m_queue_s, m_total_s, _m_entry = _queue_and_wait(
                base_url, mapped_prompt, mapped_workflow
            )
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            env_counts: dict[str, int] = {}
            for line in log_text.splitlines():
                if "Fixture remote executor running component=" in line and "environment=" in line:
                    env_name = line.split("environment=", 1)[1].rstrip(".")
                    env_counts[env_name] = env_counts.get(env_name, 0) + 1
            print(
                f"[bench] PASS prod-like-32-mapped: queue_elapsed={m_queue_s:.2f}s "
                f"total_elapsed={m_total_s:.2f}s envs_used={env_counts}"
            )
            if sum(env_counts.values()) < 32:
                raise RuntimeError(
                    f"Expected at least 32 remote executions, got {env_counts}"
                )
            if m_queue_s >= 2.0:
                raise RuntimeError(
                    f"Expected queue_elapsed < 2.0s (first-ready), got {m_queue_s:.2f}s"
                )
            return 0
        except Exception as exc:
            print(f"[bench] FAIL: {exc}", file=sys.stderr)
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            print("\n".join(tail), file=sys.stderr)
            return 1
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
