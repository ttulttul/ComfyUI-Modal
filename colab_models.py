"""Typed Google Colab GPU catalog and workflow capacity profiles."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

COLAB_DEFAULT_USD_PER_COMPUTE_UNIT = 9.99 / 100.0
COLAB_DEFAULT_IDLE_RETENTION_MINUTES = 30.0
COLAB_MAXIMUM_IDLE_RETENTION_MINUTES = 24.0 * 60.0
COLAB_MAXIMUM_INSTANCES = 8
_PROFILE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_GIB = 1024**3


class ColabTorchSource(str, Enum):
    """Select which PyTorch stack the Colab worker imports."""

    COLAB = "colab"
    PINNED = "pinned"


@dataclass(frozen=True)
class ColabGpuSpec:
    """Describe one Colab accelerator as the planner should see it.

    Colab does not publish compute-unit prices per accelerator; the hourly
    rates are user-measured defaults that the configuration node may override.
    """

    accelerator: str
    display_name: str
    vram_gib: float
    standard_ram_gib: float
    high_mem_ram_gib: float | None
    compute_units_per_hour: float

    def ram_gib(self, high_mem: bool) -> float:
        """Return the system RAM of the selected machine shape."""
        if high_mem and self.high_mem_ram_gib is not None:
            return self.high_mem_ram_gib
        return self.standard_ram_gib

    @property
    def supports_high_mem(self) -> bool:
        """Return whether Colab offers a separate high-RAM shape."""
        return self.high_mem_ram_gib is not None


COLAB_GPU_CATALOG: dict[str, ColabGpuSpec] = {
    "T4": ColabGpuSpec("T4", "NVIDIA T4", 15.0, 12.7, 51.0, 1.2),
    "L4": ColabGpuSpec("L4", "NVIDIA L4", 22.5, 53.0, None, 1.9),
    "A100": ColabGpuSpec("A100", "NVIDIA A100", 40.0, 83.5, 167.0, 5.4),
    "G4": ColabGpuSpec("G4", "NVIDIA RTX PRO 6000", 95.5, 176.0, None, 10.0),
    "H100": ColabGpuSpec("H100", "NVIDIA H100", 80.0, 167.0, None, 18.0),
}
COLAB_GPU_TYPES: tuple[str, ...] = tuple(COLAB_GPU_CATALOG)


def colab_gpu_spec(gpu_type: str) -> ColabGpuSpec:
    """Return the catalog entry for one accelerator, rejecting unknown names."""
    normalized = str(gpu_type or "").strip().upper()
    spec = COLAB_GPU_CATALOG.get(normalized)
    if spec is None:
        raise ValueError(
            f"Unsupported Colab GPU {gpu_type!r}. Supported: "
            f"{', '.join(COLAB_GPU_TYPES)}."
        )
    return spec


@dataclass(frozen=True)
class ColabResourceProfile:
    """Describe one workflow-scoped Colab GPU pool and its spending policy."""

    profile_id: str
    profile_name: str
    gpu_type: str
    high_mem: bool = False
    maximum_instances: int = 1
    idle_retention_seconds: float = COLAB_DEFAULT_IDLE_RETENTION_MINUTES * 60.0
    compute_units_per_hour: float | None = None
    usd_per_compute_unit: float = COLAB_DEFAULT_USD_PER_COMPUTE_UNIT
    torch_source: ColabTorchSource = ColabTorchSource.COLAB

    def __post_init__(self) -> None:
        """Validate scheduler-visible and billing-relevant fields."""
        if not _PROFILE_ID_PATTERN.fullmatch(self.profile_id):
            raise ValueError("Colab profile_id must be a short identifier.")
        if not self.profile_name.strip():
            raise ValueError("Colab profile_name must not be empty.")
        object.__setattr__(self, "gpu_type", colab_gpu_spec(self.gpu_type).accelerator)
        if isinstance(self.maximum_instances, bool) or not (
            1 <= self.maximum_instances <= COLAB_MAXIMUM_INSTANCES
        ):
            raise ValueError(
                f"Colab maximum_instances must be between 1 and "
                f"{COLAB_MAXIMUM_INSTANCES}."
            )
        _require_finite_range(
            self.idle_retention_seconds,
            "idle_retention_seconds",
            maximum=COLAB_MAXIMUM_IDLE_RETENTION_MINUTES * 60.0,
        )
        if self.compute_units_per_hour is not None:
            _require_finite_range(
                self.compute_units_per_hour,
                "compute_units_per_hour",
                exclusive_minimum=True,
            )
        _require_finite_range(self.usd_per_compute_unit, "usd_per_compute_unit")
        object.__setattr__(self, "torch_source", ColabTorchSource(self.torch_source))

    @property
    def spec(self) -> ColabGpuSpec:
        """Return the accelerator catalog entry."""
        return colab_gpu_spec(self.gpu_type)

    @property
    def environment_id(self) -> str:
        """Return the provisional scheduler identity before a session exists."""
        return f"colab:{self.profile_id}"

    @property
    def effective_compute_units_per_hour(self) -> float:
        """Return the configured or catalog compute-unit burn rate."""
        if self.compute_units_per_hour is not None:
            return self.compute_units_per_hour
        return self.spec.compute_units_per_hour

    @property
    def hourly_cost_usd(self) -> float:
        """Return the planner's USD estimate for one running runtime."""
        return self.effective_compute_units_per_hour * self.usd_per_compute_unit

    @property
    def effective_high_mem(self) -> bool:
        """Return whether the high-RAM shape will actually be requested."""
        return self.high_mem and self.spec.supports_high_mem

    @property
    def vram_bytes(self) -> int:
        """Return the usable GPU memory of one runtime."""
        return int(self.spec.vram_gib * _GIB)

    @property
    def ram_bytes(self) -> int:
        """Return the system memory of one runtime."""
        return int(self.spec.ram_gib(self.effective_high_mem) * _GIB)

    def fingerprint(self) -> str:
        """Hash the fields that make one runtime interchangeable with another."""
        payload = {
            "gpu_type": self.gpu_type,
            "high_mem": self.effective_high_mem,
            "torch_source": self.torch_source.value,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_safe_dict(self) -> dict[str, Any]:
        """Return credential-free JSON-compatible profile metadata."""
        payload = asdict(self)
        payload["torch_source"] = self.torch_source.value
        payload["hourly_cost_usd"] = self.hourly_cost_usd
        payload["effective_compute_units_per_hour"] = (
            self.effective_compute_units_per_hour
        )
        return payload


def _require_finite_range(
    value: float,
    field_name: str,
    *,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> None:
    """Require one finite non-negative (or positive) number within bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Colab {field_name} must be a number.")
    if not math.isfinite(value) or value < 0 or (exclusive_minimum and value == 0):
        qualifier = "positive" if exclusive_minimum else "non-negative"
        raise ValueError(f"Colab {field_name} must be a finite {qualifier} number.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Colab {field_name} must be at most {maximum}.")


__all__ = [
    "COLAB_DEFAULT_IDLE_RETENTION_MINUTES",
    "COLAB_DEFAULT_USD_PER_COMPUTE_UNIT",
    "COLAB_GPU_CATALOG",
    "COLAB_GPU_TYPES",
    "COLAB_MAXIMUM_IDLE_RETENTION_MINUTES",
    "COLAB_MAXIMUM_INSTANCES",
    "ColabGpuSpec",
    "ColabResourceProfile",
    "ColabTorchSource",
    "colab_gpu_spec",
]
