"""Gauge type specs: class name -> value range."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class GaugeSpec:
    name: str
    min_value: float
    max_value: float
    unit: str
    direction: Literal["cw", "ccw"] = "cw"

    def __post_init__(self):
        if self.direction not in ("cw", "ccw"):
            raise ValueError(f"{self.name}: direction must be 'cw' or 'ccw', got {self.direction!r}")
        if self.min_value >= self.max_value:
            raise ValueError(f"{self.name}: min_value must be < max_value")


def load_gauges(path: str | Path) -> dict[str, GaugeSpec]:
    """Load gauges.yaml. YAML order is the model's class id order."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out: dict[str, GaugeSpec] = {}
    for name, d in data["gauges"].items():
        out[name] = GaugeSpec(
            name=name,
            min_value=float(d["min_value"]),
            max_value=float(d["max_value"]),
            unit=str(d["unit"]),
            direction=d.get("direction", "cw"),
        )
    return out


def gauges_to_json(gauges: dict[str, GaugeSpec]) -> str:
    return json.dumps([asdict(g) for g in gauges.values()], ensure_ascii=False)
