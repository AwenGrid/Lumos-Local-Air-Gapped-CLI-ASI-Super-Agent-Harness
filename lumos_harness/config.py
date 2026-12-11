"""Configuration loader and path resolver for the Lumos ASI Harness."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "swarm_config.json"


@dataclass
class HarnessConfig:
    raw: Dict[str, Any]
    root_dir: Path = ROOT_DIR

    @classmethod
    def load(cls, path: Path | str | None = None) -> "HarnessConfig":
        cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(raw=data, root_dir=ROOT_DIR)

    def resolve_path(self, key: str) -> Path:
        raw_val = self.raw["paths"][key]
        p = Path(raw_val)
        return p if p.is_absolute() else (self.root_dir / p)

    @property
    def inference(self) -> Dict[str, Any]:
        return self.raw["inference"]

    @property
    def hardware(self) -> Dict[str, Any]:
        return self.raw["hardware"]

    @property
    def memory(self) -> Dict[str, Any]:
        return self.raw["memory"]

    @property
    def ure_vm(self) -> Dict[str, Any]:
        return self.raw["ure_vm"]

    @property
    def sandbox(self) -> Dict[str, Any]:
        return self.raw["sandbox"]
