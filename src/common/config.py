from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict
import yaml

@dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def engine(self) -> str:
        return self.raw["engine"]

    @property
    def experiment_name(self) -> str:
        return self.raw.get("mlflow", {}).get("experiment_name", "default")

    @property
    def run_name(self) -> str:
        return self.raw.get("mlflow", {}).get("run_name", "run")

def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        return Config(raw=yaml.safe_load(f))