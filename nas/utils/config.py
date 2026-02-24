from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    pass


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise ConfigError(
            "PyYAML is required to load .yaml configs. Install with: pip install pyyaml"
        ) from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"Config root must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config not found: {path}")
    if path.suffix in {".yaml", ".yml"}:
        return _load_yaml(path)
    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ConfigError(f"Config root must be an object: {path}")
        return data
    raise ConfigError(f"Unsupported config extension: {path.suffix} ({path})")


def get(cfg: dict[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def require(cfg: dict[str, Any], key: str) -> Any:
    val = get(cfg, key, None)
    if val is None:
        raise ConfigError(f"Missing required config key: {key}")
    return val


@dataclass(frozen=True)
class RunPaths:
    out_dir: Path
    run_name: str

    @property
    def run_dir(self) -> Path:
        return self.out_dir / self.run_name

    def ensure(self) -> "RunPaths":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self


def resolve_run_paths(cfg: dict[str, Any]) -> RunPaths:
    out_dir = Path(get(cfg, "run.out_dir", "outputs"))
    run_name = str(get(cfg, "run.name", "default"))
    return RunPaths(out_dir=out_dir, run_name=run_name).ensure()

