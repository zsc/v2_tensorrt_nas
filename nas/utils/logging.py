from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def log_kv(**kwargs: Any) -> None:
    msg = " ".join(f"{k}={v}" for k, v in kwargs.items())
    print(msg, file=sys.stdout, flush=True)


@dataclass
class JsonlLogger:
    path: Path

    def write(self, obj: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

