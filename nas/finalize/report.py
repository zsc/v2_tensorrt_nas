from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report_json(path: str | Path, obj: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_report_md(path: str | Path, *, title: str, lines: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "# " + title + "\n\n" + "\n".join(lines) + "\n"
    path.write_text(content, encoding="utf-8")

