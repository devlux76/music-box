from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict


def base_versions() -> Dict[str, str]:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    if sys.platform == "darwin":
        info["macos"] = platform.mac_ver()[0]
    return info


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Timer:
    """Collects how long each stage took, in seconds."""

    def __init__(self):
        self.stages: Dict[str, float] = {}
        self._name = None
        self._start = 0.0
        self.t0 = time.perf_counter()

    def start(self, name: str) -> None:
        self.stop()
        self._name, self._start = name, time.perf_counter()

    def stop(self) -> None:
        if self._name is not None:
            self.stages[self._name] = round(time.perf_counter() - self._start, 3)
            self._name = None

    def total(self) -> float:
        self.stop()
        return round(time.perf_counter() - self.t0, 3)

    def summary(self) -> Dict[str, float]:
        """Every stage plus the total; stops the running stage first."""
        total = self.total()
        return {**self.stages, "total": total}
