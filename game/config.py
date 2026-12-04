"""Paths and version."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def version_info() -> dict:
    try:
        return json.loads((ROOT / "version.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


VERSION = version_info().get("version", "0.0.0")
