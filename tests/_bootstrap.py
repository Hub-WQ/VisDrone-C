"""Put the repository root and analysis package on ``sys.path`` for tests."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

for path in (REPO_ROOT, REPO_ROOT / "analysis"):
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)
