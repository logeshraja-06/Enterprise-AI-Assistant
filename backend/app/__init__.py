"""Backend application package.

Ensures the monorepo root is available on sys.path so `import ai...`
works consistently regardless of whether Uvicorn or Pytest is invoked
from `backend/` or the repository root.
"""

from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
