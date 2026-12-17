"""Shared helper utilities for Phase 7 educational experiments."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def print_concept_guide(
    exp_num: str,
    title: str,
    meaning: str,
    why_needed: str,
    how_it_works: str,
    manual_impl: str,
    common_mistakes: str,
    limitations: str,
    execution_mode: str = "REAL_MODEL_EXECUTION",
) -> None:
    print("=" * 72)
    print(f"PHASE 7 EXPERIMENT {exp_num}: {title}")
    print(f"Execution Mode : {execution_mode}")
    print("-" * 72)
    print(f"What It Means  : {meaning}")
    print(f"Why Needed     : {why_needed}")
    print(f"How It Works   : {how_it_works}")
    print(f"Manual Impl    : {manual_impl}")
    print(f"Common Mistakes: {common_mistakes}")
    print(f"Limitations    : {limitations}")
    print("-" * 72)

