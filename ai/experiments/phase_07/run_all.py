"""Sequential runner for all 23 Phase 7 RAG educational experiments."""

from pathlib import Path
import subprocess
import sys

DIR = Path(__file__).resolve().parent


def main() -> None:
    scripts = sorted(p for p in DIR.glob("[0-9][0-9]_*.py"))
    assert len(scripts) == 23, f"Expected 23 scripts, found {len(scripts)}"
    for idx, script in enumerate(scripts, start=1):
        print(f"\n[{idx}/23] Executing {script.name} ...")
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"Experiment {script.name} failed with exit code {res.returncode}")
    print("\nALL 23 PHASE 7 EXPERIMENTS PASSED.")


if __name__ == "__main__":
    main()

