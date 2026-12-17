"""Sequential runner for all 27 Phase 8 Advanced RAG educational experiments."""

from pathlib import Path
import subprocess
import sys
import time

DIR = Path(__file__).resolve().parent


def main() -> None:
    scripts = sorted(p for p in DIR.glob("[0-9][0-9]_*.py"))
    assert len(scripts) == 27, f"Expected 27 scripts, found {len(scripts)}"
    t_all = time.perf_counter()
    for idx, script in enumerate(scripts, start=1):
        print(f"\n[{idx}/27] Executing {script.name} ...", flush=True)
        res = subprocess.run([sys.executable, str(script)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"Experiment {script.name} failed with exit code {res.returncode}")
    print(f"\nALL 27 PHASE 8 EXPERIMENTS PASSED in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()

