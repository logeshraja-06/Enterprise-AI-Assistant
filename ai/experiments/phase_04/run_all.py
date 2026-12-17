"""
Execute all 20 standalone Phase 4 educational experiments sequentially
and verify every script exits cleanly.
"""

import pathlib
import subprocess
import sys


def main() -> int:
    exp_dir = pathlib.Path(__file__).resolve().parent
    scripts = sorted(exp_dir.glob("[0-9][0-9]_*.py"))
    print(f"Found {len(scripts)} Phase 4 experiments in {exp_dir}")
    for script in scripts:
        print(f"\n--- Running {script.name} ---")
        proc = subprocess.run([sys.executable, str(script)], check=False)
        if proc.returncode != 0:
            print(f"FAILED: {script.name} exited with {proc.returncode}")
            return proc.returncode
    print(f"\nALL {len(scripts)} PHASE 4 EXPERIMENTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

