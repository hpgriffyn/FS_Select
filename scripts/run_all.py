"""Rebuild every table and figure from the notebooks and run files, then verify against expected/."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["extract_full_data.py", "consolidate.py", "build_tables.py", "build_time.py",
         "build_cd.py", "verify.py"]

for step in STEPS:
    print(f"\n===== {step} =====", flush=True)
    code = subprocess.call([sys.executable, str(HERE / step)])
    if code != 0:
        raise SystemExit(f"{step} failed (exit code {code})")
print("\nAll steps finished.")
