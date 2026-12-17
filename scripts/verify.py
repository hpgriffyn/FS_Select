"""Compare every CSV in data/ with the reference copy in expected/ (numbers within 1e-6)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, EXP = ROOT / "data", ROOT / "expected"

files = sorted(p.name for p in EXP.glob("*.csv"))
if not files:
    raise SystemExit("expected/ has no CSV files")
bad = 0
for name in files:
    got_path = DATA / name
    if not got_path.exists():
        print(f"MISSING  {name}")
        bad += 1
        continue
    a, b = pd.read_csv(got_path), pd.read_csv(EXP / name)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        print(f"SHAPE    {name}")
        bad += 1
        continue
    ok = True
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            ok &= bool(np.allclose(a[c], b[c], rtol=1e-6, atol=1e-9, equal_nan=True))
        else:
            ok &= bool((a[c].astype(str) == b[c].astype(str)).all())
    print(f"{'ok      ' if ok else 'DIFFERS '} {name}")
    bad += not ok
if bad:
    sys.exit(f"{bad} file(s) do not match expected/")
print(f"All {len(files)} files match expected/.")
