"""Read the full-data reference results printed by the six notebooks and write data/full_data.csv."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
OUT = ROOT / "data" / "full_data.csv"

# notebook file-name fragment -> dataset name (check Diabetes130US before Diabetes)
DATASETS = [("Airline", "Airlines"), ("Calorie", "CalorieBurn"), ("CoverType", "CoverType"),
            ("Diabetes130US", "Diabetes130US"), ("Diabetes", "Diabetes"), ("KDD", "KDDCup99")]

LINE = re.compile(
    r"^(Full data(?: \(balanced\))?)\s*:\s*train\s+([\d.]+)\s*±\s*([\d.]+)s\s*\(n=(\d+)\)"
    r"\s*\|\s*acc\s+([\d.]+)%\s*\|\s*log-loss\s+([\d.]+)\s*\|\s*macro-F1\s+([\d.]+)"
    r"\s*\|\s*balanced acc\s+([\d.]+)%\s*$", re.M)


def dataset_of(path):
    for frag, name in DATASETS:
        if frag in path.name:
            return name
    raise SystemExit(f"Cannot map notebook to a dataset: {path.name}")


rows = []
for nb in sorted(NB_DIR.glob("*.ipynb")):
    ds = dataset_of(nb)
    text = ""
    for cell in json.loads(nb.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            for out in cell.get("outputs", []):
                if out.get("output_type") == "stream":
                    text += "".join(out["text"])
    found = LINE.findall(text)
    if len(found) != 2:
        raise SystemExit(f"{nb.name}: expected 2 full-data lines, found {len(found)}")
    for variant, tr, sd, n, acc, ll, f1, bacc in found:
        rows.append(dict(dataset=ds, variant=variant, repeats=int(n), train_s_mean=float(tr),
                         train_s_std=float(sd), acc=float(acc), ll=float(ll), f1=float(f1),
                         bacc=float(bacc)))

df = pd.DataFrame(rows).sort_values(["dataset", "variant"]).reset_index(drop=True)
if len(df) != 12 or df.dataset.nunique() != 6:
    sys.exit(f"Expected 12 rows for 6 datasets, got {len(df)}")
df.to_csv(OUT, index=False)
print(df.to_string(index=False))
print(f"\nSaved {OUT.relative_to(ROOT)} ({len(df)} rows)")
