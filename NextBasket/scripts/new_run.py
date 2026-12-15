"""Create a separate run using the frozen retail data, validation baselines and optional starting weights."""
from pathlib import Path
import shutil
import sys

source = Path(__file__).resolve().parents[1]
dest = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else source.with_name("NextBasket-run")
if dest == source or source in dest.parents:
    raise SystemExit("Choose a new directory outside this release.")
dest.mkdir(parents=True, exist_ok=False)
for folder in ["scripts","tests","configs","data/processed/retail","outputs/stage2","outputs/stage3",
               "reports/stage2","reports/stage3","models"]:
    shutil.copytree(source/folder, dest/folder, ignore=shutil.ignore_patterns("__pycache__", ".cache"))
for name in ["data/frozen_manifest.json","reports/retail_summary.json","requirements-research.txt"]:
    shutil.copyfile(source/name, dest/name)
(dest/"reports/error_analysis").mkdir()
print(f"Independent experiment folder created at {dest}")

