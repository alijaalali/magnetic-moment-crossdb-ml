import json
import os
from pathlib import Path

ROOT = os.environ.get("MAGMOM_ROOT", str(Path(__file__).resolve().parent))

with open(f"{ROOT}/data/panel_full23_retrained.json") as f:
    panel23 = json.load(f)
with open(f"{ROOT}/data/panel_nn_extra.json") as f:
    panel_nn = json.load(f)

naive = panel23.pop("NaiveBaseline_TrainMean")
merged = {**panel23, **panel_nn, "NaiveBaseline_TrainMean": naive}

with open(f"{ROOT}/data/panel_full26_retrained.json", "w") as f:
    json.dump(merged, f, indent=2)

print(f"Merged {len(panel23)} + {len(panel_nn)} = {len(merged) - 1} models (+ naive baseline) "
      f"into panel_full26_retrained.json")
for name in merged:
    if name == "NaiveBaseline_TrainMean":
        continue
    print(f"  {name}")
