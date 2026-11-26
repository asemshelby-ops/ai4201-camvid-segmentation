"""Create configs/R3.json (lower resolution) and configs/R4.json (augmentation off)
from the better of R1 / R2 by best validation mIoU. One change each.

    python src/make_followup_configs.py
"""
import copy
import os

from utils import ROOT, load_json, save_json

s = {r: load_json(os.path.join(ROOT, "results", r, "summary.json")) for r in ["R1", "R2"]}
assert all(v["finished"] for v in s.values()), "R1 and R2 must be finished first"
parent = max(s, key=lambda r: s[r]["best_val_miou"])
cfg = load_json(os.path.join(ROOT, "configs", f"{parent}.json"))
what = "plain CE" if cfg["loss"]["type"] == "ce" else "class-weighted CE"

r3 = copy.deepcopy(cfg)
r3.update(run="R3", description=f"Improvement 2 (input resolution): {parent} configuration ({what}) at 180x240")
r3["data"]["size"] = [180, 240]
save_json(r3, os.path.join(ROOT, "configs", "R3.json"))

r4 = copy.deepcopy(cfg)
r4.update(run="R4", description=f"Augmentation ablation: {parent} configuration ({what}) with train augmentation off")
r4["data"]["augment"] = False
save_json(r4, os.path.join(ROOT, "configs", "R4.json"))

save_json({"parent_of_R3_and_R4": parent,
           "rule": "higher best validation mIoU of R1 and R2",
           "R1_best_val_miou": s["R1"]["best_val_miou"], "R2_best_val_miou": s["R2"]["best_val_miou"]},
          os.path.join(ROOT, "results", "parent_selection.json"))
print(f"parent={parent}  R1={s['R1']['best_val_miou']:.4f}  R2={s['R2']['best_val_miou']:.4f}")
