"""Smoke tests for both models -> logs/smoke_tests.txt.

1) 2 forward+backward steps on 4 images: output must be [B,11,H,W], loss finite.
2) overfit 8 fixed training images for 50 steps: the loss must drop clearly.
The time spent here is charged to the training budget (category 'smoke').

Usage: python src/smoke_test.py
"""
import os
import time

import torch
import torch.nn as nn

from data import CamVid
from models import build_model, param_groups
from utils import DATA_ROOT_DEFAULT, ROOT, VOID, log_time, seed_everything, setup_threads

H, W = 240, 320
CFGS = {
    "baseline_small_unet": {"model": {"arch": "small_unet"},
                            "optim": {"lr": 1e-3, "lr_encoder": 1e-4}},
    "main_unet_resnet18": {"model": {"arch": "smp_unet", "encoder": "resnet18", "encoder_weights": "imagenet"},
                           "optim": {"lr": 1e-3, "lr_encoder": 1e-4}},
}


def main():
    t_all = time.perf_counter()
    threads = setup_threads()
    out = [f"device=cpu threads={threads} resolution={H}x{W}"]
    ds = CamVid(DATA_ROOT_DEFAULT, "train", (H, W), augment=False, limit=8)
    xs = torch.stack([ds[i][0] for i in range(8)])
    ys = torch.stack([ds[i][1] for i in range(8)])
    crit = nn.CrossEntropyLoss(ignore_index=VOID)
    for name, cfg in CFGS.items():
        seed_everything(42)
        model, info = build_model(cfg, pretrained=True)
        opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=1e-4)
        model.train()
        out.append(f"\n== {name} (params={info['params_total']}, weights={info['weights_source']}) ==")
        # --- test 1: 2 forward+backward steps on 4 images
        t0 = time.perf_counter()
        for step in range(2):
            opt.zero_grad()
            logits = model(xs[:4])
            assert list(logits.shape) == [4, 11, H, W], logits.shape
            loss = crit(logits, ys[:4])
            assert torch.isfinite(loss), "loss is not finite"
            loss.backward()
            opt.step()
            out.append(f"step {step + 1}: output shape {list(logits.shape)} loss {loss.item():.4f} finite=True")
        out.append(f"test 1 PASSED ({(time.perf_counter() - t0) / 2:.2f} s per fwd+bwd step, batch 4)")
        # --- test 2: overfit 8 images for 50 steps (fresh model)
        seed_everything(42)
        model, _ = build_model(cfg, pretrained=True)
        opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=1e-4)
        model.train()
        losses = []
        t0 = time.perf_counter()
        for step in range(50):
            opt.zero_grad()
            loss = crit(model(xs), ys)
            loss.backward()
            opt.step()
            losses.append(loss.item())
            if step in (0, 9, 19, 29, 39, 49):
                out.append(f"overfit step {step + 1:2d}: loss {loss.item():.4f}")
        dt = (time.perf_counter() - t0) / 50
        ratio = losses[-1] / losses[0]
        out.append(f"loss {losses[0]:.4f} -> {losses[-1]:.4f} (ratio {ratio:.3f}); {dt:.2f} s per step, batch 8")
        assert ratio < 0.5, "loss did not drop clearly"
        out.append("test 2 PASSED (final loss < 50% of initial loss)")
        print("\n".join(out[-12:]), flush=True)
    wall = time.perf_counter() - t_all
    cum = log_time("smoke_tests", "smoke", wall, "2-step + 50-step overfit tests, both models")
    out.append(f"\nALL SMOKE TESTS PASSED in {wall:.1f} s (charged to budget; cumulative {cum:.1f} s)")
    with open(os.path.join(ROOT, "logs", "smoke_tests.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print(out[-1])


if __name__ == "__main__":
    main()
