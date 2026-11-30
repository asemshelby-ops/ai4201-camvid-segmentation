"""Models: small scratch U-Net (baseline) and pretrained-encoder U-Net (main).

Usage:
    python src/models.py --info     # results/model_info.json (parameter counts)
"""
import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import NUM_CLASSES, ROOT, save_json


class DoubleConv(nn.Sequential):
    """(Conv3x3 -> BatchNorm -> ReLU) x 2."""

    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    """Classic 4-level U-Net with a narrow width (base 16), trained from scratch.

    Encoder: DoubleConv + 2x2 max-pool, widths (16, 32, 64, 128), bottleneck 256.
    Decoder: 2x2 transposed conv, concatenate the skip, DoubleConv.
    Head: 1x1 conv to `num_classes` logits at full input resolution.
    """
    stride = 16

    def __init__(self, num_classes=NUM_CLASSES, widths=(16, 32, 64, 128, 256)):
        super().__init__()
        self.downs = nn.ModuleList()
        cin = 3
        for w in widths[:-1]:
            self.downs.append(DoubleConv(cin, w))
            cin = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-2], widths[-1])
        self.ups, self.dec = nn.ModuleList(), nn.ModuleList()
        cin = widths[-1]
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose2d(cin, w, 2, stride=2))
            self.dec.append(DoubleConv(2 * w, w))
            cin = w
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, s in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], dim=1))
        return self.head(x)


class PadToMultiple(nn.Module):
    """Reflect-pad the input (bottom/right) to a multiple of the network stride
    and crop the logits back, so any HxW (e.g. 240x320, 180x240, 360x480) works
    and the output is exactly [B, C, H, W]."""

    def __init__(self, net, multiple):
        super().__init__()
        self.net = net
        self.multiple = multiple

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (-h) % self.multiple, (-w) % self.multiple
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return self.net(x)[..., :h, :w]


def build_model(cfg, pretrained=True):
    """Build the model described by cfg['model'].

    Returns (model, info). `pretrained=False` skips any weight download (used
    when a checkpoint is loaded straight afterwards).
    info['weights_source'] records where encoder weights really came from.
    """
    m = cfg["model"]
    info = {"arch": m["arch"]}
    if m["arch"] == "small_unet":
        net = SmallUNet(NUM_CLASSES, tuple(m.get("widths", (16, 32, 64, 128, 256))))
        info.update(encoder="none (plain conv blocks)", weights_source="random init (from scratch)")
        model = PadToMultiple(net, 16)
    elif m["arch"] == "smp_unet":
        import segmentation_models_pytorch as smp
        enc, want = m["encoder"], m.get("encoder_weights", "imagenet")
        src = "random init (from scratch)"
        net = None
        if pretrained and want:
            try:  # 1) segmentation_models_pytorch download
                net = smp.Unet(enc, encoder_weights=want, classes=NUM_CLASSES)
                src = f"segmentation_models_pytorch encoder_weights='{want}'"
            except Exception as e:  # 2) torchvision ImageNet weights into the encoder
                print(f"[models] smp weight download failed ({type(e).__name__}: {e}); trying torchvision")
                net = smp.Unet(enc, encoder_weights=None, classes=NUM_CLASSES)
                try:
                    import torchvision
                    tv = getattr(torchvision.models, enc)(weights="IMAGENET1K_V1")
                    sd = {k: v for k, v in tv.state_dict().items() if not k.startswith(("fc.", "classifier."))}
                    missing, unexpected = net.encoder.load_state_dict(sd, strict=False)
                    assert not unexpected and not missing, (missing, unexpected)
                    src = "torchvision IMAGENET1K_V1 weights loaded into the smp encoder"
                except Exception as e2:  # 3) from scratch (documented)
                    print(f"[models] torchvision weights failed too ({type(e2).__name__}: {e2}); training from scratch")
        if net is None:
            net = smp.Unet(enc, encoder_weights=None, classes=NUM_CLASSES)
            if not pretrained and want:
                src = "not loaded here (weights come from a checkpoint)"
        info.update(encoder=enc, weights_source=src)
        model = PadToMultiple(net, 32)
    else:
        raise ValueError(m["arch"])
    info["params_total"] = sum(p.numel() for p in model.parameters())
    info["params_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if m["arch"] == "smp_unet":
        info["params_encoder"] = sum(p.numel() for p in model.net.encoder.parameters())
        info["params_decoder_and_head"] = info["params_total"] - info["params_encoder"]
    return model, info


def param_groups(model, cfg):
    """AdamW groups: pretrained encoder at lr_encoder, everything else at lr."""
    o = cfg["optim"]
    if cfg["model"]["arch"] == "smp_unet" and cfg["model"].get("encoder_weights"):
        enc = list(model.net.encoder.parameters())
        ids = {id(p) for p in enc}
        rest = [p for p in model.parameters() if id(p) not in ids]
        return [{"params": enc, "lr": o["lr_encoder"], "base_lr": o["lr_encoder"]},
                {"params": rest, "lr": o["lr"], "base_lr": o["lr"]}]
    return [{"params": list(model.parameters()), "lr": o["lr"], "base_lr": o["lr"]}]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", action="store_true")
    if ap.parse_args().info:
        out = {}
        for name, cfg in {
            "baseline_small_unet": {"model": {"arch": "small_unet"}},
            "main_unet_resnet18": {"model": {"arch": "smp_unet", "encoder": "resnet18",
                                             "encoder_weights": "imagenet"}}}.items():
            model, info = build_model(cfg, pretrained=True)
            model.eval()
            with torch.no_grad():
                y = model(torch.zeros(1, 3, 240, 320))
            info["output_shape_for_1x3x240x320"] = list(y.shape)
            out[name] = info
            print(name, info)
        save_json(out, os.path.join(ROOT, "results", "model_info.json"))
