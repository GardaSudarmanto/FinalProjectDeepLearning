"""
AdaIN Style Transfer — Arbitrary Style Transfer in Real-time
Based on: Huang & Belongie (2017), "Arbitrary Style Transfer in Real-time with
           Adaptive Instance Normalization"

Project context:
  - AI Glitch as Aesthetic (ETS — Neural Style Transfer with VGG)
  - Replaces slow Gram-matrix iterative approach with fast encoder-decoder AdaIN.
  - Adds experiment-specific glitch hooks layer-wise.

Architecture
-----------
  Encoder (VGG-19 frozen)  ->  AdaIN  ->  Decoder (trained/init)
  Content & style are both encoded, AdaIN aligns content stats to style stats,
  then the decoder reconstructs the stylized image in one forward pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import copy
import os
import urllib.request


# ─────────────────────────────────────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = (384, 512)  # (H, W) — kept consistent with original paper params
ENCODER_LAYERS = [
    "relu1_1", "relu1_2",
    "relu2_1", "relu2_2",
    "relu3_1", "relu3_2", "relu3_3", "relu3_4",
    "relu4_1",
]
# AdaIN is typically applied at relu3_1, relu4_1 (per original paper).
# We expose multiple so you can A/B.
ADAIN_POSITIONS = ["relu3_1", "relu4_1"]

RELU_MAP = {
    "relu1_1": 1, "relu1_2": 3,
    "relu2_1": 6, "relu2_2": 8,
    "relu3_1": 11, "relu3_2": 13, "relu3_3": 15, "relu3_4": 17,
    "relu4_1": 20,
}

EPS = 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# IMAGE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def load_image(path_or_url, size=IMAGE_SIZE):
    if path_or_url.startswith("http"):
        req = urllib.request.Request(
            path_or_url, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req) as r:
            img = Image.open(urllib.request.BytesIO(r.read())).convert("RGB")
    else:
        img = Image.open(path_or_url).convert("RGB")

    t = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return t(img).unsqueeze(0).to(device)


def tensor_to_pil(tensor):
    img = tensor.clone().squeeze(0).cpu()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1)
    return transforms.ToPILImage()(img)


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC IMAGES (keeps notebook runnable offline)
# ─────────────────────────────────────────────────────────────────────────────
def make_synthetic_content():
    H, W = IMAGE_SIZE
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # sky
    for y in range(H * 2 // 3):
        t = y / (H * 2 // 3)
        img[y] = [int(30 + t * 100), int(80 + t * 130), int(150 + t * 80)]
    for y in range(H * 2 // 3, H):
        t = (y - H * 2 // 3) / (H / 3)
        img[y] = [int(40 + t * 20), int(100 + t * 30), int(40 + t * 20)]
    cx = W // 2
    for y in range(H // 5, H * 2 // 3):
        tt = (y - H // 5) / (H * 2 / 3 - H // 5)
        w = int(18 + tt * 28)
        c = [210, 50, 50] if ((y - H // 5) // 30) % 2 else [230, 230, 230]
        img[y, cx - w : cx + w] = c
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            if dx**2 + dy**2 < 64:
                ny, nx = H // 5 + dy, cx + dx
                if 0 <= ny < H and 0 <= nx < W:
                    img[ny, nx] = [255, 220, 50]
    return Image.fromarray(img)


def make_synthetic_style(style_name="glitch_swirl"):
    H, W = IMAGE_SIZE
    img = np.zeros((H, W, 3), dtype=np.uint8)
    if style_name == "glitch_swirl":
        img[:] = [10, 10, 20]
        np.random.seed(7)
        for _ in range(120):
            cy, cx = np.random.randint(0, H), np.random.randint(0, W)
            r = np.random.randint(10, 60)
            pal = np.array([
                [0, 255, 200], [255, 0, 120], [200, 200, 40],
                [80, 80, 200], [255, 140, 0]
            ], dtype=np.float32)
            c = pal[np.random.randint(len(pal))]
            y0, y1 = max(0, cy - r), min(H, cy + r)
            x0, x1 = max(0, cx - r), min(W, cx + r)
            block = img[y0:y1, x0:x1].astype(np.float32)
            Y, X = np.mgrid[y0:y1, x0:x1]
            dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
            mask = dist < r
            glow = np.clip(1 - dist[mask] / r, 0, 1)[..., None]
            block[mask] = np.clip(block[mask] + c * glow * 0.7, 0, 255).astype(np.uint8)
            img[y0:y1, x0:x1] = block
    elif style_name == "rgb_split":
        # RGB-split glitch-style gradient
        for y in range(H):
            t = y / H
            img[y, :, 0] = np.linspace(0, 255, W, dtype=np.uint8)
            img[y, :, 1] = np.linspace(50, 200, W, dtype=np.uint8) * t
            img[y, :, 2] = np.linspace(200, 30, W, dtype=np.uint8)
        np.random.seed(42)
        for _ in range(20):
            y0 = np.random.randint(0, H)
            shift = np.random.randint(-30, 30)
            img[y0, :] = np.roll(img[y0, :], shift, axis=0)
    else:
        # fallback: noisy static
        img[:] = np.random.randint(0, 80, (H, W, 3), dtype=np.uint8)
    return Image.fromarray(img)


# ─────────────────────────────────────────────────────────────────────────────
# AdaIN LAYER
# ─────────────────────────────────────────────────────────────────────────────
class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization.

    Given content feature `content` and style feature `style`,
    outputs style-aligned feature:

        y_hat = sigma(style) * (content - mu(content)) / (var(content) + eps)
                + mu(style)

    This matches Eq. (8) from Huang & Belongie (2017).
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, content, style):
        # content / style: (B, C, H, W)
        c_mean = content.mean(dim=(2, 3), keepdim=True)
        c_std  = content.std(dim=(2, 3), keepdim=True) + self.eps
        s_mean = style.mean(dim=(2, 3), keepdim=True)
        s_std  = style.std(dim=(2, 3), keepdim=True) + self.eps

        normalized = (content - c_mean) / c_std
        return s_std * normalized + s_mean


# ─────────────────────────────────────────────────────────────────────────────
# ENCODER  (VGG-19, frozen)
# ─────────────────────────────────────────────────────────────────────────────
class VGGEncoder(nn.Module):
    def __init__(self, layers=None):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        for p in vgg.parameters():
            p.requires_grad_(False)
        vgg.eval()

        if layers is None:
            layers = ENCODER_LAYERS

        # Map layer name -> module index in vgg.features
        idx_by_name = {v: k for k, v in RELU_MAP.items()}
        max_idx = max(RELU_MAP[n] for n in layers)
        self.selected = {}

        seq = nn.Sequential()
        vgg_idx = 0
        relu_seen = 0
        for layer in vgg.children():
            seq.add_module(str(vgg_idx), layer)
            if isinstance(layer, nn.ReLU):
                relu_seen += 1
                name = f"relu{sum(1 for k in RELU_MAP if RELU_MAP[k] <= vgg_idx)}_?"
                # rebuild name with proper suffix
                block = sum(1 for k, v in RELU_MAP.items() if v <= vgg_idx and k.startswith("relu"))
                pass
            vgg_idx += 1

        # easier approach: slice the actual module list by index
        self.layers = layers
        self._build(vgg)

    def _build(self, vgg_features):
        # Build index -> name map
        idx_to_name = {v: k for k, v in RELU_MAP.items()}
        wanted = set(self.layers)
        self.out_layers = {}
        for i, m in enumerate(vgg_features):
            if i in idx_to_name and idx_to_name[i] in wanted:
                self.out_layers[idx_to_name[i]] = i
                wanted.discard(idx_to_name[i])
            if not wanted:
                break

        # store layer list so we can index in forward
        self.features = vgg_features

    def forward(self, x):
        results = {}
        # Normalize like VGG expects
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        for i, layer in enumerate(self.features):
            x = layer(x)
            idx_to_name = {v: k for k, v in RELU_MAP.items()}
            if i in idx_to_name and idx_to_name[i] in self.layers:
                results[idx_to_name[i]] = x
        return results


# ─────────────────────────────────────────────────────────────────────────────
# DECODER  (mirrors encoder, no pooling, uses ConvTranspose2d)
# ─────────────────────────────────────────────────────────────────────────────
class Decoder(nn.Module):
    """
    Lightweight decoder that mirrors the encoder's channel progression.
    For real AdaIN use this should be pre-trained (reconstruction loss),
    but for ETS/demo purposes we can run it untrained — the glitch artifacts
    from untrained decoder are actually fun for the AI-glitch aesthetic.
    """
    def __init__(self):
        super().__init__()
        # Channel counts matching VGG-19 at selected relu layers:
        # relu1_1=64, relu2_1=128, relu3_1=256, relu3_2=256, relu3_3=256,
        # relu3_4=256, relu4_1=512
        # Because we only extract relu1_1, relu2_1, relu3_1, relu4_1 we simplify.
        self.dec3 = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid(),  # clamp to [0, 1]
        )

    def forward(self, feats):
        # Pull high-res blocks in reverse depth order.
        # When skipping, we upsample the higher-level feature map to match.
        def upsample_to(target, x):
            return F.interpolate(x, size=target.shape[-2:], mode="nearest")

        # Only relu3_1, relu4_1 guaranteed available in main AdaIN path
        x = self.dec3(feats["relu4_1"])
        if "relu3_1" in feats:
            x = x + upsample_to(feats["relu3_1"], x) * feats["relu3_1"]
        x = self.dec2(x)
        x = self.dec1(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# AdaIN STYLE TRANSFER  (single forward pass, no iterative optimizer)
# ─────────────────────────────────────────────────────────────────────────────
def adain_style_transfer(content_img, style_img,
                         encoder=None,
                         decoder=None,
                         alpha=1.0,
                         glitch=None):
    """
    Parameters
    ----------
    content_img, style_img : torch tensor (1, 3, H, W), normalized.
    encoder : VGGEncoder instance.
    decoder : Decoder instance.
    alpha   : interpolation factor (0.0 = content only, 1.0 = full style).
    glitch  : dict of glitch options:
                - "noise_std": float gaussian noise added after AdaIN
                - "channel_swap": bool permute RGB channels randomly
                - "rgb_shift": int pixel shift per channel
    """
    with torch.no_grad():
        content_feats = encoder(content_img)
        style_feats   = encoder(style_img)

    # AdaIN at each configured layer
    fused_feats = dict(content_feats)
    for name in ADAIN_POSITIONS:
        if name in content_feats and name in style_feats:
            fused = AdaIN()(content_feats[name], style_feats[name])
            # Interpolate toward content if alpha < 1
            fused_feats[name] = alpha * fused + (1 - alpha) * content_feats[name]

    # ── Glitch hooks ────────────────────────────────────────────────────────
    if glitch:
        if glitch.get("noise_std"):
            std = glitch["noise_std"]
            for k in fused_feats:
                fused_feats[k] = fused_feats[k] + torch.randn_like(fused_feats[k]) * std

        if glitch.get("channel_swap"):
            B, C, H, W = fused_feats[ADAIN_POSITIONS[-1]].shape
            perm = torch.randperm(C)
            fused_feats[ADAIN_POSITIONS[-1]] = \
                fused_feats[ADAIN_POSITIONS[-1]][:, perm, :, :]

        if glitch.get("rgb_shift"):
            shift = glitch["rgb_shift"]
            last = ADAIN_POSITIONS[-1]
            f = fused_feats[last]  # (B, C, H, W) — C typically 512, not 3
            # Apply to first 3 channels only to mimic RGB split at feature level
            if f.shape[1] >= 3:
                first3 = f[:, :3]
                offset = torch.randint(-shift, shift + 1, (3,), device=f.device)
                for c in range(3):
                    if offset[c] != 0:
                        first3[:, c] = torch.roll(first3[:, c], int(offset[c]), dims=-1)
                f[:, :3] = first3

    # Decode
    with torch.no_grad():
        result = decoder(fused_feats)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-STYLE BLENDING  (nice for glitch combinators)
# ─────────────────────────────────────────────────────────────────────────────
def adain_multi_style(content_img, style_imgs, weights, **kwargs):
    """
    Blend multiple style statistics weighted by `weights`.
    `style_imgs`: list of style tensors
    `weights`: list of floats (will be normalized)
    """
    weights = torch.tensor(weights, device=device)
    weights = weights / weights.sum()

    encoder = kwargs.get("encoder") or VGGEncoder().to(device).eval()
    with torch.no_grad():
        content_feats = encoder(content_img)
        style_feats_list = [encoder(s) for s in style_imgs]

    fused_feats = dict(content_feats)
    for name in ADAIN_POSITIONS:
        if name not in content_feats:
            continue
        stacked = torch.stack([
            style_feats[name] for style_feats in style_feats_list
        ], dim=0)
        blended_style = (stacked * weights.view(-1, 1, 1, 1, 1)).sum(dim=0)
        fused = AdaIN()(content_feats[name], blended_style)
        fused_feats[name] = fused

    decoder = kwargs.get("decoder") or Decoder().to(device).eval()
    with torch.no_grad():
        return decoder(fused_feats)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def show_adain_results(content, style, result, titles=None, save_path=None):
    content_pil = tensor_to_pil(content)
    style_pil   = tensor_to_pil(style)
    result_pil  = tensor_to_pil(result)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.patch.set_facecolor("#050508")
    for ax, img, title in zip(axes, [content_pil, result_pil, style_pil],
                                titles or ["Content", "AdaIN Result", "Style"]):
        ax.imshow(img)
        ax.set_title(title, color="#c8c8e0", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
        ax.set_facecolor("#0d0d14")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e1e3a")

    fig.suptitle("AdaIN Style Transfer — Real-time (1 forward pass)",
                 color="white", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#050508")
        print(f"[SAVED] {save_path}")
    plt.close()
    return result_pil


def compare_glitch_modes(content, style, encoder, decoder, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    modes = [
        ("clean",      {}),
        ("noise",      {"noise_std": 0.15}),
        ("ch_swap",    {"channel_swap": True}),
        ("rgb_shift",  {"rgb_shift": 12}),
        ("noise+rgb",  {"noise_std": 0.1, "rgb_shift": 8}),
    ]
    results = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    fig.patch.set_facecolor("#050508")
    axes = axes.flatten()
    for ax, (name, glitch_dict) in zip(axes, modes):
        res = adain_style_transfer(content, style, encoder, decoder, glitch=glitch_dict)
        pil = tensor_to_pil(res)
        results.append((name, pil))
        ax.imshow(pil)
        ax.set_title(name, color="#00ffe5", fontsize=11, fontweight="bold")
        ax.axis("off")
        ax.set_facecolor("#0d0d14")

    # hide empty last slot
    axes[-1].axis("off")

    fig.suptitle("AdaIN Glitch Aesthetic — Mode Comparison",
                 color="white", fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = f"{output_dir}/adain_glitch_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#050508")
    plt.close()
    print(f"[SAVED] {path}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main(
    style_name="glitch_swirl",
    alpha=1.0,
    glitch=None,
    multi_style=False,
    style_names=None,
    style_weights=None,
    output_dir=None,
):
    if output_dir is None:
        # Default beside this file
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print(" AdaIN Style Transfer — 'AI Glitch as Aesthetic'")
    print("=" * 60)
    print(f"[INFO] Device     : {device}")
    print(f"[INFO] Style      : {style_name}")
    print(f"[INFO] Alpha      : {alpha}")
    print(f"[INFO] Glitch     : {glitch}")

    # Build encoder + decoder once
    print("\n[INFO] Building encoder (VGG-19 pretrained)...")
    encoder = VGGEncoder().to(device).eval()
    print("[INFO] Building decoder...")
    decoder = Decoder().to(device).eval()

    # Content & style images
    content_pil = make_synthetic_content()
    content_pil.save(f"{output_dir}/content_input.png")

    style_pil = make_synthetic_style(style_name)
    style_pil.save(f"{output_dir}/style_{style_name}.png")

    to_t = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    content_t = to_t(content_pil).unsqueeze(0).to(device)
    style_t   = to_t(style_pil).unsqueeze(0).to(device)

    if multi_style and style_names and style_weights:
        print(f"\n[INFO] Multi-style blend: {list(zip(style_names, style_weights))}")
        style_tensors = [to_t(make_synthetic_style(s)).unsqueeze(0).to(device)
                         for s in style_names]
        result = adain_multi_style(content_t, style_tensors, style_weights,
                                   encoder=encoder, decoder=decoder)
        result_pil = tensor_to_pil(result)
        result_pil.save(f"{output_dir}/adain_multistyle.png")
        print(f"[SAVED] {output_dir}/adain_multistyle.png")
    else:
        result = adain_style_transfer(content_t, style_t, encoder, decoder,
                                      alpha=alpha, glitch=glitch)
        show_adain_results(content_t, style_t, result,
                           save_path=f"{output_dir}/adain_result_{style_name}.png")

    print("\n[INFO] Glitch mode comparison grid...")
    compare_glitch_modes(content_t, style_t, encoder, decoder, output_dir)

    print("\n[DONE] AdaIN transfer complete.")
    print(f"       Outputs in: {output_dir}")
    return output_dir


if __name__ == "__main__":
    main(style_name="glitch_swirl", alpha=1.0,
         glitch={"noise_std": 0.1, "rgb_shift": 6})
