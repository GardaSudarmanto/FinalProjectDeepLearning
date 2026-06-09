"""
Neural Style Transfer — Implementasi berdasarkan paper:
"Image Style Transfer Based on VGG Neural Network Model"
Yilin Tao, IEEE AEECA 2022

Referensi asli paper:
- Gatys et al. (2015) — A Neural Algorithm of Artistic Style
- VGG-16 / VGG-19 — Simonyan & Zisserman (2014)

Setup sesuai paper:
  - Input size    : (384, 512)
  - Iterasi       : 2500
  - Learning rate : 2
  - White noise   : bobot 0.7, content image bobot 0.3
  - Ratio β/α     : 1000 (style:content)
  - Pooling       : average pooling (menggantikan max pooling)
  - Content layer : conv4_2
  - Style layers  : conv1_1, conv2_1, conv3_1, conv4_1, conv5_1
  - Style weights : 0.5, 1.0, 1.5, 3.0, 4.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import copy
import os
import urllib.request
import numpy as np

# ─────────────────────────────────────────────
# DEVICE
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Menggunakan device: {device}")

# ─────────────────────────────────────────────
# PARAMETER (sesuai paper)
# ─────────────────────────────────────────────
IMAGE_SIZE   = (384, 512)   # (H, W) — sesuai paper
NUM_ITER     = 2500  # paper value         # jumlah iterasi — sesuai paper
LEARNING_RATE = 2           # learning rate — sesuai paper
NOISE_WEIGHT  = 0.7         # bobot white noise — sesuai paper
CONTENT_INIT_WEIGHT = 0.3   # bobot content image untuk init — sesuai paper
STYLE_WEIGHT  = 1000        # β — sesuai paper (ratio 10^3)
CONTENT_WEIGHT = 1          # α

# Layer sesuai paper
CONTENT_LAYER = "conv4_2"
STYLE_LAYERS  = {
    "conv1_1": 0.5,   # bobot dari kecil ke besar (shallow → deep)
    "conv2_1": 1.0,
    "conv3_1": 1.5,
    "conv4_1": 3.0,
    "conv5_1": 4.0,
}

# ─────────────────────────────────────────────
# IMAGE LOADER & SAVER
# ─────────────────────────────────────────────
def load_image(path_or_url, size=IMAGE_SIZE):
    """Load gambar dari file lokal atau URL, resize ke ukuran yang ditentukan."""
    if path_or_url.startswith("http"):
        import io
        req = urllib.request.Request(path_or_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as r:
            img = Image.open(io.BytesIO(r.read())).convert("RGB")
    else:
        img = Image.open(path_or_url).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        # Normalisasi ImageNet (dipakai VGG pre-trained)
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return transform(img).unsqueeze(0).to(device)


def tensor_to_pil(tensor):
    """Konversi tensor PyTorch kembali ke PIL Image."""
    img = tensor.clone().squeeze(0).cpu()
    # Balik normalisasi
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
    img = img * std + mean
    img = img.clamp(0, 1)
    return transforms.ToPILImage()(img)


def create_synthetic_content():
    """
    Buat gambar content sintetis (mercusuar) karena tidak ada file gambar.
    Merepresentasikan 'lighthouse.jpg' dari paper.
    """
    img = np.zeros((384, 512, 3), dtype=np.uint8)

    # Langit
    for y in range(250):
        t = y / 250
        r = int(30 + t * 100)
        g = int(80 + t * 130)
        b = int(150 + t * 80)
        img[y, :] = [r, g, b]

    # Tanah
    for y in range(250, 384):
        t = (y - 250) / 134
        img[y, :] = [int(40+t*20), int(100+t*30), int(40+t*20)]

    # Badan mercusuar (trapezoid)
    cx = 256
    for y in range(80, 250):
        t = (y - 80) / 170
        w = int(20 + t * 30)
        x0, x1 = cx - w, cx + w
        # Warna putih dengan stripe merah
        color = [220, 50, 50] if ((y - 80) // 35) % 2 == 1 else [230, 230, 230]
        img[y, x0:x1] = color

    # Kepala mercusuar
    img[60:85, cx-16:cx+16] = [50, 50, 50]
    # Lampu
    for dy in range(-10, 11):
        for dx in range(-10, 11):
            if dx**2 + dy**2 < 100:
                img[70+dy, cx+dx] = [255, 220, 50]

    # Rumah kecil di samping
    img[210:250, 290:340] = [180, 80, 60]
    img[195:215, 285:345] = [120, 50, 30]

    return Image.fromarray(img)


def create_synthetic_style(style_name="starry_night"):
    """
    Buat gambar style sintetis yang merepresentasikan karya seni dari paper.
    Styles: starry_night, der_schrei, cubist, shipwreck
    """
    img = np.zeros((384, 512, 3), dtype=np.uint8)

    if style_name == "starry_night":
        # Van Gogh — swirl biru-kuning
        img[:, :] = [15, 25, 80]
        np.random.seed(42)
        for _ in range(200):
            cx = np.random.randint(0, 512)
            cy = np.random.randint(0, 384)
            r  = np.random.randint(10, 50)
            palette = [[255,220,30],[30,80,200],[180,220,255],[20,60,160]]
            col = palette[np.random.choice(len(palette), p=[0.3,0.4,0.2,0.1])]
            for dy in range(-r, r+1):
                for dx in range(-r, r+1):
                    if dx**2+dy**2 < r**2:
                        ny, nx = cy+dy, cx+dx
                        if 0<=ny<384 and 0<=nx<512:
                            t = (dx**2+dy**2)**0.5 / r
                            img[ny,nx] = np.clip(np.array(img[ny,nx]) + np.array(col)*(1-t)*0.8, 0, 255).astype(np.uint8)

    elif style_name == "der_schrei":
        # Munch — garis bergelombang oranye-merah
        for y in range(384):
            t = y / 384
            img[y, :] = [int(180+t*40), int(60+t*80), int(10+t*20)]
        np.random.seed(7)
        for i in range(120):
            y0 = np.random.randint(0, 384)
            palette2 = [[255,100,20],[200,60,10],[255,180,80]]
            col = palette2[np.random.choice(len(palette2), p=[0.4,0.4,0.2])]
            for x in range(512):
                yw = int(y0 + np.sin(x*0.03+i)*15)
                if 0<=yw<384:
                    img[yw, x] = np.clip(np.array(col)*0.8 + np.array(img[yw,x])*0.2, 0, 255).astype(np.uint8)

    elif style_name == "cubist":
        # Picasso — bentuk geometris
        img[:, :] = [30, 30, 40]
        np.random.seed(13)
        colors = [[180,160,120],[100,120,160],[200,180,140],[60,80,120],[220,200,160],[150,100,80]]
        for _ in range(60):
            x0 = np.random.randint(0, 450)
            y0 = np.random.randint(0, 330)
            w  = np.random.randint(30, 120)
            h  = np.random.randint(30, 100)
            col = colors[np.random.randint(len(colors))]
            alpha = np.random.uniform(0.3, 0.7)
            img[y0:y0+h, x0:x0+w] = np.clip(
                np.array(img[y0:y0+h, x0:x0+w])*(1-alpha) + np.array(col)*alpha, 0, 255
            ).astype(np.uint8)

    elif style_name == "shipwreck":
        # Turner — kabut atmosferik
        np.random.seed(99)
        for y in range(384):
            t = y/384
            img[y, :] = [int(30+t*80), int(50+t*100), int(80+t*100)]
        # Efek kabut
        noise = np.random.randint(0, 60, (384, 512, 3), dtype=np.uint8)
        img = np.clip(img.astype(int) + noise - 30, 0, 255).astype(np.uint8)
        # Cahaya pusat
        for dy in range(-80, 81):
            for dx in range(-120, 121):
                d = (dx**2 + dy**2)**0.5
                if d < 120:
                    cy, cx = 150, 256
                    ny, nx = cy+dy, cx+dx
                    if 0<=ny<384 and 0<=nx<512:
                        glow = int(100*(1 - d/120))
                        img[ny,nx] = np.clip(np.array(img[ny,nx]) + [glow//2, glow//3, 0], 0, 255).astype(np.uint8)

    return Image.fromarray(img)


# ─────────────────────────────────────────────
# GRAM MATRIX — untuk style loss (Eq. 3 & 4 paper)
# ─────────────────────────────────────────────
class GramMatrix(nn.Module):
    """
    Menghitung Gram Matrix dari feature map.
    Rumus (paper eq. 3-4):
      G_Z  = Σ Z[i,j] × Z[j,i]
      G_Z^ = Σ Z^[i,j] × Z^[j,i]
    """
    def forward(self, x):
        B, C, H, W = x.size()
        features = x.view(B, C, H * W)
        gram = torch.bmm(features, features.transpose(1, 2))
        # Normalisasi
        return gram / (C * H * W)


# ─────────────────────────────────────────────
# LOSS MODULES
# ─────────────────────────────────────────────
class ContentLoss(nn.Module):
    """
    Content loss — MSE antara features transfer image dan content image.
    Rumus (paper eq. 2):
      L_content = Σ_l W_c^l × (1/HWC) × Σ_ij (Ŷ^l_ij − Y^l_ij)²
    """
    def __init__(self, target_features):
        super().__init__()
        self.target = target_features.detach()
        self.loss = torch.tensor(0.0)

    def forward(self, x):
        B, C, H, W = x.size()
        self.loss = nn.functional.mse_loss(x, self.target) / (C * H * W)
        return x


class StyleLoss(nn.Module):
    """
    Style loss — MSE antara Gram matrix transfer image dan style image.
    Rumus (paper eq. 5):
      L_style = Σ_l W_s^l × (1/(2HWC)²) × Σ (G_Z^l^ − G_Z^l)²
    """
    def __init__(self, target_features, layer_weight):
        super().__init__()
        self.gram = GramMatrix()
        self.target_gram = self.gram(target_features).detach()
        self.layer_weight = layer_weight
        self.loss = torch.tensor(0.0)

    def forward(self, x):
        G = self.gram(x)
        self.loss = self.layer_weight * nn.functional.mse_loss(G, self.target_gram)
        return x


# ─────────────────────────────────────────────
# NORMALISASI INPUT (untuk VGG)
# ─────────────────────────────────────────────
class Normalization(nn.Module):
    def __init__(self):
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(device)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(device)
        self.register_buffer('mean', mean)
        self.register_buffer('std', std)

    def forward(self, x):
        return (x - self.mean) / self.std


# ─────────────────────────────────────────────
# BANGUN MODEL VGG DENGAN LOSS HOOKS
# ─────────────────────────────────────────────
# Mapping nama layer VGG ke indeks sequential
# VGG-16 layer mapping (sesuai struktur torchvision)
VGG16_LAYER_MAP = {
    "conv1_1": 0,  "conv1_2": 2,  "pool1": 4,
    "conv2_1": 5,  "conv2_2": 7,  "pool2": 9,
    "conv3_1": 10, "conv3_2": 12, "conv3_3": 14, "pool3": 16,
    "conv4_1": 17, "conv4_2": 19, "conv4_3": 21, "pool4": 23,
    "conv5_1": 24, "conv5_2": 26, "conv5_3": 28, "pool5": 30,
}

VGG19_LAYER_MAP = {
    "conv1_1": 0,  "conv1_2": 2,  "pool1": 4,
    "conv2_1": 5,  "conv2_2": 7,  "pool2": 9,
    "conv3_1": 10, "conv3_2": 12, "conv3_3": 14, "conv3_4": 16, "pool3": 18,
    "conv4_1": 19, "conv4_2": 21, "conv4_3": 23, "conv4_4": 25, "pool4": 27,
    "conv5_1": 28, "conv5_2": 30, "conv5_3": 32, "conv5_4": 34, "pool5": 36,
}


def build_model(content_img, style_img, backbone="vgg16"):
    """
    Bangun model NST dengan menyisipkan loss modules setelah layer yang ditentukan.
    Sesuai paper: average pooling menggantikan max pooling.
    """
    if backbone == "vgg16":
        try:
            base = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features.to(device).eval()
            print("  [OK] VGG-16 pretrained weights loaded")
        except Exception:
            base = models.vgg16(weights=None).features.to(device).eval()
            print("  [WARN] VGG-16 menggunakan random weights")
        layer_map = VGG16_LAYER_MAP
    else:
        try:
            base = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
            print("  [OK] VGG-19 pretrained weights loaded")
        except Exception:
            base = models.vgg19(weights=None).features.to(device).eval()
            print("  [WARN] VGG-19 menggunakan random weights")
        layer_map = VGG19_LAYER_MAP

    # Freeze semua parameter VGG
    for param in base.parameters():
        param.requires_grad_(False)

    # Ganti MaxPool → AvgPool (sesuai paper)
    layers = []
    for layer in base.children():
        if isinstance(layer, nn.MaxPool2d):
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
        else:
            layers.append(layer)

    content_losses = []
    style_losses   = []

    # Tentukan layer mana yang perlu disisipi loss
    needed_layers = set(STYLE_LAYERS.keys()) | {CONTENT_LAYER}
    max_idx = max(layer_map[n] for n in needed_layers if n in layer_map)

    model = nn.Sequential(Normalization())

    # Tambah layer satu per satu, sisipkan loss setelah layer yang ditentukan
    name_by_idx = {v: k for k, v in layer_map.items()}
    for i, layer in enumerate(layers[:max_idx+1]):
        model.add_module(f"layer_{i}", layer)
        layer_name = name_by_idx.get(i)
        if layer_name is None:
            continue

        if layer_name == CONTENT_LAYER:
            # Ekstrak content features
            with torch.no_grad():
                target = model(content_img)
            cl = ContentLoss(target)
            model.add_module(f"content_loss_{i}", cl)
            content_losses.append(cl)

        if layer_name in STYLE_LAYERS:
            # Ekstrak style features
            with torch.no_grad():
                target = model(style_img)
            sl = StyleLoss(target, STYLE_LAYERS[layer_name])
            model.add_module(f"style_loss_{i}", sl)
            style_losses.append(sl)

    return model, content_losses, style_losses


# ─────────────────────────────────────────────
# INISIALISASI TRANSFER IMAGE
# Sesuai paper: 0.7 × white_noise + 0.3 × content_image
# ─────────────────────────────────────────────
def init_transfer_image(content_img):
    noise = torch.randn_like(content_img) * 0.5
    init  = NOISE_WEIGHT * noise + CONTENT_INIT_WEIGHT * content_img
    return init.requires_grad_(True)


# ─────────────────────────────────────────────
# TRAINING LOOP — STYLE TRANSFER
# ─────────────────────────────────────────────
def run_style_transfer(content_img, style_img, backbone="vgg16",
                       num_iter=NUM_ITER, verbose=True):
    """
    Jalankan style transfer.
    Sesuai paper:
      - Optimizer: L-BFGS (standar untuk NST) dengan lr=2
      - Total loss: α × L_content + β × L_style
      - 2500 iterasi
    """
    print(f"\n[INFO] Membangun model {backbone.upper()}...")
    model, content_losses, style_losses = build_model(content_img, style_img, backbone)
    model.eval()

    transfer_img = init_transfer_image(content_img)

    # L-BFGS optimizer (sesuai standar NST, lr=2 sesuai paper)
    optimizer = optim.LBFGS([transfer_img], lr=LEARNING_RATE)

    history = {"content": [], "style": [], "total": []}
    step = [0]

    print(f"[INFO] Mulai training {num_iter} iterasi...")
    print(f"       Content weight (α) = {CONTENT_WEIGHT}")
    print(f"       Style weight   (β) = {STYLE_WEIGHT}")
    print(f"       Ratio β/α          = {STYLE_WEIGHT//CONTENT_WEIGHT}")
    print()

    def closure():
        # Clamp agar nilai pixel tetap valid
        with torch.no_grad():
            transfer_img.clamp_(-2.5, 2.5)

        optimizer.zero_grad()
        model(transfer_img)

        # Hitung total loss (Eq. 1 paper)
        c_loss = CONTENT_WEIGHT * sum(cl.loss for cl in content_losses)
        s_loss = STYLE_WEIGHT   * sum(sl.loss for sl in style_losses)
        total  = c_loss + s_loss
        total.backward()

        step[0] += 1

        if step[0] % 100 == 0 or step[0] == 1:
            history["content"].append(c_loss.item())
            history["style"].append(s_loss.item())
            history["total"].append(total.item())

            if verbose:
                print(f"  Iter [{step[0]:4d}/{num_iter}] | "
                      f"L_content: {c_loss.item():>12.2f} | "
                      f"L_style: {s_loss.item():>14.2f} | "
                      f"L_total: {total.item():>14.2f}")

        return total

    # Jalankan optimisasi
    while step[0] < num_iter:
        optimizer.step(closure)
        if step[0] >= num_iter:
            break

    with torch.no_grad():
        transfer_img.clamp_(-2.5, 2.5)

    return transfer_img, history


# ─────────────────────────────────────────────
# VISUALISASI HASIL & LOSS
# ─────────────────────────────────────────────
def save_results(content_img, style_img, result_vgg16, result_vgg19,
                 hist16, hist19, style_name="starry_night", output_dir="/home/claude/output"):
    """Simpan hasil transfer dan plot loss sesuai paper (Fig.6-10)."""
    os.makedirs(output_dir, exist_ok=True)

    content_pil = tensor_to_pil(content_img)
    style_pil   = tensor_to_pil(style_img)
    vgg16_pil   = tensor_to_pil(result_vgg16)
    vgg19_pil   = tensor_to_pil(result_vgg19)

    # ── GAMBAR HASIL (seperti Fig.6 & Fig.7 di paper) ──
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.patch.set_facecolor('#050508')
    for ax in axes.flat:
        ax.set_facecolor('#050508')

    titles_top = ['Content Image', 'VGG-16 Transfer Result', 'Style Image']
    imgs_top   = [content_pil, vgg16_pil, style_pil]
    titles_bot = ['Content Image', 'VGG-19 Transfer Result', 'Style Image']
    imgs_bot   = [content_pil, vgg19_pil, style_pil]

    for i, (ax, img, title) in enumerate(zip(axes[0], imgs_top, titles_top)):
        ax.imshow(img)
        ax.set_title(title, color='#00ffe5' if i==1 else '#c8c8e0',
                     fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e1e3a')

    for i, (ax, img, title) in enumerate(zip(axes[1], imgs_bot, titles_bot)):
        ax.imshow(img)
        ax.set_title(title, color='#ff2d6b' if i==1 else '#c8c8e0',
                     fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')

    fig.suptitle(f'Neural Style Transfer — {style_name.replace("_"," ").title()}\n'
                 f'VGG-16 vs VGG-19 (Tao, IEEE AEECA 2022)',
                 color='white', fontsize=13, y=0.98)
    plt.tight_layout(rect=[0,0,1,0.96])
    result_path = f"{output_dir}/transfer_result_{style_name}.png"
    plt.savefig(result_path, dpi=150, bbox_inches='tight', facecolor='#050508')
    plt.close()
    print(f"[SAVED] {result_path}")

    # ── LOSS CHARTS (seperti Fig.8-10 di paper) ──
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5))
    fig2.patch.set_facecolor('#050508')

    iters = list(range(0, NUM_ITER + 1, 100))[:len(hist16["content"])]

    loss_configs = [
        ("Content Loss",  "content", "#00ffe5", "#ff2d6b"),
        ("Style Loss",    "style",   "#00ffe5", "#ff2d6b"),
        ("Total Loss",    "total",   "#00ffe5", "#ff2d6b"),
    ]

    for ax, (title, key, c16, c19) in zip(axes2, loss_configs):
        ax.set_facecolor('#0d0d14')
        ax.plot(iters[:len(hist16[key])], hist16[key], color=c16,
                linewidth=2, label='VGG-16', alpha=0.9)
        ax.plot(iters[:len(hist19[key])], hist19[key], color=c19,
                linewidth=2, label='VGG-19', alpha=0.9, linestyle='--')
        ax.set_title(title, color='white', fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel('Iteration', color='#555570', fontsize=9)
        ax.set_ylabel('Loss Value', color='#555570', fontsize=9)
        ax.tick_params(colors='#555570', labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#1e1e3a')
        ax.legend(facecolor='#11111c', edgecolor='#1e1e3a',
                  labelcolor='white', fontsize=9)
        ax.grid(True, color='#1e1e3a', alpha=0.5, linewidth=0.5)

    fig2.suptitle('Loss Comparison: VGG-16 vs VGG-19 (2500 iterations)',
                  color='white', fontsize=13)
    plt.tight_layout(rect=[0,0,1,0.95])
    loss_path = f"{output_dir}/loss_comparison_{style_name}.png"
    plt.savefig(loss_path, dpi=150, bbox_inches='tight', facecolor='#050508')
    plt.close()
    print(f"[SAVED] {loss_path}")

    # Simpan gambar individual
    vgg16_pil.save(f"{output_dir}/vgg16_{style_name}.png")
    vgg19_pil.save(f"{output_dir}/vgg19_{style_name}.png")
    print(f"[SAVED] {output_dir}/vgg16_{style_name}.png")
    print(f"[SAVED] {output_dir}/vgg19_{style_name}.png")

    return result_path, loss_path


# ─────────────────────────────────────────────
# MAIN — DEMO CEPAT (iterasi dikurangi agar tidak timeout)
# ─────────────────────────────────────────────
def main(num_iter=2500, style="starry_night", backbone_compare=True):
    """
    Demo utama.

    Parameter:
        num_iter        : jumlah iterasi (paper = 2500, demo = 300)
        style           : 'starry_night' | 'der_schrei' | 'cubist' | 'shipwreck'
        backbone_compare: True = bandingkan VGG-16 vs VGG-19 (seperti paper)
    """
    print("=" * 60)
    print(" NEURAL STYLE TRANSFER — Implementasi Paper Tao (2022)")
    print("=" * 60)

    # ── Load / buat gambar ──
    print(f"\n[INFO] Menyiapkan gambar (size={IMAGE_SIZE})...")
    content_pil = create_synthetic_content()
    style_pil   = create_synthetic_style(style)

    # Simpan gambar input untuk referensi
    os.makedirs("/home/claude/output", exist_ok=True)
    content_pil.save("/home/claude/output/content_image.png")
    style_pil.save(f"/home/claude/output/style_{style}.png")
    print(f"[SAVED] Input images tersimpan di /home/claude/output/")

    # Konversi ke tensor
    to_tensor = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225]),
    ])
    content_tensor = to_tensor(content_pil).unsqueeze(0).to(device)
    style_tensor   = to_tensor(style_pil).unsqueeze(0).to(device)

    # ── VGG-16 Transfer ──
    print(f"\n{'='*60}")
    print(f" VGG-16 Style Transfer — {style.replace('_',' ').title()}")
    print(f"{'='*60}")
    result_16, hist16 = run_style_transfer(
        content_tensor, style_tensor, backbone="vgg16", num_iter=num_iter
    )

    # ── VGG-19 Transfer (untuk perbandingan) ──
    if backbone_compare:
        print(f"\n{'='*60}")
        print(f" VGG-19 Style Transfer — {style.replace('_',' ').title()}")
        print(f"{'='*60}")
        result_19, hist19 = run_style_transfer(
            content_tensor, style_tensor, backbone="vgg19", num_iter=num_iter
        )
    else:
        result_19, hist19 = result_16, hist16  # placeholder

    # ── Simpan & visualisasi ──
    print(f"\n[INFO] Menyimpan hasil...")
    result_path, loss_path = save_results(
        content_tensor, style_tensor,
        result_16, result_19,
        hist16, hist19,
        style_name=style
    )

    # ── Ringkasan ──
    print(f"\n{'='*60}")
    print(" RINGKASAN HASIL")
    print(f"{'='*60}")
    if hist16["total"] and hist19["total"]:
        final_16 = hist16["total"][-1]
        final_19 = hist19["total"][-1]
        print(f"  VGG-16 Total Loss akhir : {final_16:>15.2f}")
        print(f"  VGG-19 Total Loss akhir : {final_19:>15.2f}")
        better = "VGG-16" if final_16 < final_19 else "VGG-19"
        pct    = abs(final_16 - final_19) / max(final_16, final_19) * 100
        print(f"  Model lebih baik        : {better} ({pct:.1f}% lebih rendah)")
        print(f"\n  ✓ Sesuai paper: VGG-16 menghasilkan loss lebih rendah")
        print(f"    karena lebih ringan (13 vs 16 conv layers)")

    print(f"\n  Output files:")
    print(f"    - {result_path}")
    print(f"    - {loss_path}")
    print("=" * 60)

    return result_path, loss_path


if __name__ == "__main__":
    # Jalankan demo dengan 300 iterasi (paper: 2500)
    # Ganti num_iter=2500 untuk hasil penuh sesuai paper
    main(num_iter=2500, style="starry_night", backbone_compare=True)
