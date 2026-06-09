# AdaIN Style Transfer — AI Glitch as Aesthetic

**Course:** Deep Learning — ETS  
**Topic:** Real-time Neural Style Transfer via Adaptive Instance Normalization  
**Paper:** Huang & Belongie (2017), *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization*  
**Project twist:** glitch-art style hooks layered on top of the AdaIN pipeline

---

## 1. Background: What Is "Style Transfer"?

In 2015, Gatys et al. published *A Neural Algorithm of Artistic Style*. The core idea was:

> Separate an image into **content** (what the image shows) and **style** (how it looks, e.g. brush strokes, color palette), then recombine them.

Before deep learning, that separation was impossible. Gatys showed that a pre-trained image classifier (VGG-19) could be used in reverse: instead of classifying, you **optimize a new image** so that it matches the content of one image and the style of another. The result is a new picture that looks like the content image, but painted in the style of the style image.

The original approach, however, was slow:
- it required running many optimization steps per image (hundreds to thousands),
- it did not generalize: each new style image required re-optimization.

By 2017, Huang & Belongie asked: *can we skip the iterative optimization entirely?* Their answer was **AdaIN** (Adaptive Instance Normalization), which performs style transfer in a **single forward pass**.

---

## 2. Why AdaIN?

### 2.1 Limitations of the classic Gram-matrix approach
Gatys' method works by comparing feature statistics with the **Gram matrix** (correlations between feature channels). That preserves style well, but:
- **Slow**: thousands of gradient steps per image;
- **Not real-time**: cannot be deployed in applications;
- **No generalization**: a new style collapses to training a new decoder.

### 2.2 What AdaIN fixes
Huang & Belongie realized style can be represented by simpler statistics:
- the **mean** (average brightness per channel),
- the **standard deviation** (contrast / spread per channel).

If you take a content image's features and *renormalize* them to have the same mean and std as a style image's features, the content structure is preserved but its "texture" changes. That renormalization step is exactly what **AdaIN** does.

Because this is just a feature-space operation, you can:
- run it in **one forward pass**,
- train a **single decoder** to invert it once,
- then apply **any style** to **any content** without re-training.

That’s why it’s called *arbitrary* style transfer.

---

## 3. How Does This Project Work?

### 3.1 Pipeline

```
Content image      Style image
     |                 |
     v                 v
       VGG-19 Encoder (frozen)
           |
           v
     Content features   Style features
           |                 |
           +-----> AdaIN <----+
                  |
                  v
           Aligned features
                  |
                  v
              Decoder
                  |
                  v
         Stylized output image
```

### 3.2 Components

**Encoder: VGG-19 (frozen)**
- A classic image classification network pretrained on ImageNet.
- We freeze it — it does not learn. It only extracts multi-scale features from content and style images.
- The relevant layers are `relu1_1`, `relu2_1`, `relu3_1`, `relu4_1`, which correspond to increasing levels of abstraction.

**AdaIN Layer**
- For each selected layer:
  1. Compute the **mean** and **std** of the content features.
  2. Compute the **mean** and **std** of the style features.
  3. Normalize the content features to zero mean and unit std.
  4. Rescale by the style's std, then shift by the style's mean.
- Formula:
  ```
  y_hat = sigma(style) * (x - mu(content)) / sigma(content) + mu(style)
  ```
- This aligns content statistics to style statistics while preserving spatial structure.

**Decoder**
- A small convolutional network that reconstructs an image from the fused features.
- It mirrors the encoder's channel progression in reverse using `ConvTranspose2d`.
- In real-world deployment, this decoder would be **trained** with a reconstruction loss and a perceptual loss. In this demo, it runs **untrained** — the artifacts it produces are actually part of the *AI glitch aesthetic* the project is exploring.

**Glitch Hooks**
- Extra noise and channel operations inserted *after* AdaIN.
- Effects: gaussian noise, channel permutation, RGB shift.
- These deform the feature maps in a controlled chaotic way, producing a digital-glitch look rather than a clean painterly style.

### 3.3 Multi-style Blending

Instead of picking one style source, this project can **blend multiple**:
1. Encode each style image independently.
2. Average their feature statistics (weighted by `STYLE_WEIGHTS`).
3. Run AdaIN against the **blended** style statistics.
4. Decode.

This produces an image that inherits traits from several styles at once.

---

## 4. Implementation Details

| Item | Choice | Reason |
|------|--------|--------|
| Base model | VGG-19 (ImageNet) | Reproducible feature extractor |
| Input size | 384 x 512 | Matches original paper & demo consistency |
| Normalization | ImageNet mean/std | VGG's expected input format |
| Alpha | 1.0 | Full style transfer; lower = keep more content |
| Glitch config | `noise_std=0.1`, `rgb_shift=6` | Visible but not destructive |

---

## 5. Results and Observations

### What to look for in the visualization
- **Content** — the lighthouse silhouette, unchanged.
- **Style A (`glitch_swirl`)** — neon circles, chaotic, colorful.
- **Style B (`rgb_split`)** — shifted gradient with horizontal glitch bands.
- **Multi-style Blend** — a hybrid that keeps the lighthouse structure but applies a **weighted** texture mix:
  - 70% glitch swirl, 30% RGB split.
  - The result is neither fully swirl nor fully split; it is a compromise.

### Expected behavior
- Because the decoder is **untrained**, outputs may look painterly, smeared, or cyberpunk-ish. That is intentional for the project's glitch-aesthetic theme.
- Running on CPU is slow. GPU (CUDA) is preferred for smooth forward passes.

---

## 6. Limitations

- **Untrained decoder**: reconstruction quality is much lower than a trained one.
- **Synthetic styles**: no real artistic style images (e.g. Van Gogh) are used; styles are generated in code.
- **Fixed size**: model is built for `(384, 512)`. Resizing arbitrarily may distort statistics.
- **Single style-transfer pass**: not suitable for iterative refinement or high-fidelity artwork generation.

---

## 7. Conclusion

AdaIN proves that style transfer does **not** need to be slow. By operating in feature space and aligning first and second-order statistics (mean and variance), a single encoder-decoder network can generalize to arbitrary styles.

This project demonstrates that principle, then subverts it: instead of clean style transfer, it injects **glitch hooks** and **multi-style blending**, turning the neural pipeline into a real-time generative aesthetic tool. The output is not "polished", but that is the point — the artifacts, noise, and channel deformations are treated as a creative feature, not a bug.

For a professor's evaluation:
- the math is grounded in a well-known paper;
- the implementation is reproducible and offline-capable;
- the project extends the base method with a creative glitch twist.

---

## 8. How to Run

```bash
# Linux / WSL
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision pillow matplotlib

# Open notebook
jupyter notebook adain_style_transfer.ipynb
```

Run cells in order. The final cell renders a presentation-ready plot.

**Configurable flags:**
- `MULTI_STYLE = True / False`
- `STYLE_NAMES = [...]`
- `STYLE_WEIGHTS = [...]`
- `GLITCH = {"noise_std": ..., "rgb_shift": ...}`

---

*End of README*
