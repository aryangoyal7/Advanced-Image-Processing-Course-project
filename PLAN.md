# CS754 Project Plan
## Early Vision Circuits in Inverse Problem Networks

---

## Core Idea

Train a small CNN denoiser on grayscale images. Analyze what its filters learn — specifically whether they recover Gabor-like structures predicted by classical denoising theory (K-SVD, BM3D). Use only reliable, low-risk analysis techniques.

**Dropped from proposal:** activation maximization, circuit tracing, color-opponent analysis, ImageNet comparison.  
**Why:** too finicky / uncertain outcome for a course project.

**Kept:** direct filter visualization, Gabor cosine similarity, DCT sparsity, top-K patch analysis, ablation.  
**Why:** guaranteed to produce clean results — Gabor-like layer-1 filters in CNN denoisers are empirically reliable.

---

## Architecture

- 5 conv layers, 64 channels throughout, 3×3 kernels
- BatchNorm + ReLU after each conv (no skip connections)
- Input/output: grayscale (1 channel)
- Trained at fixed noise level σ = 25 (AWGN)

No skip connections because residual shortcuts would make intermediate feature maps encode the noise residual rather than a reconstructed signal, making visualization of intermediate layers harder to interpret.

---

## Week-by-Week Plan

### Week 1 — Data Pipeline + Training

**Tasks:**
1. Download BSDS500 (400 train / 100 test images)
2. Patch extraction: 40×40 patches, stride 10, from training images → ~120k patches after 8-fold augmentation (horizontal flip + 4 rotations × 2)
3. Add AWGN at σ=25 to each patch at training time (on-the-fly)
4. Train with Adam (lr=1e-3, halve at plateau), MSE loss, batch size 128, ~30 epochs
5. Validate on 50 BSDS500 test images; target PSNR ≥ 28 dB

**Deliverable:** trained model checkpoint, loss/PSNR training curves

---

### Week 2 — Layer-1 Filter Analysis

**Tasks:**

**Visualization (trivial):**
- Layer-1 weight tensor shape: (64, 1, 3, 3) — each filter is a 3×3 image
- Plot all 64 filters as an 8×8 grid, normalized to [0,1]

**Gabor cosine similarity:**
- Generate Gabor filter bank: 8 orientations (0°–157.5°) × 4 spatial frequencies × 2 phases (0°, 90°) = 64 Gabor filters, each cropped to 3×3
- For each of the 64 learned filters: compute cosine similarity with all 64 Gabor filters, record the maximum (nearest-neighbor similarity)
- Report: histogram of similarities; fraction of neurons with similarity > 0.85 (threshold from V1 neuroscience literature)

**DCT sparsity:**
- For each learned filter: compute 2D DCT of the 3×3 weight matrix; count coefficients with |value| > 10% of max coefficient (ℓ0 proxy)
- Do the same for 64 random Gaussian filters (same shape)
- Report: mean ± std of sparsity for learned vs. random

**Deliverable:** filter grid figure, Gabor similarity histogram, DCT sparsity table

---

### Week 3 — Top-K Patch Analysis (Layers 2–3)

This replaces activation maximization with a simpler and equally interpretable method.

**Method:**
- Extract all 40×40 non-overlapping patches from BSDS500 test images (~5k patches)
- Run forward pass through the trained network; record intermediate activations at layers 2 and 3
- For each neuron (channel) in each layer: find the 20 patches with the highest mean activation (top-K)
- Display top-20 patches as a 4×5 mosaic

**Manual taxonomy:**
Group neurons into families based on what top-K patches show. Expected families:
- Oriented edge detectors (different angles)
- High-frequency / texture-sensitive units
- Low-frequency / smooth-region units
- Corner or junction detectors (if any)

**Deliverable:** mosaic figures for ~6 representative neurons per layer (layers 2 and 3); informal taxonomy table listing family name, count, and description

---

### Week 4 — Ablation Study

**Method:**
From the Week 3 taxonomy, assign each layer-1 and layer-2 neuron to a family. Then:
- Zero out each family's activations at inference time: `feature_map[:, family_indices, :, :] = 0`
- Run denoising on 50 BSDS500 test images
- Record PSNR for each ablation condition

**Conditions to test:**
1. No ablation (baseline)
2. Zero out oriented-edge detectors (layer 1)
3. Zero out high-frequency units (layer 1)
4. Zero out low-frequency units (layer 1)
5. Zero out all layer-2 neurons (to check how much layer 1 alone matters)

**Deliverable:** table of PSNR under each ablation; this quantifies the functional importance of each filter family for actual denoising performance

---

### Week 5 — Writeup

**Figures:**
1. Layer-1 filter visualization grid (8×8)
2. Gabor cosine similarity histogram with 0.85 threshold line
3. Representative top-K patch mosaics for layers 2–3

**Tables:**
1. DCT sparsity: learned filters vs. random baseline (mean ± std)
2. PSNR under ablation of each neuron family

**Discussion:**
- Compare layer-1 findings to Olah et al. (InceptionV1, classification): both should show Gabor-like structure → supports universality of early features across tasks
- Compare to K-SVD atoms: DCT sparsity result connects to sparse coding theory
- Ablation table: which filter families are load-bearing for denoising vs. incidental

---

## File Structure

```
project/
├── data/
│   └── BSDS500/              # download separately
├── src/
│   ├── dataset.py            # patch extraction + augmentation
│   ├── model.py              # 5-layer CNN architecture
│   ├── train.py              # training loop
│   ├── analyze_filters.py    # layer-1 visualization, Gabor fit, DCT sparsity
│   ├── topk_patches.py       # top-K activating patch extraction
│   └── ablation.py           # neuron family zeroing + PSNR measurement
├── checkpoints/              # saved model weights
├── results/                  # figures and tables
├── cs754_project_proposal.pdf
└── PLAN.md
```

---

## Evaluation Checklist

- [ ] PSNR on BSDS500 test set ≥ 28 dB (validates network is working)
- [ ] Fraction of layer-1 filters with Gabor similarity > 0.85 (main quantitative claim)
- [ ] DCT sparsity: learned < random (confirms structured, not random, filters)
- [ ] Top-K mosaics show interpretable patterns (visual sanity check)
- [ ] Ablation: oriented-edge family ablation causes largest PSNR drop (expected)

---

## References

1. Olah et al. "An Overview of Early Vision in InceptionV1." Distill, 2020.
2. Cammarata et al. "Curve Detectors." Distill, 2020.
3. Olah et al. "Feature Visualization." Distill, 2017.
4. Zhang et al. "DnCNN." IEEE TIP, 2017.
5. Elad & Aharon. "K-SVD." IEEE TIP, 2006.
6. Dabov et al. "BM3D." IEEE TIP, 2007.
7. Martin et al. "BSDS500." ICCV, 2001.
