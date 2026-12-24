<div align="center">

# Multi-Frame ResUNet

**Physics-Guided Static Sequence-to-Image Atmospheric Turbulence Mitigation**

[![Technical Report](https://img.shields.io/badge/Report-PDF-2B4C7E?style=flat-square)](docs/report.pdf)
[![Pretrained Weights](https://img.shields.io/badge/Weights-best__psnr.pt-3A6B78?style=flat-square)](weights/)

*A compact, three-stage residual architecture (**6.83M parameters**) that maps an unaligned burst of $N=24$ turbulence-degraded frames to a single sharp, geometrically faithful image. Trained purely on synthetic data (`ATSyn-static`) with strong zero-shot generalization to real-world long-range footage.*

</div>

<p align="center">
  <img src="assets/hero_real_world.png" alt="Real-world zero-shot restoration results across RLR-AT, OTIS, and BVI-CLEAR" width="100%"/>
</p>

---

## Architecture

<p align="center">
  <img src="assets/architecture.png" alt="Multi-Frame ResUNet three-stage architecture diagram" width="100%"/>
</p>

A parallel *many-to-one* pipeline combining sub-pixel pre-alignment (`PreStemFlowAligner`), parameter-free physical priors ($I_{\text{FRF}}$, $I_{\text{Lucky}}$, $U_{\text{var}}$), and a 3-scale residual `NAFNet` U-Net predicting $\hat{J} = I_{\text{Lucky}}(W) + R$ via `256×256` Hann-blended overlap-tiling. Full formulation and ablations are available in the [**Technical Report**](docs/report.pdf).

---

## Visual Comparisons

### Real-World Text & 1080p Long-Range Video (Zero-Shot)

<p align="center">
  <img src="assets/visual_text_plates.png" alt="Zero-shot restoration on Turbulence-Text and RLR-AT 1080p Static Cars" width="100%"/>
</p>

### Synthetic Benchmark (`ATSyn-static`, 512×512)

<p align="center">
  <img src="assets/visual_atsyn.png" alt="Restoration examples on ATSyn-static test scenes" width="96%"/>
</p>

---

## Results

Performance of the final model (**Multi-Frame ResUNet**, $N=24$, `6.83M` params, trained for `100,000` steps on `ATSyn-static` only) evaluated zero-shot across four real-world benchmarks:

| Benchmark | Setting | Metric | Degraded Input | **Ours ($N=24$)** |
| :--- | :---: | :--- | :---: | :---: |
| **ATSyn-static** (1,000 scenes, 512²) | Synthetic | PSNR / SSIM / CW-SSIM | 21.38 dB / — / — | **26.34 dB / 0.7826 / 0.9064** |
| **Turbulence-Text** (500 words, UG2+) | Real (Zero-Shot) | Mean OCR Acc / 1-NED | 31.1% / 58.8% | **92.6% / 97.5%** *(+stab)* |
| **OTIS Fixed Patterns** (16 scenes) | Real (Zero-Shot) | SSIM / CW-SSIM | 0.298 / 0.502 | **0.463 / 0.580** *(+stab)* |
| **BVI-CLEAR** (2 static scenes) | Real (Zero-Shot) | Tenengrad Sharpness | 153.2 (1.00×) | **332.8 (2.32×)** |
| **RLR-AT Static** (24 videos, 1080p) | Real (Zero-Shot) | Tenengrad / Laplacian | 28.0 / 1.32 | **159.7 (6.02×) / 9.55 (7.41×)** |

---

## Report & Pretrained Weights

| Resource | Path | Description |
| :--- | :--- | :--- |
| **Technical Report** | [`docs/report.pdf`](docs/report.pdf) | Full methodology, EDA, ablations, SOTA benchmarks, and analysis |
| **Pretrained Weights** | [`weights/best_psnr.pt`](weights/best_psnr.pt) | Final `N=24` (`base_ch=48`, 6.83M params) checkpoint trained on `ATSyn-static` |


---

## Quickstart

### Installation

```bash
pip install -r requirements.txt
```

### Inference & Evaluation

Evaluate the pretrained checkpoint on **`ATSyn-static`** (`256×256` Hann-blended overlap-tile):

```bash
python scripts/eval.py \
  --checkpoint weights/best_psnr.pt \
  --test-root /path/to/ATSyn-static/test \
  --save-dir ./eval_vis
```

Evaluate zero-shot on **real-world benchmarks** (`OTIS`, `BVI-CLEAR`, `RLR-AT`) — add `--also-stabilize` for wind-shaken or handheld footage:

```bash
python scripts/eval_real_datasets.py \
  --otis-root /path/to/OTIS_PNG_Color \
  --bvi-root /path/to/BVI-CLEAR \
  --rlr-root /path/to/RLR_AT_static \
  --checkpoints Ours=weights/best_psnr.pt \
  --also-stabilize
```

Restore **`Turbulence-Text`** (UG2+ Track 3):

```bash
python scripts/eval_turb_text.py \
  --data-root /path/to/Turbulence-Text \
  --mode neural \
  --method-name Ours \
  --checkpoint weights/best_psnr.pt \
  --stabilize
```

### Training

```bash
# Optional (recommended): pre-convert PNG bursts to uint8 memory-mapped .npy cache
python scripts/prepare_npy_cache.py \
  --src /path/to/ATSyn-static/train \
  --dst /path/to/ATSyn-static-npy/train \
  --workers 4

# Train the default model (N=24, base_ch=48, 100k steps)
python scripts/train.py \
  --config configs/default.yaml \
  --train-root /path/to/ATSyn-static-npy/train \
  --val-root /path/to/ATSyn-static-npy/test \
  --output-dir ./runs \
  --auto-resume
```

### Verification

```bash
python -m unittest discover -s tests -v
```
