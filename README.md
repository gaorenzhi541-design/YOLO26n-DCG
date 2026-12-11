# YOLO26n-DCG: A Lightweight Dorsal Hand Acupoint Detection Model Tailored for Edge Devices

Official PyTorch zero-intrusion implementation, complete YAML configurations, image-level and perceptual-hash (`dHash`) de-duplicated split manifests, standalone training/evaluation scripts, and aligned trained weights for the paper:

**"A lightweight dorsal hand acupoint detection model YOLO26n-DCG tailored for edge devices"**

---

## 1. Overview & Architectural Comparison

**YOLO26n-DCG** is reconstructed from the official Ultralytics 2026 lightweight pose estimation architecture **`YOLO26n-pose`** (`ultralytics==8.4.32`, `configs/yolo26-pose.yaml`) for 15-point dorsal hand acupoint localization on resource-constrained edge hardware.

Relative to the official `YOLO26n-pose` baseline (`640 × 640`, `nc = 1`, `kpt_shape = [15, 3]`):
- **D-LKA (`src/dlka.py`)**: Inserted at **Layer 9** (immediately following the P5/32 `C3k2` stage at Layer 8), shifting `SPPF` to **Layer 10** while removing the `C2PSA` self-attention block.
- **Neck Reconstruction (`configs/yolo26n-dcg.yaml`)**: Replaces the deep P5/32 PAN aggregation block (**Layer 22**) with `C2fCIB` and configures the preceding neck fusion blocks (**Layers 13, 16, and 19**) with lightweight `C3k2 (c3k = False)` operators.
- **KBC Loss (`src/kbc_loss.py`)**: Augments `PoseLoss26` with a zero-inference-cost, unidirectional out-of-bounds Keypoint Bounding-box Constraint penalty (`Ω = 0.1`) via dynamic runtime registration (`src/register.py`). Passing `kbc_weight = 0.0` strictly disables KBC across both `one2many` and `one2one` branches of `E2ELoss` for fair baseline/ablation runs.

> **Zero-Intrusion Plugin Architecture**: All custom modules (`D_LKA`) and loss extensions (`KBCPoseLoss26`) are registered dynamically at runtime via `src/register.py` on top of an unmodified official `ultralytics==8.4.32` installation (Python 3.9+ compatible via `from __future__ import annotations`). **No manual modification or overwriting of files inside `site-packages/ultralytics` is required.**

| Model | Source / Configuration | Backbone Deep Context (L9–L10) | Neck PAN P5/32 (L22) | Regression Head (L23) | Params (M) | GFLOPs (`640×640`) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **YOLO26n-pose (M0)** | Official Ultralytics (`configs/yolo26-pose.yaml`) | `SPPF` (L9) + `C2PSA` (L10) | `C3k2 ([1024, True])` | `Pose26` (`end2end=True`, `reg_max=1`, OKS) | 2.84 | 7.1 |
| **YOLO26n-CIB (M2)** | Ablation (`configs/yolo26n-cib.yaml`) | `SPPF` (L9) + `C2PSA` (L10) | **`C2fCIB`** (`[1024, True, False]`) | `Pose26` (`end2end=True`, `reg_max=1`, OKS) | 2.65 | 6.9 |
| **YOLO26n-DCG (M5, Ours)** | Proposed (`configs/yolo26n-dcg.yaml`) | **`D_LKA`** (L9) + `SPPF` (L10) | **`C2fCIB`** (`[1024, True, False]`) | `Pose26` + **KBC Loss** (`Ω = 0.1`) | **2.63** | **6.8** |

---

## 2. Repository Structure

```text
YOLO26n-DCG/
├── configs/
│   ├── yolo26-pose.yaml                 # Official Ultralytics v8.4.32 baseline (M0 / M3)
│   ├── yolo26n-cib.yaml                 # CIB-only neck ablation configuration (M2)
│   └── yolo26n-dcg.yaml                 # Proposed YOLO26n-DCG configuration (M4 / M5)
├── data/
│   ├── acupoints.yaml                   # Dataset YAML for 15 dorsal hand acupoints (nc=1, kpt_shape=[15, 3])
│   └── classes.txt                      # Acupoint index mapping with WHO standard codes
├── splits/
│   ├── train.txt                        # Image-level training split manifest (595 images)
│   ├── val.txt                          # Image-level validation split manifest (170 images)
│   ├── test.txt                         # Independent test split manifest (85 images)
│   ├── test_dedup_dhash2.txt            # Strictly de-duplicated test subset excluding dHash <= 2 (53 images)
│   └── cross_split_near_duplicates.csv  # Full 64-bit perceptual dHash cross-split audit log
├── src/
│   ├── __init__.py
│   ├── dlka.py                          # Deformable Large Kernel Attention (D_LKA) module
│   ├── kbc_loss.py                      # Keypoint Bounding-box Constraint (KBCPoseLoss26, Python 3.9+ compatible)
│   └── register.py                      # Zero-intrusion runtime registration into official Ultralytics
├── weights/
│   └── yolo26n-dcg.pt                   # Final aligned PyTorch weights (640x640, lr0=0.005, seed=42, ~6.65 MB)
├── requirements.txt                     # Pinned dependencies (ultralytics==8.4.32)
├── train.py                             # Standalone aligned from-scratch training entry script
├── eval.py                              # Standalone independent test-set evaluation script (OKS, NME%, MLE)
└── README.md
```

---

## 3. Environment Setup

Verified on Windows 11 (64-bit) with **NVIDIA GeForce GTX 1650 Ti (4,096 MiB VRAM)**, **Python 3.9.25**, **PyTorch 2.8.0+cu126**, and unmodified official **Ultralytics 8.4.32**:

```bash
conda create -n yolo26-dcg python=3.9.25 -y
conda activate yolo26-dcg
pip install -r requirements.txt
```

> **Precision & Determinism Notes (GTX 1650 Ti)**:
> - Although training scripts pass `amp=True`, Ultralytics' hardware AMP verification check fails on Turing GTX 1650 Ti GPUs (where CUDA FP16 triggers gradient overflow/NaN) and automatically falls back to full **FP32** training. Desktop evaluation likewise runs in **FP32** (`half=False`).
> - Training fixes `seed=42` with `deterministic=True`; PyTorch emits a standard warning that deformable-convolution backward (`compute_grad_input`) lacks a deterministic CUDA kernel.

---

## 4. Dataset Preparation & Split Audit

1. **Image Provenance**: The 850-image benchmark comprises 800 dorsal hand images selected from the official open-source Ultralytics `hand-keypoints` repository and 50 publicly accessible non-identifiable web images. Exact image identifiers for all three splits are archived in `splits/train.txt` (595), `splits/val.txt` (170), and `splits/test.txt` (85). Custom YOLO-format annotations for the 15 acupoints are available from the corresponding author upon reasonable request for non-commercial academic research.
2. **Split & Perceptual-Hash (`dHash`) Transparency**: Because the upstream open-source collection lacks native subject-identity metadata, the 7:2:1 split is an **image-level partition**. Exact MD5 cross-split duplicates are `0`, while 64-bit `dHash` screening (`splits/cross_split_near_duplicates.csv`) identified near-duplicate sequences affecting 32 of 85 test images at `dHash <= 2`. To verify strict generalization, we provide `splits/test_dedup_dhash2.txt` (`n = 53/85`, excluding every test image with any train/val neighbor at `dHash <= 2`).
3. **Directory Layout** (matching `data/acupoints.yaml`):

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

The 15 dorsal hand acupoints (`0–14` in `data/classes.txt`, all labeled with uniform visibility flag `v = 2`) follow the WHO Standard Acupuncture Point Locations: `LI1 (Shangyang)`, `LI2 (Erjian)`, `LI3 (Sanjian)`, `LI4 (Hegu)`, `LI5 (Yangxi)`, `PC9 (Zhongchong)`, `TE1 (Guanchong)`, `TE2 (Yemen)`, `TE3 (Zhongzhu)`, `HT9 (Shaochong)`, `SI1 (Shaoze)`, `SI2 (Qiangu)`, `SI3 (Houxi)`, `SI4 (Wangu)`, and `SI5 (Yanggu)`.

---

## 5. Benchmark Results (Independent Test Set, Unified `σ = 1/15`)

All single-stage YOLO models were trained strictly from scratch (`pretrained=False`, `640 × 640`, `epochs=75`, `batch=4`, `mosaic=0.0`, `fliplr=0.0`, `AdamW`, `cos_lr=True`, `seed=42`) and benchmarked on the identical **85-image independent test set** and identical desktop GPU (**NVIDIA GTX 1650 Ti, FP32**). Primary localization accuracy is reported using scale-invariant bounding-box-diagonal **Normalized Mean Error (`NME%`)** alongside native-resolution pixel **MLE**.

| Model (`n = 85`, `σ = 1/15`) | Params / GFLOPs | Test mAP@0.5 (%) | Test mAP@0.5:0.95 (%) | Mean OKS (`σ=0.025`) | MLE_px Mean / Med | NME(%) Mean [95% CI] / Med / **P95** | De-Dup (`n = 53`) NME Mean / **P95** | Desktop Latency / FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HRNet-W32` *(Top-Down, GT-Box)\** | 28.54M / 7.7† | 99.01 | 98.79 | 0.8908 | 3.41 / 1.90 | 1.043 [0.963, 1.133] / 0.812 / 2.690 | 1.076 / 2.836 | 64.91 ms / 15.4 |
| `YOLOv8n-pose` (`lr0=0.01`) | 3.25M / 9.0 | 92.79 | 88.14 | 0.6850 | 27.08 / 3.91 | 4.681 [3.121, 6.595] / 1.730 / 11.149 | 6.002 / 50.887 | 9.77 ms / 102.4 |
| `YOLO11n-pose` (`lr0=0.005`) | 2.82M / 7.2 | 93.22 | 89.26 | 0.7071 | 26.86 / 3.68 | 4.656 [3.024, 6.656] / 1.643 / 20.601 | 5.885 / 48.341 | 8.38 ms / 119.4 |
| `YOLO26n-pose M0` (`lr0=0.005`) | 2.84M / 7.1 | 97.20 | 88.71 | 0.6993 | 10.23 / 3.87 | 2.363 [1.973, 2.869] / 1.672 / 6.606 | 2.698 / 8.399 | 8.33 ms / 120.0 |
| **`YOLO26n-DCG` (`M5, lr0=0.005`)** | **2.63M / 6.8** | **97.36** | **89.33** | **0.7160** | **9.71 / 3.66** | **2.397 [1.877, 3.105] / 1.606 / 5.366** | **2.768 / 7.703** | **9.54 ms / 104.8** |

*\*HRNet-W32 is a two-stage top-down upper-bound reference supplied with oracle ground-truth hand bounding boxes; †7.7 GFLOPs reflects only the `256 × 256` pose crop excluding any external hand detector.*

---

## 6. Usage: Inference, Training & Evaluation

### 6.1 Quick Inference with Provided Weights
```python
from ultralytics import YOLO
from src.register import register_yolo26n_dcg

# Register D_LKA non-invasively before loading custom weights
register_yolo26n_dcg(kbc_weight=0.1)

model = YOLO("weights/yolo26n-dcg.pt")
results = model.predict(source="your_hand_image.jpg", imgsz=640, conf=0.25)
```

### 6.2 Aligned From-Scratch Training (Reproducing Paper Protocol)
All aligned YOLO experiments train from scratch (`pretrained=False`) at `640 × 640` for `75` epochs (`batch=4`, `patience=0`, `mosaic=0.0`, `fliplr=0.0`, `AdamW`, `cos_lr=True`, `lrf=0.01`, `weight_decay=1e-4`, `warmup_epochs=10.0`, `seed=42`):

```bash
# Train proposed YOLO26n-DCG (M5, optimal lr0=0.005)
python train.py --cfg configs/yolo26n-dcg.yaml --data data/acupoints.yaml --imgsz 640 --lr0 0.005 --seed 42 --kbc-weight 0.1

# Train aligned YOLO26n-pose baseline (M0, KBC strictly disabled)
python train.py --cfg configs/yolo26-pose.yaml --data data/acupoints.yaml --imgsz 640 --lr0 0.005 --seed 42 --kbc-weight 0.0

# Train CIB-only neck ablation (M2, KBC strictly disabled)
python train.py --cfg configs/yolo26n-cib.yaml --data data/acupoints.yaml --imgsz 640 --lr0 0.01 --seed 42 --kbc-weight 0.0

# Train KBC-only ablation (M3)
python train.py --cfg configs/yolo26-pose.yaml --data data/acupoints.yaml --imgsz 640 --lr0 0.01 --seed 42 --kbc-weight 0.1
```

### 6.3 Evaluation on the Independent Test Split
```bash
python eval.py --weights weights/yolo26n-dcg.pt --data data/acupoints.yaml --split test --imgsz 640
```

Evaluation computes single-class (`nc = 1`, class `"hand"`) pose metrics at `conf = 0.001` under the uniform OKS constant `σ = 1/15 ≈ 0.0667` (`κ = 2/15 ≈ 0.1333`, scale `s = sqrt(0.53 * w_gt * h_gt)`), along with scale-invariant bounding-box-diagonal `NME(%)` and native-resolution pixel `MLE` quantile distributions (`Mean`, `Median`, `P90`, `P95`, `Max`).

---

## 7. Edge Deployment (ONNX / TensorRT)

To export the aligned `weights/yolo26n-dcg.pt` checkpoint to ONNX and compile a TensorRT FP16 engine on **NVIDIA Jetson Orin Nano** (native JetPack 5.x / TensorRT 8.5+ stack):

```python
from ultralytics import YOLO
from src.register import register_yolo26n_dcg

register_yolo26n_dcg(kbc_weight=0.1)
model = YOLO("weights/yolo26n-dcg.pt")
model.export(format="onnx", imgsz=256, simplify=True)  # or imgsz=640
```

```bash
trtexec --onnx=weights/yolo26n-dcg.onnx --saveEngine=yolo26n-dcg_fp16.engine --fp16
```

In our single-model pre-clinical laboratory prototype demonstration on Jetson Orin Nano (MAXN mode, `batch = 1`, `256 × 256` streaming input), onboard INA3221 rail telemetry (`tegrastats`/`jtop`) recorded `49.40 ms` pure GPU compute latency, `50.25 ms` mean (`49.79 ms` median) end-to-end latency (`19.90 FPS`), `7.1 W` average board power, and `2.2 GB` system memory footprint.

---

## 8. Intended Scope & Clinical Safety Disclaimer

This repository and its pre-trained weights are provided strictly for **pre-clinical academic research, non-invasive external auxiliary localization prototypes, and visual reference**. Per-acupoint quantile profiling on the independent test set revealed elevated tail errors at fingertip Jing-Well (`LI1, PC9, TE1, HT9, SI1`: P95 NME `4.98%–8.93%`) and wrist-margin (`LI5, SI4, SI5`) landmarks. **Accordingly, this model MUST NOT be used to guide invasive filiform needling at fingertip Jing-Well acupoints or any invasive puncture procedure.**

---

## 9. Citation

If you find this repository helpful in your research, please cite our work and the official Ultralytics YOLO26 framework:

```bibtex
@article{jocher2026yolo26,
  title={Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models},
  author={Jocher, Glenn and Qiu, Jing and Liu, Mengyu and Lyu, Shuai and Akyon, Fatih Cagatay and Kalfaoglu, Muhammet Esat},
  journal={arXiv preprint arXiv:2606.03748},
  year={2026}
}
```
