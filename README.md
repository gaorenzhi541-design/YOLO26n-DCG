# YOLO26n-DCG: A Lightweight Dorsal Hand Acupoint Detection Model Tailored for Edge Devices

Official PyTorch implementation, complete YAML configurations, subject-independent split manifests, standalone training/evaluation scripts, and trained weights for the paper:

**"A lightweight dorsal hand acupoint detection model YOLO26n-DCG tailored for edge devices"**

---

## 1. Overview & Architectural Comparison

**YOLO26n-DCG** is reconstructed from the official Ultralytics 2026 lightweight pose estimation model **`YOLO26n-pose`** (`ultralytics==8.4.32`, `configs/yolo26-pose.yaml`) for 15-point dorsal hand acupoint localization on resource-constrained edge devices.

Relative to the official `YOLO26n-pose` baseline (`256 × 256`, `nc = 1`, `kpt_shape = [15, 3]`):
- **D-LKA (`src/dlka.py`)**: Inserted at **Layer 9** (immediately following the P5/32 `C3k2` stage at Layer 8), shifting `SPPF` to **Layer 10** while removing the `C2PSA` self-attention block.
- **Neck Reconstruction (`configs/yolo26n-dcg.yaml`)**: Replaces the deep P5/32 PAN aggregation block (**Layer 22**) with native `C2fCIB` and configures the preceding neck fusion blocks (**Layers 13, 16, and 19**) with lightweight `C3k2 (c3k = False)` operators.
- **KBC Loss (`src/kbc_loss.py`)**: Augments `PoseLoss26` with a unidirectional out-of-bounds Keypoint Bounding-box Constraint penalty ($\Omega = 0.1$) via non-invasive runtime registration (`src/register.py`).

> **Non-Invasive Design**: All custom modules (`D_LKA`) and loss extensions (`KBCPoseLoss26`) are registered dynamically at runtime via `src/register.py`. **No manual modification or overwriting of files inside the installed `ultralytics` package is required.**

| Model | Source / Release | Backbone Deep Context (L9–L10) | Neck PAN P5/32 (L22) | Regression Head (L23) | Params (M) | GFLOPs |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **YOLO26n-pose** | Official Ultralytics (`v8.4.32`) | `SPPF` (L9) + `C2PSA` (L10) | `C3k2 ([1024, True])` | `Pose26` (`end2end=True`, `reg_max=1`, OKS) | 2.84 | 7.1 |
| **YOLO26n-DCG (Ours)** | Reconstructed from `YOLO26n-pose` | **`D_LKA`** (L9) + `SPPF` (L10) | **`C2fCIB`** (`[1024, True, False]`) | `Pose26` + **KBC Loss** ($\Omega = 0.1$) | **2.63** | **6.8** |

---

## 2. Repository Structure

```text
YOLO26n-DCG/
├── configs/
│   ├── yolo26-pose.yaml     # Official Ultralytics v8.4.32 baseline configuration
│   └── yolo26n-dcg.yaml     # Proposed YOLO26n-DCG configuration (nc=1, kpt_shape=[15, 3])
├── data/
│   ├── acupoints.yaml       # Dataset configuration for 15 dorsal hand acupoints
│   └── classes.txt          # Acupoint index mapping with WHO standard codes
├── splits/
│   ├── train.txt            # Subject-independent training split manifest (595 images)
│   ├── val.txt              # Subject-independent validation split manifest (170 images)
│   └── test.txt             # Independent test split manifest (85 images)
├── src/
│   ├── __init__.py
│   ├── dlka.py              # Deformable Large Kernel Attention (D_LKA) module
│   ├── kbc_loss.py          # Keypoint Bounding-box Constraint (KBCPoseLoss26)
│   └── register.py          # Non-invasive runtime registration into Ultralytics
├── weights/
│   ├── yolo26n-dcg.pt       # Trained PyTorch weights (256x256)
│   └── yolo26n-dcg.onnx     # Exported ONNX model for TensorRT FP16 deployment
├── requirements.txt         # Pinned dependencies (ultralytics==8.4.32)
├── train.py                 # Standalone training entry script
├── eval.py                  # Standalone evaluation entry script (OKS mAP & MLE)
└── README.md
```

---

## 3. Environment Setup

Tested on Windows 11 (64-bit) with **Python 3.9.25**, **PyTorch 2.8.0 (CUDA 12.6)**, and official **Ultralytics 8.4.32**:

```bash
conda create -n yolo26-dcg python=3.9.25 -y
conda activate yolo26-dcg
pip install -r requirements.txt
```

---

## 4. Dataset Preparation

1. Obtain the dorsal hand images (800 selected from the official Ultralytics `hand-keypoints` dataset and 50 from publicly accessible sources; the custom annotated dataset is available from the corresponding author upon reasonable request for non-commercial academic research).
2. Organize the dataset directory as specified in `data/acupoints.yaml` and `splits/`:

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

The 15 target dorsal hand acupoints (indices `0–14` in `data/classes.txt`) follow the WHO standard acupuncture nomenclature: `LI1 (shangyang)`, `LI2 (erjian)`, `LI3 (sanjian)`, `LI4 (hegu)`, `LI5 (yangxi)`, `PC9 (zhongchong)`, `TE1 (guanchong)`, `TE2 (yemen)`, `TE3 (zhongzhu)`, `HT9 (shaochong)`, `SI1 (shaoze)`, `SI2 (qiangu)`, `SI3 (houxi)`, `SI4 (wangu)`, and `SI5 (yanggu)`.

---

## 5. Training & Evaluation

### 5.1 Quick Inference with Provided Weights
```python
from ultralytics import YOLO
from src.register import register_yolo26n_dcg

# Register D_LKA non-invasively before loading weights
register_yolo26n_dcg()

model = YOLO("weights/yolo26n-dcg.pt")
results = model.predict(source="your_hand_image.jpg", imgsz=256, conf=0.25)
```

### 5.2 Training from Scratch (Reproducing Paper Settings)
All models in the paper are trained from scratch (`pretrained=False`) at `256 × 256` resolution for `75` epochs (`batch=4`, `AdamW`, `lr0=0.01`, `lrf=0.01`, `weight_decay=0.0001`, `warmup_epochs=10.0`) across three random seeds (`42`, `1024`, `3407`):

```bash
# Train proposed YOLO26n-DCG (repeat with --seed 42, 1024, 3407)
python train.py --cfg configs/yolo26n-dcg.yaml --data data/acupoints.yaml --seed 42 --kbc-weight 0.1

# Train official YOLO26n-pose baseline (M0)
python train.py --cfg configs/yolo26-pose.yaml --data data/acupoints.yaml --seed 42 --kbc-weight 0.0
```

### 5.3 Evaluation on the Independent Test Split
```bash
python eval.py --weights weights/yolo26n-dcg.pt --data data/acupoints.yaml --split test --imgsz 256
```

This script reports standard Ultralytics OKS pose metrics (`Precision`, `Recall`, `mAP@0.5`, `mAP@0.5:0.95`) along with localization error statistics (`Mean`, `Median`, `P90`, `P95`, and `Max` pixel errors in the `256 × 256` network input space).

---

## 6. Edge Deployment (ONNX / TensorRT)

The exported ONNX model is provided in `weights/yolo26n-dcg.onnx`. On NVIDIA Jetson devices, compile the FP16 TensorRT engine via `trtexec`:

```bash
trtexec --onnx=weights/yolo26n-dcg.onnx --saveEngine=yolo26n-dcg_fp16.engine --fp16
```

---

## 7. Citation

If you find this repository helpful in your research, please cite our work and the official Ultralytics YOLO26 framework:

```bibtex
@article{jocher2026yolo26,
  title={Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models},
  author={Jocher, Glenn and Qiu, Jing and Liu, Mengyu and Lyu, Shuai and Akyon, Fatih Cagatay and Kalfaoglu, Muhammet Esat},
  journal={arXiv preprint arXiv:2606.03748},
  year={2026}
}
```
