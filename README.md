# YOLO26n-DCG: A Lightweight Dorsal Hand Acupoint Detection Model Tailored for Edge Devices

Official PyTorch implementation, model configurations, split manifests, and trained weights for **"A lightweight dorsal hand acupoint detection model YOLO26n-DCG tailored for edge devices"**.

## 1. Overview & Architectural Comparison
**YOLO26n-DCG** is reconstructed from the official Ultralytics 2026 lightweight pose model **`YOLO26n-pose`** (`ultralytics==8.4.32`, `configs/yolo26-pose.yaml`) for 15-point dorsal hand acupoint localization:
- **D-LKA (`src/dlka.py`)**: Inserted at Layer 9 (immediately following P5/32 `C3k2` at Layer 8), shifting `SPPF` to Layer 10 and removing `C2PSA`.
- **Neck Reconstruction (`configs/yolo26n-dcg.yaml`)**: Replaces the deep P5/32 PAN block (Layer 22) with native `C2fCIB` and configures neck Layers 13, 16, and 19 with lightweight `C3k2 (c3k=False)`.
- **KBC Loss (`src/kbc_loss.py`)**: Augments `PoseLoss26` with a unidirectional out-of-bounds penalty ($\Omega = 0.1$) via non-invasive runtime registration (`src/register.py`)—**no modification of the installed `ultralytics` package is required**.

## 2. Repository Structure
```text
YOLO26n-DCG/
├── configs/
│   ├── yolo26-pose.yaml     # Official Ultralytics v8.4.32 baseline config
│   └── yolo26n-dcg.yaml     # Proposed YOLO26n-DCG config (nc=1, kpt_shape=[15, 3])
├── data/
│   ├── acupoints.yaml       # Dataset config for 15 dorsal hand acupoints
│   └── classes.txt          # Acupoint index mapping (WHO codes)
├── splits/
│   ├── train.txt            # Subject-independent training split (595 images)
│   ├── val.txt              # Subject-independent validation split (170 images)
│   └── test.txt             # Independent test split (85 images)
├── src/
│   ├── dlka.py              # Deformable Large Kernel Attention (D_LKA)
│   ├── kbc_loss.py          # Keypoint Bounding-box Constraint (KBCPoseLoss26)
│   └── register.py          # Non-invasive runtime registration into Ultralytics
├── weights/
│   ├── yolo26n-dcg.pt       # Trained PyTorch weights (256x256)
│   └── yolo26n-dcg.onnx     # Exported ONNX model for TensorRT deployment
├── requirements.txt         # Pinned dependencies (ultralytics==8.4.32)
├── train.py                 # Standalone training entry script
└── eval.py                  # Standalone evaluation entry script (OKS mAP & MLE)
