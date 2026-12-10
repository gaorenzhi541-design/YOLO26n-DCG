import argparse
from pathlib import Path
import numpy as np
import yaml
from ultralytics import YOLO
from src.register import register_yolo26n_dcg


def load_gt_keypoints(label_path: Path, imgsz: int) -> np.ndarray | None:
    if not label_path.exists():
        return None
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return None
    vals = list(map(float, lines[0].split()))
    kpts = np.array(vals[5:], dtype=np.float32).reshape(-1, 3)
    kpts[:, 0] *= imgsz
    kpts[:, 1] *= imgsz
    return kpts


def evaluate_mle(model: YOLO, data_yaml: Path, split: str, imgsz: int, conf: float):
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    split_entry = Path(cfg[split])
    split_path = split_entry if split_entry.is_absolute() else root / split_entry

    if split_path.is_file():
        img_files = [
            (Path(p) if Path(p).is_absolute() else root / p)
            for p in split_path.read_text(encoding="utf-8").splitlines()
            if p.strip()
        ]
    else:
        img_files = sorted(
            p for p in split_path.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )

    per_point_errors = []
    per_image_errors = []

    for img_path in img_files:
        label_path = Path(str(img_path).replace("images", "labels")).with_suffix(".txt")
        gt = load_gt_keypoints(label_path, imgsz)
        if gt is None:
            continue

        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, verbose=False)[0]
        if res.keypoints is None or res.keypoints.xyn.shape[0] == 0:
            continue

        pred_xy = res.keypoints.xyn[0].cpu().numpy() * imgsz
        vis_mask = gt[:, 2] > 0
        dists = np.linalg.norm(pred_xy[:, :2] - gt[:, :2], axis=-1)
        valid_dists = dists[vis_mask]
        if valid_dists.size > 0:
            per_image_errors.append(float(valid_dists.mean()))
            per_point_errors.append(np.where(vis_mask, dists, np.nan))

    if not per_image_errors:
        print("[Info] No matched ground-truth labels found for MLE computation.")
        return

    all_pts = np.vstack(per_point_errors)
    flat = all_pts[~np.isnan(all_pts)]
    print(f"\n=== Localization Error Summary ({split} split, {imgsz}x{imgsz} space, N={len(per_image_errors)} images) ===")
    print(f"Mean (image-level):   {np.mean(per_image_errors):.3f} +/- {np.std(per_image_errors, ddof=1):.3f} px")
    print(f"Mean (keypoint-level): {np.mean(flat):.3f} px | Median: {np.median(flat):.3f} px")
    print(f"P90: {np.percentile(flat, 90):.3f} px | P95: {np.percentile(flat, 95):.3f} px | Max: {np.max(flat):.3f} px")


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO26n-DCG on validation or test split.")
    parser.add_argument("--weights", type=str, default="weights/yolo26n-dcg.pt", help="Model weights path.")
    parser.add_argument("--data", type=str, default="data/acupoints.yaml", help="Dataset YAML path.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=256, help="Input image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for MLE.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or 'cpu'.")
    args = parser.parse_args()

    register_yolo26n_dcg()
    model = YOLO(args.weights)

    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz, batch=args.batch, device=args.device)
    print(f"\n=== Ultralytics OKS Pose Metrics ({args.split} split) ===")
    print(f"Precision(P): {metrics.pose.mp:.4f}")
    print(f"Recall(P):    {metrics.pose.mr:.4f}")
    print(f"mAP@0.5(P):   {metrics.pose.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.pose.map:.4f}")

    evaluate_mle(model, Path(args.data), args.split, args.imgsz, args.conf)


if __name__ == "__main__":
    main()
