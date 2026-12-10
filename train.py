import argparse
from ultralytics import YOLO
from src.register import register_yolo26n_dcg


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO26n-DCG or official YOLO-pose baselines.")
    parser.add_argument("--cfg", type=str, default="configs/yolo26n-dcg.yaml", help="Model YAML path.")
    parser.add_argument("--data", type=str, default="data/acupoints.yaml", help="Dataset YAML path.")
    parser.add_argument("--epochs", type=int, default=75, help="Total training epochs.")
    parser.add_argument("--imgsz", type=int, default=256, help="Input image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size.")
    parser.add_argument("--optimizer", type=str, default="AdamW", help="Optimizer name.")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor.")
    parser.add_argument("--momentum", type=float, default=0.937, help="Optimizer momentum / beta1.")
    parser.add_argument("--weight-decay", type=float, default=0.0001, help="Weight decay.")
    parser.add_argument("--warmup-epochs", type=float, default=10.0, help="Warmup epochs.")
    parser.add_argument("--warmup-momentum", type=float, default=0.5, help="Warmup initial momentum.")
    parser.add_argument("--kbc-weight", type=float, default=0.1, help="KBC loss weight Omega (0 disables KBC).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (paper uses 42, 1024, 3407).")
    parser.add_argument("--device", type=str, default="0", help="CUDA device or 'cpu'.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 recommended on Windows).")
    parser.add_argument("--project", type=str, default="runs/pose", help="Output project directory.")
    parser.add_argument("--name", type=str, default="yolo26n_dcg_seed42", help="Run name.")
    return parser.parse_args()


def main():
    args = parse_args()
    register_yolo26n_dcg(kbc_weight=args.kbc_weight)

    model = YOLO(args.cfg)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=args.warmup_momentum,
        dropout=0.0,
        pretrained=False,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
