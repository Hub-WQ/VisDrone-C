import argparse
from ultralytics import RTDETR

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="训练用 data.yaml 路径")
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--name", default="rtdetr_l_seed42")
args = parser.parse_args()

model = RTDETR("rtdetr-l.pt")
model.train(
    data=args.data,
    epochs=100,
    imgsz=640,
    batch=args.batch,
    device=0,
    optimizer="AdamW",
    lr0=2e-4,
    weight_decay=1e-4,
    patience=20,
    seed=42,
    project="outputs/runs",
    name=args.name,
    workers=8,
)
