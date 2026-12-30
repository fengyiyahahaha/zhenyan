from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = ROOT / "runs"
YOLO_DIR = ROOT / "data" / "yolo"

PRESETS = {
    "editor": {
        "model": str(ROOT / "tools" / "editor_yolo.yaml"),
        "epochs": 40,
        "patience": 0,
        "name": "editor",
        "nbs": 8,
    },
    "findthisbase": {
        "model": "yolo11s.pt",
        "epochs": 150,
        "patience": 40,
        "name": "findthisbase_s",
        "nbs": 64,
    },
    "th19": {
        "model": str(RUNS_DIR / "findthisbase_s" / "weights" / "best.pt"),
        "epochs": 300,
        "patience": 100,
        "name": "th19_s",
        "nbs": 4,
    },
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练建筑检测模型")
    parser.add_argument("--data", choices=sorted(PRESETS), default="findthisbase", help="用哪个数据集")
    parser.add_argument("--model", help="起始权重。默认：13 本用官方 yolo11s.pt，19 本用训好的 13 本模型")
    parser.add_argument("--epochs", type=int, help="把全部训练图片看多少遍。默认：13 本 150，19 本 300")
    parser.add_argument("--patience", type=int,
                        help="验证集连续多少轮没进步就提前停，0 表示不提前停。默认：13 本 40，19 本 100")
    parser.add_argument("--nbs", type=int, help="攒够多少张图更新一次参数。默认：13 本 64，19 本 4")
    parser.add_argument("--folder", help="数据集目录。默认 data/yolo/<--data 的名字>。用它时必须同时写 --name")
    parser.add_argument("--fixed", action="store_true",
                        help="轮数定死：不提前停，也不每轮验证（快一些）。结果看 last.pt，不看 best.pt")
    parser.add_argument("--imgsz", type=int, default=1280, help="训练时把图片缩放到多大（长边像素）")
    parser.add_argument("--batch", type=int, default=4, help="每次同时送进显卡的图片数，显存不够就调小")
    parser.add_argument("--name", help="这次训练的名字，结果存到 runs/<名字>/。默认：findthisbase_s 或 th19_s")
    parser.add_argument("--overwrite", action="store_true", help="同名的结果目录里已经有模型也照样盖掉")
    args = parser.parse_args(argv)
    if args.folder and not args.name:
        parser.error("--folder 要和 --name 一起写，免得覆盖默认目录里的模型")
    for key, value in PRESETS[args.data].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    for other, preset in PRESETS.items():
        if other != args.data and args.name == preset["name"]:
            parser.error(f"--name {args.name} 是 {other} 的结果目录，会覆盖那边的模型，换一个名字")
    return args


def check_dataset(folder: Path) -> str | None:
    if not (folder / "dataset.yaml").is_file():
        return f"没有 {folder / 'dataset.yaml'}"
    for split in ("train", "val"):
        images = folder / "images" / split
        if not images.is_dir() or not any(f.suffix.lower() in IMAGE_SUFFIXES for f in images.iterdir()):
            return f"{images} 里没有图片"
    return None


def main(argv=None) -> None:
    args = parse_args(argv)
    folder = Path(args.folder) if args.folder else YOLO_DIR / args.data
    problem = check_dataset(folder)
    if problem:
        script = "prepare_th19" if args.data == "th19" else "prepare_dataset"
        raise SystemExit(f"{problem}。先运行 python -m coc_vision.detect.{script}，看它有没有跳过图片")

    if (RUNS_DIR / args.name / "weights" / "last.pt").is_file() and not args.overwrite:
        raise SystemExit(f"runs/{args.name}/ 里已经有模型，会被盖掉。换一个 --name，或者加 --overwrite")
    from ultralytics import YOLO

    model = YOLO(args.model)
    # The menu always has a fixed orientation and is trained on a small region.
    options = dict(scale=0.5, workers=4)
    if args.data == "editor":
        options.update(scale=0.06, workers=0, device="cpu", amp=False, cache="ram",
                       mosaic=0.0, translate=0.025, hsv_s=0.12, hsv_v=0.10,
                       hsv_h=0.01, plots=False, optimizer="AdamW", lr0=0.003,
                       warmup_epochs=2, verbose=False)
    model.train(
        data=str((folder / "dataset.yaml").resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=True,
        fliplr=0.0,
        patience=0 if args.fixed else args.patience,
        val=not args.fixed,
        nbs=args.nbs,
        seed=0,
        **options,
    )


if __name__ == "__main__":
    main()
