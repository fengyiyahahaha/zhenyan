"""Train just the two states of the second editor button, using local MuMu captures."""
import argparse
import os
from pathlib import Path
from random import Random
import sys

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "autoplace")]
import screen
from coc_vision.detect import train, export_onnx


def prepare(folder, full, empty):
    rng = Random(132)
    device = screen.Screen(None, 2560, 1600)
    for cls, (source, left, top, height, x) in enumerate(
            [(full, 0, 33, 891, 1194), (empty, 6, 36, 885, 1201)]):
        shot = Image.open(source).convert("RGB")
        game = shot.crop((left, top, shot.width, top + height))
        panel = device.compose(game.resize((2560, 1600), Image.Resampling.BILINEAR), 2)
        crop = panel.crop((1144, 0, 1400, 256))
        for split, n in [("train", 48), ("val", 10)]:
            for kind in ("images", "labels"):
                (folder / kind / split).mkdir(exist_ok=True, parents=True)
            for i in range(n):
                dx, dy = rng.randint(-14, 3), rng.randint(-18, 18)
                im = crop.transform(crop.size, Image.Transform.AFFINE, (1, 0, -dx, 0, 1, -dy))
                label = f"{cls} {(x-1144+dx+96)/256} {(112+dy)/256} 0.75 0.203125"
                if i % 6 == 0:
                    # Negative crops have the button obscured or the panel missing.
                    label = ""
                    if i % 12:
                        ImageDraw.Draw(im).rectangle((0, 76 + dy, 255, 148 + dy), fill=(48, 48, 48))
                    else:
                        im = Image.new("RGB", crop.size, (rng.randrange(256),) * 3)
                im = ImageEnhance.Brightness(im).enhance(rng.uniform(.82, 1.15))
                im = ImageEnhance.Contrast(im).enhance(rng.uniform(.92, 1.08))
                im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.25)))
                stem = f"{cls}_{i:02}"
                im.resize((160, 160), Image.Resampling.BILINEAR).save(folder / "images" / split / (stem + ".png"))
                (folder / "labels" / split / (stem + ".txt")).write_text(label, encoding="ascii")
    (folder / "dataset.yaml").write_text(
        f"path: {folder.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names: [remove_active, remove_empty]\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="在独立目录训练编辑菜单，原始截图不打包")
    for arg in ("full", "empty", "work"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    import torch
    torch.set_num_threads(4)
    train.RUNS_DIR = work / "runs"
    prepare(work / "dataset", args.full, args.empty)
    train.main(["--data", "editor", "--folder", str(work / "dataset"), "--name", "editor",
                "--fixed", "--imgsz", "160", "--batch", "8"])
    print(export_onnx.export(train.RUNS_DIR / "editor/weights/last.pt", 160, editor=True))
