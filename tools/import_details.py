"""从原预览和独立近景生成同类皮肤对照库。无需读入评估用的 23 张图。"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INK, RIVER, SHADOW, CLOUD, QIN = "墨绘山海", "清明上河图", "皮影闹新春", "青云仙域", "龙御九州"


def build(archive, pilot):
    with np.load(ROOT / "data/cn_skins.npz", allow_pickle=False) as bank:
        original = json.loads(str(bank["manifest"]))
    names = {b["name_zh"]: b["id"] for b in json.loads((ROOT / "data/buildings.json").read_text("utf8"))["buildings"]}
    labels = {(r["type"], r["series"]): r["name"] for r in original}
    rows, tiles = [], []

    def add(path, kind, series, x, y, size):
        with Image.open(path) as image:
            radius = size // 2
            if min(x, y, image.width - x, image.height - y) < radius:
                raise ValueError(f"裁区越界 {path.name}")
            box = (x - radius, y - radius, x + radius, y + radius)
            crop = image.convert("RGB").resize((20, 20), Image.Resampling.BILINEAR, box)
        rows.append(dict(type=kind, series=series, name=labels[kind, series] if series else "",
                         source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), box=box))
        tiles.append(np.asarray(crop))

    for r in original:
        path = archive / r["source"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(path)
        add(path, r["type"], r["series"], *r["crop"])

    # 原预览裁区主要覆盖瓶身。左下方这只瓶保留了辨认低液位时需要的底座。
    for key, series in (("7782", SHADOW), ("7790", RIVER), ("7798", CLOUD)):
        add(archive / "skin10" / (key + ".png"), names["圣水瓶"], series, 370, 473, 114)

    for stamp, x, y, size, cls in json.loads((archive / "eval14/samples.json").read_text("utf8")):
        if (names.get(cls), INK) in labels:
            path, = (pilot / "图片建筑识别").glob(f"Screenshot_20261223_{stamp}_*.jpg")
            add(path, names[cls], INK, x, y, size)

    kinds = "圣水收集器 圣水瓶 金矿 储金罐 暗黑重油钻井 暗黑重油罐".split()
    centers = [(489, 244), (640, 270), (486, 239), (640, 330), (562, 302), (638, 347)]
    for tag, series in (("d", QIN), ("s", RIVER), ("q", CLOUD)):
        for i, (cls, (x, y)) in enumerate(zip(kinds, centers), 1):
            key = f"{tag}{i}b"
            if key == "d2b":
                key, x, y = "d2", 559, 324
            add(pilot / "wardrobe" / f"{key}.png", names[cls], series, x, y, 88)

    # 早期实战局部只从这些已核对来源提取。每类至多选两处，留其他抓图做复测。
    selected = {"7740": QIN, "7744": INK, "7746": CLOUD, "7747": SHADOW, "7756": RIVER, "7760": SHADOW}
    used = {}
    with (archive / "战术地图/皮肤复测11.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key, cls = row["原图"], row["目视暂定类别"]
            if key not in selected or used.get((key, cls), 0) >= 2:
                continue
            folder = "attack04" if key < "7752" else "attack05"
            x, y = int(row["原X"]), int(row["校正Y"])
            add(archive / folder / (key + ".jpg"), names[cls], selected[key], x, y, 132 if key == "7740" else 104)
            used[key, cls] = used.get((key, cls), 0) + 1

    # 同类普通建筑也参加比较，覆盖等级差异和资源空、满两种状态。
    for key, x, y, cls, series in (
        ("7743", 766, 894, "暗黑重油罐", INK),
        ("7743", 1080, 788, "圣水瓶", ""),
        ("7744", 1180, 888, "圣水瓶", ""),
        ("7744", 1043, 785, "储金罐", ""),
        ("7744", 1740, 373, "金矿", ""),
        ("7744", 1553, 1030, "暗黑重油钻井", ""),
        ("7744", 1459, 957, "暗黑重油罐", SHADOW),
        ("7746", 1770, 482, "圣水瓶", ""),
        ("7746", 1864, 553, "储金罐", ""),
        ("7746", 1401, 611, "圣水收集器", ""),
        ("7746", 1678, 273, "暗黑重油罐", ""),
        ("7747", 1078, 159, "储金罐", ""),
        ("7747", 959, 103, "暗黑重油罐", ""),
        ("7747", 2241, 249, "暗黑重油钻井", ""),
    ):
        add(archive / "attack04" / (key + ".jpg"), names[cls], series, x, y, 144 if key == "7743" else 116)
    add(archive / "attack05/7758.jpg", names["圣水收集器"], CLOUD, 830, 785, 114)
    defaults = [(1434, 512, "圣水瓶"), (789, 899, "暗黑重油罐"), (533, 469, "金矿"), (661, 360, "圣水收集器"),
                (1629, 559, "兵营"), (1532, 634, "储金罐"), (1532, 539, "暗黑重油钻井")]
    for x, y, cls in defaults:
        add(ROOT / "data/screenshots/th19_01.jpg", names[cls], "", x, y, 74)
    output = ROOT / "data/cn_details.npz"
    with output.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, patches=np.stack(tiles), manifest=json.dumps(rows, ensure_ascii=False))
    output.with_suffix(".tmp").replace(output)
    print(len(tiles), "个局部", len({r["sha256"] for r in rows}), "个来源", output.stat().st_size, "字节")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
