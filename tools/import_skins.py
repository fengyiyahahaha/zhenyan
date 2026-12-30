"""从阵研 2.4 的只读外观库提取 34 种国服外观和 4 个近景特征。"""
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def build(archive: Path):
    classes = json.loads((ROOT / "data/buildings.json").read_text("utf8"))["buildings"]
    ids = {b["name_zh"]: b["id"] for b in classes}
    tree = ast.parse((archive / "elements.py").read_text("utf-8-sig"))
    ink = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                and any(getattr(t, "id", "") == "SKINS" for t in n.targets)))
    rows = [(c, "墨绘山海", label, f"skin09/{key}.png", x, y, w, None) for c, label, _, key, x, y, w in ink]
    for r in json.loads((archive / "skin10/index.json").read_text("utf8")):
        rows.append((r["name"], r["series"], r["label"], f"skin10/{r['number']}.png",
                     r["x"], r["y"], r["size"], r["sha256"]))
    labels = {(series, c): label for c, series, label, *_ in rows}
    if len(rows) != 34 or len(labels) != 34 or len({s for s, _ in labels}) != 5:
        raise ValueError("需要完整的五套皮肤索引，共 34 种外观")
    for key, x, y, size, c in json.loads((archive / "eval15/samples.json").read_text("utf8")):
        rows.append((c, "墨绘山海", labels["墨绘山海", c], f"blind15/{int(key)}.jpg", x, y, size, None))

    patches, manifest = [], []
    for c, series, label, rel, x, y, size, expected in rows:
        path = archive / rel
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and expected != sha:
            raise ValueError(f"来源校验失败 {rel}")
        with Image.open(path) as im:
            r = size // 2
            if r < 16 or min(x, y, im.width - x, im.height - y) < r:
                raise ValueError(f"局部超出画面 {rel}")
            patch = im.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR, (x-r, y-r, x+r, y+r))
            patches.append(np.asarray(patch))
        manifest.append(dict(type=ids[c], series=series, name=label, source=rel, sha256=sha, crop=[x, y, size]))
    path = ROOT / "data/cn_skins.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, patches=np.stack(patches), manifest=json.dumps(manifest, ensure_ascii=False))
    path.with_suffix(".tmp").replace(path)
    print(len(labels), "种外观", len(patches), "个局部特征", path.stat().st_size, "字节")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
