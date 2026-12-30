"""在原检测网格上核对国服资源建筑和兵营的皮肤。"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from coc_vision.checklist import LEAVE, middle_of
from coc_vision.detect.evidence import FLOOR, choose
from coc_vision.paths import data_dir
from coc_vision.schema import Building, building_size

# 以半格宽为单位，覆盖不同系列预览中建筑与背景的比例。
SCALES = (3.2, 3.8, 4.5, 5.3, 6.2, 7.2)
WATER, OIL = "elixir_storage", "dark_elixir_storage"
axis = np.arange(16, dtype=np.float32) - 7.5
WEIGHT = np.clip((78 - axis[:, None] ** 2 - axis ** 2) / 50, 0, 1).ravel()
WEIGHT /= WEIGHT.sum()


def features(patches):
    rgb = patches.reshape(-1, 256, 3).astype(np.float32)
    gray = rgb[:, :, 0] * .299 + rgb[:, :, 1] * .587 + rgb[:, :, 2] * .114
    gray -= (gray @ WEIGHT)[:, None]
    gray *= np.sqrt(WEIGHT)
    gray /= np.maximum(np.linalg.norm(gray, axis=1, keepdims=True), 6)
    return gray, np.einsum("ijk,j->ik", rgb, WEIGHT)


@lru_cache(maxsize=1)
def library():
    try:
        with np.load(data_dir() / "cn_skins.npz", allow_pickle=False) as data:
            refs = json.loads(str(data["manifest"]))
            patches = data["patches"]
        if patches.dtype != np.uint8 or patches.shape != (len(refs), 16, 16, 3):
            return None
        if len({(r["type"], r["series"]) for r in refs}) != 34:
            return None
        for r in refs:
            if not r["name"] or not r["series"] or building_size(r["type"]) not in (3, 4):
                return None
    except (OSError, ValueError, BadZipFile, KeyError, TypeError, EOFError):
        return None
    desc, color = features(patches)
    return refs, desc, color


def compare(image, x, y, half):
    refs, patterns, colors = library()
    samples = []
    for scale in SCALES:
        r = scale * half * 11 / 16
        region = image.resize((22, 22), Image.Resampling.BILINEAR, (x-r, y-r, x+r, y+r))
        samples.append(np.asarray(region))
    crops = np.lib.stride_tricks.sliding_window_view(np.stack(samples), (16, 16), axis=(1, 2))
    desc, colors_at = features(np.moveaxis(crops, 3, -1))
    delta = np.abs(colors_at[:, None, :] - colors).mean(axis=2)
    similarity = desc @ patterns.T - delta / 150
    return similarity.max(axis=0)


def _bottles(image, half, sites, anchors, refs, labels, evidence, names):
    """空瓶会失去紫色。用局部外形相同的成组瓶子复核唯一油罐，保留单独的油罐。"""
    water, oil = names.index(WATER), names.index(OIL)
    for series, count in anchors.items():
        if count < 3:
            continue
        bottles = [i for i, ref in enumerate(refs) if ref["series"] == series and ref["type"] == WATER]
        tanks = [i for i, ref in enumerate(refs) if ref["series"] == series and ref["type"] == OIL]
        if not bottles or not tanks:
            continue
        group, shapes = [], []
        for p, x, y, scores in sites:
            if p.type not in (WATER, OIL) or (p.tx, p.ty) in labels:
                continue
            if evidence[oil, p.ty, p.tx] < .30 or evidence[water, p.ty, p.tx] < FLOOR:
                continue
            best = max(bottles, key=scores.__getitem__)
            if scores[best] < .30 or scores[best] - max(scores[tanks]) < .10:
                continue
            r = 1.8 * half
            crop = image.resize((18, 18), Image.Resampling.BILINEAR, (x-r, y-r, x+r, y+r))
            shapes.append(np.asarray(crop, np.float32).ravel())
            group.append((p, best, scores[best]))
        if not 3 <= len(group) <= 4 or not any(p.type == OIL for p, _, _ in group):
            continue
        a = np.stack(shapes)
        a -= a.mean(axis=1, keepdims=True)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1)
        if (a @ a.T).min() >= .65:
            for p, i, score in group:
                labels[p.tx, p.ty] = (i, score, "group")


def refine(image, projection, table, frame, evidence, names, limits, picks, *, allow_changes):
    bank = library()
    if bank is None:
        return picks, {"skin_unavailable": True}
    refs, _, _ = bank
    kinds = {r["type"] for r in refs}
    if not kinds.issubset(names):
        return picks, {}
    anchors = Counter()
    labels, nearby, sites = {}, {}, []
    half = float(projection.matrix[0, 0])
    left, top, right, bottom = frame
    if half < 5:
        return picks, {}
    if image.mode != "RGB":
        image = image.convert("RGB")
    for p in picks:
        if p.type not in kinds:
            continue
        # 给两种罐用同一取样中心，避免原始类别的锚点偏差改变外观比较。
        kind = WATER if p.type == OIL else p.type
        x, y = middle_of(Building(kind, p.tx, p.ty), projection, table)
        if min(x-left, right-x, y-top, bottom-y) < 5 * half:
            continue
        scores = compare(image, x, y, half)
        sites.append((p, x, y, scores))
        i = int(scores.argmax())
        ref = refs[i]
        other = max(scores[j] for j, r in enumerate(refs)
                    if r["type"] != ref["type"] or r["series"] != ref["series"])
        margin = scores[i] - other
        if scores[i] < .70 or margin < .08:
            if p.type == ref["type"] and p.conf >= LEAVE and scores[i] >= .60 and margin >= .12:
                nearby[p.tx, p.ty] = (i, scores[i], "series")
            continue
        if p.type == ref["type"]:
            labels[p.tx, p.ty] = (i, scores[i], "template")
            if p.conf >= LEAVE:
                anchors[ref["series"]] += 1
        elif (allow_changes and p.conf < .55 and scores[i] >= .78 and margin >= .15
              and building_size(p.type) == building_size(ref["type"])
              and evidence[names.index(ref["type"]), p.ty, p.tx] >= FLOOR):
            labels[p.tx, p.ty] = (i, scores[i], "template")
    if allow_changes:
        _bottles(image, half, sites, anchors, refs, labels, evidence, names)
    # 较弱的同类匹配须有同图至少三处可靠参照，只显示系列，不修改建筑。
    for pos, item in nearby.items():
        if anchors[refs[item[0]]["series"]] >= 3:
            labels.setdefault(pos, item)

    # 仅屏蔽同格的竞争类别。沿用原始分数、数量上限和占地检查，允许真油罐重新入选。
    old = {(p.tx, p.ty): p.type for p in picks}
    changes = {pos: refs[i]["type"] for pos, (i, _, rule) in labels.items()
               if rule == "group" or refs[i]["type"] != old[pos]}
    if changes:
        filtered = evidence.copy()
        for (x, y), kind in changes.items():
            k = names.index(kind)
            filtered[:, y, x] = 0
            filtered[k, y, x] = evidence[k, y, x]
        revised = choose(filtered, names, limits)
        placed = {(p.tx, p.ty): p.type for p in revised}
        kept = {(p.tx, p.ty): p.type for p in picks if p.conf >= LEAVE}
        if all(placed.get(pos) == k for pos, k in (kept | changes).items()):
            picks = revised
        else:
            for pos in changes:
                labels.pop(pos)
    matches = []
    result = []
    for p in picks:
        pos = p.tx, p.ty
        if pos in labels:
            i, score, rule = labels[pos]
            ref = refs[i]
            matches.append(dict(tx=p.tx, ty=p.ty, type=p.type, series=ref["series"], name=ref["name"],
                                similarity=round(float(score), 4), previous=old[pos], rule=rule))
            if allow_changes and (p.type != old[pos] or rule == "group" or p.conf < LEAVE):
                p = replace(p, how="skin")
        elif pos not in old and p.conf >= LEAVE:
            p = replace(p, how="skin")
        result.append(p)
    return result, {"skins": matches} if matches else {}
