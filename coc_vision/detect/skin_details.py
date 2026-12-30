"""只给已入图的建筑补充系列名称。类别、格位和原有标签保持不变。"""
import json
from collections import defaultdict
from functools import lru_cache
from zipfile import BadZipFile

import numpy as np
from PIL import Image

from coc_vision.checklist import LEAVE, middle_of
from coc_vision.detect.skins import WATER, library
from coc_vision.paths import data_dir

AXIS = np.arange(20, dtype=np.float32) - 9.5
MASK = np.clip((112 - AXIS[:, None] ** 2 - AXIS ** 2) / 60, 0, 1).ravel()
# 瓶身随储量大幅变色，瓶座和两侧纹饰更稳定。
BASE = np.clip(3 * (1 - ((AXIS[:, None] - 5) / 4) ** 2 - (AXIS / 10) ** 2), 0, 1).ravel()
SCALES = (3.1, 3.6, 4.1, 4.6, 5.2, 5.9, 6.7, 7.6)
BOTTLE_SCALES = (4.4, 4.8, 5.2, 5.6, 6.0)


@lru_cache(maxsize=1)
def details():
    try:
        with np.load(data_dir() / "cn_details.npz", allow_pickle=False) as data:
            refs = json.loads(str(data["manifest"]))
            patches = data["patches"]
        if patches.dtype != np.uint8 or patches.shape != (len(refs), 20, 20, 3):
            return {}
        # 每类都要有普通对照，系列和名称以主库为准，缺项时沿用原结果。
        main = library()
        if not main:
            return {}
        expected = {(r["type"], r["series"], r["name"]) for r in main[0]}
        kinds = {k for k, _, _ in expected}
        if {(r["type"], r["series"], r["name"]) for r in refs} != expected | {(k, "", "") for k in kinds}:
            return {}
        bank = {}
        for kind in kinds:
            indices = [i for i, r in enumerate(refs) if r["type"] == kind]
            bank[kind] = ([refs[i] for i in indices], patches[indices].reshape(-1, 400, 3).astype(np.float32))
        return bank
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError):
        return {}


def samples(image, frame, x, y, half, mask, scales):
    # 相对网格大小取样，边缘只比较画面内可见部分。
    patches, masks = [], []
    left, top, right, bottom = frame
    for size in scales:
        r = size * half * .70
        x1, y1, x2, y2 = round(x-r), round(y-r), round(x+r), round(y+r)
        roi = image.crop((x1, y1, x2, y2)).resize((28, 28), Image.Resampling.BILINEAR)
        patches.append(np.asarray(roi))
        u = x1 + (np.arange(28) + .5) * ((x2-x1) / 28)
        v = y1 + (np.arange(28) + .5) * ((y2-y1) / 28)
        masks.append(((u >= left) & (u < right)) & ((v >= top) & (v < bottom))[:, None])
    windows = np.lib.stride_tricks.sliding_window_view
    tiles = windows(np.stack(patches), (20, 20), axis=(1, 2))[:, ::2, ::2]
    visible = windows(np.stack(masks), (20, 20), axis=(1, 2))[:, ::2, ::2]
    return (np.moveaxis(tiles, 3, -1).reshape(-1, 400, 3).astype(np.float32),
            visible.reshape(-1, 400) * (mask / mask.sum()))


def rank(patches, weights, templates):
    """每像素的贡献有上限。少量遮挡、火光和文字不会主导整块的距离。"""
    area = weights.sum(axis=1)
    norm = weights / np.maximum(area[:, None], .01)
    scores = []
    for template in templates:
        diff = patches - template
        distance = np.einsum("ijk,ijk->ij", diff, diff)
        close = 1 / (1 + distance / (3 * 28 ** 2))
        score = (close * norm).sum(axis=1) - .30 * (1 - area)
        score[area < .64] = -1
        scores.append(float(score.max()))
    return scores


def peer_score(image, frame, x, y, half, mask, centers):
    # 对照只取完整、独立确认的同类建筑。边缘界面常有半透明暗底。
    r = 2.65 * half
    left, top, right, bottom = frame
    peers = []
    for u, v in centers:
        if min(u-left, right-u, v-top, bottom-v) < r:
            continue
        box = (round(u-r), round(v-r), round(u+r), round(v+r))
        crop = image.crop(box).resize((20, 20), Image.Resampling.BILINEAR)
        peers.append(np.asarray(crop, np.float32).reshape(400, 3))
    if len(peers) < 2:
        return 0
    view = samples(image, frame, x, y, half, mask, (5.15, 5.3, 5.45))
    scores = rank(*view, peers)
    if min(x-left, right-x, y-top, bottom-y) < 5 * half:
        dark = rank(*view, [p * .8 for p in peers])
        scores = [max(a, b) for a, b in zip(scores, dark)]
    return sorted(scores)[-2]


def supplement(image, projection, table, frame, buildings, previous):
    """以已定案的类别限定候选。弱匹配不参与后续投票，避免错误传播。"""
    bank = details()
    half = float(projection.matrix[0, 0])
    if not bank or half < 5:
        return []
    if image.mode != "RGB":
        image = image.convert("RGB")
    known = {(s["tx"], s["ty"]): s for s in previous}
    anchors = defaultdict(list)
    added, pending = [], []

    def label(p, ref, score, rule):
        added.append(dict(tx=p.tx, ty=p.ty, type=p.type, series=ref["series"], name=ref["name"],
                          similarity=round(score, 4), previous=p.type, rule=rule))

    for p in buildings:
        if p.type not in bank:
            continue
        x, y = middle_of(p, projection, table)
        if (p.tx, p.ty) in known:
            ref = known[p.tx, p.ty]
            if ref["type"] == p.type and (p.confidence or 0) >= LEAVE:
                anchors[p.type, ref["series"]].append((x, y))
            continue
        refs, templates = bank[p.type]
        mask, scales = (BASE, BOTTLE_SCALES) if p.type == WATER else (MASK, SCALES)
        scores = rank(*samples(image, frame, x, y, half, mask, scales), templates)
        by_series = {}
        for ref, score in zip(refs, scores):
            if ref["series"] not in by_series or score > by_series[ref["series"]][0]:
                by_series[ref["series"]] = (score, ref)
        order = sorted(by_series.values(), key=lambda item: -item[0])
        score, best = order[0]
        gap = score - order[1][0]
        if best["series"] and score >= .60 and gap >= .10 and (p.confidence or 0) >= LEAVE:
            label(p, best, score, "detail")
            anchors[p.type, best["series"]].append((x, y))
        elif score >= .36:
            pending.append((p, x, y, mask, order, score - by_series[""][0]))

    for p, x, y, mask, order, above_normal in pending:
        score, best = order[0]
        gap = score - order[1][0]
        support = sum(len(a) for (_, s), a in anchors.items() if s == best["series"])
        if (support >= 2 and score >= .50 and gap >= .07 and above_normal >= .10
                and (p.confidence or 0) >= LEAVE):
            label(p, best, score, "detail")
            continue
        # 最接近的系列与普通外观近似时，须同图两座同类外观也吻合，且无其他系列竞争。
        votes = []
        for value, ref in order:
            if score - value > .03:
                break
            centers = anchors.get((p.type, ref["series"]), ())
            if len(centers) >= 2:
                match = peer_score(image, frame, x, y, half, mask, centers)
                if match >= .58:
                    votes.append((ref, match))
        if len(votes) == 1:
            label(p, *votes[0], "peer")
        elif (not votes and half < 12 and support >= 2 and (p.confidence or 0) >= LEAVE
              and score >= .48 and gap >= .04 and above_normal >= .06):
            # 小图中整数裁框的舍入偏差明显。只复核原第一名，仍须通过原来的各项门槛。
            refs, templates = bank[p.type]
            scales = BOTTLE_SCALES if p.type == WATER else SCALES
            refined = {r["series"]: value for value, r in order}
            for dx, dy in ((-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5)):
                view = samples(image, frame, x + dx, y + dy, half, mask, scales)
                for r, value in zip(refs, rank(*view, templates)):
                    series = r["series"]
                    refined[series] = max(refined[series], value)
            value = refined.pop(best["series"])
            if value >= .50 and value - max(refined.values()) >= .07 and value - refined[""] >= .10:
                label(p, best, value, "pixel")
    return added
