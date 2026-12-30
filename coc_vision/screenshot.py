"""手机截图导入。检测、手动对齐和复核共用同一张正向画面。"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from coc_vision.detect.zoom import Looker, MIN_FOUND

MAX_PIXELS = 32_000_000
WORK_PIXELS = 8_400_000


def _strip(lines):
    # 沿垂直于边缘的方向逐像素定位。状态栏里少量图标不应算作游戏内容。
    values = lines[:, ::max(1, lines.shape[1] // 320)].astype(np.int16)
    tone = np.median(values, axis=1).astype(np.int16)
    coverage = (np.abs(values - tone[:, None]) <= 6).mean(axis=1)

    def edge(t, flat):
        changes = np.flatnonzero((flat < .65) | (np.abs(t - t[0]) > 12))
        if not len(changes):
            return 0
        n = int(changes[0])
        return n if 4 <= n < len(t) * .72 and np.median(flat[:n]) >= .90 else 0

    return edge(tone, coverage), len(tone) - edge(tone[::-1], coverage[::-1])


def viewport(image):
    gray = np.asarray(image.convert("L"))
    top, bottom = _strip(gray)
    if bottom - top < 160:
        return (0, 0, *image.size)
    left, right = _strip(gray[top:bottom].T)
    if right - left < 160 or (right - left) * (bottom - top) < gray.size * .10:
        return (0, 0, *image.size)
    return left, top, right, bottom


def _cutout(image):
    # 只提示贴边的暗色缺口或挖孔，绝不因局部遮挡横切整幅图。
    step = max(1, min(image.size) // 420)
    gray = np.asarray(image.convert("L").reduce(step))
    depth = max(6, round(min(gray.shape) * .10))
    for view in (gray, gray.T):
        for edge in (view[:, :depth], view[:, -depth:]):
            black = edge <= 2
            dark = black.sum(axis=1) > depth * .21
            runs = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0])).reshape(-1, 2)
            for a, b in runs:
                if a > 0 and b < len(view) and depth * .28 <= b - a <= len(view) * .38:
                    if (black[a:b].mean(axis=0) > .85).sum() >= depth * .25:
                        return True
    return False


def read_image(path):
    notes = []
    try:
        with Image.open(path) as source:
            width, height = source.size
            if source.format not in ("PNG", "JPEG", "WEBP", "BMP"):
                raise ValueError("请使用 PNG、JPG、WebP 或 BMP 截图。")
            if width * height > MAX_PIXELS or max(width, height) > 16000 or min(width, height) < 160:
                raise ValueError("截图尺寸不适合识别，请选用完整的手机原图，最多 3200 万像素。")
            if getattr(source, "is_animated", False):
                raise ValueError("请选择一张静态截图。")
            # 超大照片先请求解码器缩小，避免方向变换和透明合成同时占用多份原图内存。
            if width * height > WORK_PIXELS * 2:
                ratio = (WORK_PIXELS / (width * height)) ** .5
                source.thumbnail((round(width * ratio), round(height * ratio)), Image.Resampling.LANCZOS)
                notes.append(f"大图解码时已等比缩小至 {source.width}×{source.height}。")
            if source.getexif().get(274) in range(2, 9):
                ImageOps.exif_transpose(source, in_place=True)
                notes.append("已按截图的方向标记转正。")
            if "A" in source.getbands() or "transparency" in source.info:
                rgba = source if source.mode == "RGBA" else source.convert("RGBA")
                image = Image.new("RGB", source.size)
                image.paste(rgba, mask=rgba.getchannel("A"))
                notes.append("已按透明区域还原截图边界。")
            else:
                image = source.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("图片损坏、过大或无法读取，请重新保存为 PNG 或 JPG。") from exc
    box = viewport(image)
    if box != (0, 0, *image.size):
        w, h = image.size
        image = image.crop(box)
        notes.append(f"已去除外侧留边或系统栏，{w}×{h} 中的游戏画面为 {image.width}×{image.height}。")
    scale = min(1, (WORK_PIXELS / (image.width * image.height)) ** .5, 4608 / max(image.size))
    if scale < 1:
        image = image.resize(tuple(round(v * scale) for v in image.size), Image.Resampling.LANCZOS)
        notes.append(f"超大截图已等比缩至 {image.width}×{image.height}。")
    return image, notes


class ScreenScan:
    """同时供 Android 分步推理和电脑试用版调用。"""

    def __init__(self, path, names, table, size, *, recover=False):
        image, self.notes = read_image(path)
        if recover:
            low, high = image.convert("L").getextrema()
            if high - low < 8:
                raise ValueError("截图接近纯色，无法识别。请重新截取完整村庄。")
        self.looker = Looker(image, names, table, size, wide_retry=True)
        self.original = None
        self.turns = [90, 270] if image.height > image.width * 1.1 else []
        self.recover = recover
        self.strongest = None
        if recover:
            self.turns = [270, 90] if self.turns else [180]
        self.changed = bool(self.notes)

    def next(self):
        while True:
            current = self.looker
            array = current.next()
            if array is not None:
                return array
            found = current.result()
            if self.recover:
                # 斜拍时格线可能仍未对齐，用足够多的高置信建筑保住正确朝向，供透视校正。
                score = sum(d.conf ** 2 for d in found.detections)
                if self.strongest is None or score > self.strongest[0]:
                    self.strongest = (score, current)
                if score >= 20:
                    if self.original is not None:
                        self.notes.append("已按建筑方向转正截图，请核对方向。")
                        self.changed = True
                    break
            if found.projection is not None and len(found.detections) >= MIN_FOUND:
                if self.original is not None:
                    self.notes.append("已按建筑网格和识别结果转正，请核对方向。")
                    self.changed = True
                break
            if not self.turns:
                if self.original is not None:
                    self.looker = self.original
                    if self.strongest and self.strongest[0] >= 10 and self.strongest[1] is not self.original:
                        self.looker = self.strongest[1]
                        self.notes.append("已尝试按可见建筑转正，请核对方向。")
                        self.changed = True
                    else:
                        self.notes.append("方向无法可靠判断，请将截图旋转到正向后重新导入。")
                break
            if self.original is None:
                self.original = current
            turn = self.turns.pop()
            rotated = self.original.image.rotate(turn, expand=True)
            self.looker = Looker(rotated, current.names, current.table, current.size, wide_retry=True)
        self.original = None
        self.strongest = None
        if not self.recover:
            self.check_edges()
        return None

    def check_edges(self):
        if _cutout(self.looker.image):
            self.notes.append("边缘可能有刘海或挖孔遮挡。保留了周围画面，请核对附近的建筑。")
        if min(self.looker.image.size) < 600:
            self.notes.append("截图短边不足 600 像素，建议用原图确认城墙和细小建筑。")
        if self.looker.projection is not None:
            from coc_vision.pipeline import WHOLE_VILLAGE, _share_in_picture

            share = _share_in_picture(self.looker.frame, self.looker.projection)
            if share < WHOLE_VILLAGE:
                self.notes.append(f"约 {share:.0%} 的地图格心在画面内。边缘可能缺建筑，请缩小村庄后再截全图。")

    def save_preview(self, path):
        # 安卓按同一像素空间显示底图和边界，原始分享文件不变。
        target = Path(path)
        temp = target.with_suffix(".pending")
        self.looker.image.save(temp, "PNG", compress_level=1)
        temp.replace(target)


def inspect_file(path, run, names, table, size):
    scan = ScreenScan(path, names, table, size)
    while (array := scan.next()) is not None:
        scan.looker.take(run(array))
    return scan.looker.image, scan.looker.result(), scan.notes
