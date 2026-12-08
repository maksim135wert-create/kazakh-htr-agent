"""Сегментация строк с сохранением порядка чтения.

Два метода:
  * merge_boxes — боксы DBNet (обычно слова) объединяются в строки по перекрытию по вертикали;
  * projection  — горизонтальная проекция бинарного изображения (запасной метод без DBNet).
Строки сортируются сверху вниз, слова в строке — слева направо. Каждой строке присваиваются
line_id и bbox; изображение строки вырезается из выровненного серого изображения.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.pipeline.detect import TextRegion


@dataclass
class Line:
    line_id: str
    bbox: tuple[int, int, int, int]
    image: np.ndarray                       # grayscale-фрагмент строки
    word_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"line_id": self.line_id, "bbox": list(self.bbox), "word_boxes": [list(b) for b in self.word_boxes]}


def _v_overlap(a: tuple, b: tuple) -> float:
    """Перекрытие по вертикали, нормированное на меньшую высоту."""
    inter = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, inter) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _column_ok(col: list[tuple], min_overlap: float, min_lines: int = 4) -> bool:
    """Колонка правдоподобна, если в ней ≥ min_lines строк и большинство строк многословные."""
    lines = group_boxes_into_lines(col, min_overlap)
    return len(lines) >= min_lines and sum(len(ln) >= 2 for ln in lines) / len(lines) >= 0.5


def split_columns(boxes: list[tuple], min_overlap: float = 0.5) -> list[list[tuple]]:
    """Делит боксы на две колонки по вертикальному «коридору» (например, разворот тетради).

    Коридор: участок в средней части (25–75 % ширины текста), где покрытие боксами ≤ 1 % от их числа
    (на сгиб часто заходят 1–2 слова), шириной ≥ 0.25 медианной высоты слова. Разрез принимается,
    только если боксов ≥ 30, по обе стороны ≥ 25 % боксов, в каждой колонке ≥ 4 строк и большинство
    строк многословные —
    иначе широкий пробел между словами одной строки принимался бы за границу колонок.
    """
    if len(boxes) < 30:
        return [boxes]
    x_min, x_max = min(b[0] for b in boxes), max(b[2] for b in boxes)
    width = x_max - x_min
    cover = np.zeros(width + 1, np.int32)
    for b in boxes:
        cover[b[0] - x_min: b[2] - x_min] += 1
    thr = int(0.01 * len(boxes))
    min_gap = max(8, int(0.25 * np.median([b[3] - b[1] for b in boxes])))
    lo, hi = int(0.25 * width), int(0.75 * width)
    best = None
    x = lo
    while x < hi:
        if cover[x] <= thr:
            s = x
            while x < hi and cover[x] <= thr:
                x += 1
            if x - s >= min_gap and (best is None or x - s > best[1]):
                best = (x_min + (s + x) // 2, x - s)
        x += 1
    if best is None:
        return [boxes]
    cut = best[0]
    left = [b for b in boxes if (b[0] + b[2]) / 2 < cut]
    right = [b for b in boxes if (b[0] + b[2]) / 2 >= cut]
    n = len(boxes)
    if min(len(left), len(right)) < 0.25 * n:
        return [boxes]
    if not (_column_ok(left, min_overlap) and _column_ok(right, min_overlap)):
        return [boxes]
    return [left, right]


def group_boxes_into_lines(boxes: list[tuple], min_overlap: float = 0.5) -> list[list[tuple]]:
    """Цепочки слева направо: бокс присоединяется к строке, чей ПОСЛЕДНИЙ бокс левее, недалеко по X
    и максимально перекрывается по вертикали (≥ min_overlap). Так наклонные и изогнутые строки
    отслеживаются локально и не сливаются с соседними."""
    boxes = sorted(boxes, key=lambda b: b[0])
    lines: list[list[tuple]] = []
    for b in boxes:
        h = b[3] - b[1]
        best, best_ov = None, min_overlap
        for ln in lines:
            last = ln[-1]
            gap = b[0] - last[2]
            if gap < -0.5 * min(b[2] - b[0], last[2] - last[0]) or gap > 4 * max(h, last[3] - last[1]):
                continue
            ov = _v_overlap(last, b)
            if ov > best_ov:
                best, best_ov = ln, ov
        if best is None:
            lines.append([b])
        else:
            best.append(b)
    return lines


def order_lines(lines: list[list[tuple]]) -> list[list[tuple]]:
    """Порядок чтения внутри колонки: по Y центра первого (левого) бокса строки."""
    return sorted(lines, key=lambda ln: ((ln[0][1] + ln[0][3]) / 2, ln[0][0]))


def lines_in_reading_order(boxes: list[tuple], min_overlap: float = 0.5) -> list[list[tuple]]:
    out = []
    for col in sorted(split_columns(boxes, min_overlap), key=lambda c: min(b[0] for b in c)):
        out.extend(order_lines(group_boxes_into_lines(col, min_overlap)))
    return out


def _union(boxes: list[tuple]) -> tuple[int, int, int, int]:
    a = np.array(boxes)
    return int(a[:, 0].min()), int(a[:, 1].min()), int(a[:, 2].max()), int(a[:, 3].max())


def crop_line(gray: np.ndarray, words: list[tuple], pad: int) -> tuple[np.ndarray, tuple]:
    """Вырезает строку; пиксели вне боксов слов (с запасом) заливаются фоном —
    так в кроп не попадают хвосты соседних строк."""
    H, W = gray.shape[:2]
    x0, y0, x1, y1 = _union(words)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = gray[y0:y1, x0:x1].copy()
    if len(words) > 1:
        mask = np.zeros_like(crop, np.uint8)
        for wx0, wy0, wx1, wy1 in words:
            cv2.rectangle(mask, (wx0 - x0 - pad, wy0 - y0 - pad), (wx1 - x0 + pad, wy1 - y0 + pad), 255, -1)
        if (mask == 0).any():
            # фон — светлый перцентиль, а не медиана (медиана по тексту темнее)
            crop[mask == 0] = int(np.percentile(gray[y0:y1, x0:x1], 90))
    return crop, (x0, y0, x1, y1)


def filter_boxes(boxes: list[tuple], shape: tuple, min_rel_h: float = 0.35, border: int = 3) -> list[tuple]:
    """Убирает шум детектора: слишком низкие боксы (точки, обрывки штрихов) и мелкие боксы,
    касающиеся края страницы (тени, кромка листа)."""
    if not boxes:
        return boxes
    H, W = shape[:2]
    med_h = float(np.median([b[3] - b[1] for b in boxes]))
    out = []
    for b in boxes:
        h, w = b[3] - b[1], b[2] - b[0]
        if h < min_rel_h * med_h:
            continue
        at_edge = b[0] <= border or b[1] <= border or b[2] >= W - border or b[3] >= H - border
        if at_edge and w < 2 * med_h:
            continue
        out.append(b)
    return out


def segment_by_regions(gray: np.ndarray, regions: list[TextRegion], min_overlap: float = 0.5,
                       pad: int = 4) -> list[Line]:
    boxes = filter_boxes([r.bbox for r in regions], gray.shape)
    pad = max(pad, int(round(pad * max(gray.shape) / 1000)))
    lines = []
    for i, words in enumerate(lines_in_reading_order(boxes, min_overlap)):
        img, bbox = crop_line(gray, words, pad)
        lines.append(Line(f"L{i + 1:03d}", bbox, img, list(words)))
    return lines


def segment_by_projection(gray: np.ndarray, binary: np.ndarray | None = None, min_height: int = 8,
                          pad: int = 4) -> list[Line]:
    """Запасной метод: горизонтальная проекция тёмных пикселей."""
    if binary is None:
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 15)
    ink = (binary == 0).astype(np.uint8)
    prof = cv2.GaussianBlur(ink.sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 9), 0).ravel()
    thr = max(1.0, prof.max() * 0.05)
    on = prof > thr
    lines, y = [], 0
    H, W = gray.shape
    while y < H:
        if on[y]:
            s = y
            while y < H and on[y]:
                y += 1
            if y - s >= min_height:
                cols = np.where(ink[s:y].sum(axis=0) > 0)[0]
                if len(cols):
                    x0, x1 = int(cols[0]), int(cols[-1]) + 1
                    y0, y1 = max(0, s - pad), min(H, y + pad)
                    lines.append(Line(f"L{len(lines) + 1:03d}", (x0, y0, x1, y1), gray[y0:y1, x0:x1].copy(),
                                      [(x0, s, x1, y)]))
        y += 1
    return lines


def segment_lines(gray: np.ndarray, regions: list[TextRegion] | None, cfg: dict,
                  binary: np.ndarray | None = None) -> list[Line]:
    if cfg.get("method", "merge_boxes") == "merge_boxes" and regions:
        return segment_by_regions(gray, regions, cfg["line_overlap"], cfg["pad"])
    return segment_by_projection(gray, binary, pad=cfg["pad"])


def draw_lines(img: np.ndarray, lines: list[Line]) -> np.ndarray:
    """Визуализация: боксы строк с номерами порядка чтения."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    t = max(2, int(max(vis.shape[:2]) / 600))
    for i, ln in enumerate(lines):
        color = [(40, 120, 230), (40, 170, 60), (200, 80, 40)][i % 3]
        x0, y0, x1, y1 = ln.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, t)
        cv2.putText(vis, str(i + 1), (max(0, x0 - 12 * t), y0 + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, color, t)
    return vis
