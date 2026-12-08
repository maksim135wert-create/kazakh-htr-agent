"""Предобработка страницы: загрузка → серое → оценка качества → deskew → Саувола → шумоподавление.

Сауволу можно применять всегда, никогда или автоматически (auto): она включается, если контраст
страницы низкий или фон неравномерный (тёмный фон, тень, неравномерное освещение).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from src.imgio import imread

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class PageLoadError(Exception):
    """Файл не читается как изображение или PDF."""


@dataclass
class PageQuality:
    contrast: float          # (p95 - p5) / 255 по яркости
    unevenness: float        # std сглаженного фона / 255 — неравномерность освещения
    mean_brightness: float   # средняя яркость / 255
    ink_ratio: float         # доля «тёмных» пикселей после Оцу — ~0 у пустой/засвеченной страницы
    blank: bool = False


@dataclass
class PreprocessResult:
    gray: np.ndarray                  # выровненное серое изображение (для вырезания строк)
    binary: np.ndarray | None         # результат Сауволы (0 — текст, 255 — фон) или None
    enhanced: np.ndarray              # то, что подаётся в DBNet (binary или gray), 3 канала RGB
    sauvola_used: bool
    skew_deg: float
    quality: PageQuality
    params: dict = field(default_factory=dict)


def load_page(path: str | Path, page_index: int = 0, dpi: int = 200) -> np.ndarray:
    """Возвращает BGR-изображение страницы. Поддерживаются растровые форматы и PDF."""
    path = Path(path)
    if not path.exists():
        raise PageLoadError(f"Файл не найден: {path}")
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pymupdf

        try:
            doc = pymupdf.open(str(path))
            page = doc[page_index]
            pix = page.get_pixmap(dpi=dpi)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
        except Exception as e:  # noqa: BLE001
            raise PageLoadError(f"Не удалось прочитать PDF: {e}") from e
    if ext not in IMAGE_EXT:
        raise PageLoadError(f"Неподдерживаемый формат: {ext}")
    img = imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise PageLoadError(f"Файл повреждён или не является изображением: {path.name}")
    return img


def assess_quality(gray: np.ndarray) -> PageQuality:
    small = cv2.resize(gray, None, fx=512 / max(gray.shape), fy=512 / max(gray.shape), interpolation=cv2.INTER_AREA)
    # контраст «фон − чернила»: медиана (фон) минус 1-й перцентиль (самые тёмные штрихи);
    # p95−p5 не годится — на чистой странице текста < 5 % пикселей и p5 тоже попадает в фон
    p1, p50 = np.percentile(small, [1, 50])
    contrast = float((p50 - p1) / 255)
    bg = cv2.medianBlur(cv2.dilate(small, np.ones((15, 15), np.uint8)), 21)
    unevenness = float(np.std(bg) / 255)
    _, otsu = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_ratio = float((otsu == 0).mean()) if contrast > 0.08 else 0.0
    blank = contrast < 0.08 or ink_ratio < 0.002
    return PageQuality(round(contrast, 4), round(unevenness, 4), round(float(small.mean() / 255), 4),
                       round(ink_ratio, 4), blank)


def estimate_skew(gray: np.ndarray, max_deg: float = 15, step: float = 0.5) -> float:
    """Угол наклона строк: максимум дисперсии горизонтальной проекции по набору углов."""
    scale = 800 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    inv = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    h, w = inv.shape
    best, best_score, score0 = 0.0, -1.0, None
    for ang in np.arange(-max_deg, max_deg + 1e-6, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        rot = cv2.warpAffine(inv, M, (w, h), flags=cv2.INTER_NEAREST)
        score = float(np.var(rot.sum(axis=1)))
        if abs(ang) < 1e-6:
            score0 = score
        if score > best_score:
            best, best_score = float(ang), score
    # поворачиваем, только если выигрыш заметный: на страницах с малым числом строк профиль шумный
    if score0 is not None and best_score < 1.08 * score0:
        return 0.0
    return best


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.25:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    # края заполняем продолжением фона: белая рамка на тёмной бумаге даёт ложные боксы DBNet
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def sauvola(gray: np.ndarray, window: int = 25, k: float = 0.2) -> np.ndarray:
    window = window if window % 2 == 1 else window + 1
    thr = threshold_sauvola(gray, window_size=window, k=k)
    return np.where(gray > thr, 255, 0).astype(np.uint8)


def denoise_binary(binary: np.ndarray, min_area: int = 8) -> np.ndarray:
    """Удаляет мелкие компоненты (соль-перец) из бинарного изображения."""
    inv = (binary == 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    out = np.full_like(binary, 255)
    out[keep[labels]] = 0
    return out


def decide_sauvola(mode: str, q: PageQuality, cfg: dict) -> tuple[bool, str]:
    if mode == "always":
        return True, "режим always"
    if mode == "never":
        return False, "режим never"
    if q.contrast < cfg["auto_contrast_threshold"]:
        return True, f"низкий контраст {q.contrast:.2f} < {cfg['auto_contrast_threshold']}"
    if q.unevenness > cfg["auto_unevenness_threshold"]:
        return True, f"неравномерный фон {q.unevenness:.2f} > {cfg['auto_unevenness_threshold']}"
    if q.mean_brightness < cfg.get("auto_dark_threshold", 0.6):
        return True, f"тёмный фон: яркость {q.mean_brightness:.2f} < {cfg.get('auto_dark_threshold', 0.6)}"
    return False, f"контраст {q.contrast:.2f} и фон {q.unevenness:.2f} в норме"


def preprocess_page(img_bgr: np.ndarray, cfg: dict, sauvola_mode: str | None = None,
                    window: int | None = None, k: float | None = None) -> PreprocessResult:
    mode = sauvola_mode or cfg["sauvola"]
    window = window or cfg["sauvola_window"]
    k = cfg["sauvola_k"] if k is None else k
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    q = assess_quality(gray)
    skew = estimate_skew(gray, cfg["max_skew_deg"]) if cfg.get("deskew", True) and not q.blank else 0.0
    gray = rotate(gray, skew)
    use, reason = decide_sauvola(mode, q, cfg)
    binary = None
    if use:
        # окно Сауволы задано для ~1000 px по большей стороне — масштабируем под размер страницы
        win = int(window * max(gray.shape) / 1000) | 1
        binary = sauvola(gray, win, k)
        if cfg.get("denoise", True):
            binary = denoise_binary(binary, min_area=max(4, int((max(gray.shape) / 1000) ** 2 * 6)))
        enhanced = binary
    else:
        enhanced = cv2.fastNlMeansDenoising(gray, None, 7) if cfg.get("denoise", True) and max(gray.shape) <= 2500 else gray
    return PreprocessResult(gray=gray, binary=binary, enhanced=cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB),
                            sauvola_used=use, skew_deg=skew, quality=q,
                            params={"mode": mode, "window": window, "k": k, "reason": reason})
