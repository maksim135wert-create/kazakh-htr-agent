"""Синтетические рукописные строки на казахском языке.

Текст — фрагменты статей казахской Википедии (1–6 слов), шрифт — один из рукописных OFL-шрифтов
с полным казахским алфавитом. Аугментации: размер, наклон (shear), поворот, цвет чернил,
фон «бумаги» (шум, линовка тетради), размытие, эластичные искажения, JPEG-артефакты.
Каждая строка хранит doc_id статьи — разбиение train/val делается по статьям.
"""
from __future__ import annotations

import io
import json
import random
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.text_norm import TextNormalizer
from src.imgio import imwrite

_LATIN = re.compile(r"[A-Za-z]")


def text_chunks(corpus_path: Path, normalizer: TextNormalizer, rng: random.Random, n: int,
                max_chars: int = 42) -> list[tuple[str, str]]:
    """Возвращает [(doc_id, chunk)] — короткие фрагменты, похожие на строки рукописи."""
    docs = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
    rng.shuffle(docs)
    out: list[tuple[str, str]] = []
    per_doc = max(1, n // max(len(docs), 1) + 1)
    for d in docs:
        # слово с латиницей или символом вне алфавита выбрасывается целиком (а не по буквам),
        # иначе получаются обрывки вроде «өкілі .» вместо «өкілі Bourgogne.»
        words = []
        for w in d["text"].split():
            w = unicodedata.normalize("NFC", w)
            if _LATIN.search(w) or any(ch not in normalizer.charset for ch in w):
                continue
            words.append(w)
        if len(words) < 3:
            continue
        taken = 0
        for _ in range(per_doc * 3):
            k = rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6])
            s = rng.randrange(0, max(1, len(words) - k))
            chunk = " ".join(words[s: s + k])
            if not chunk or len(chunk) > max_chars or not re.search(r"[^\W\d_]", chunk):
                continue
            out.append((d["doc_id"], chunk))
            taken += 1
            if taken >= per_doc:
                break
        if len(out) >= n:
            break
    return out[:n]


def _paper(h: int, w: int, rng: random.Random) -> np.ndarray:
    base = rng.randint(200, 255)
    img = np.full((h, w), base, np.float32)
    img += np.random.normal(0, rng.uniform(0, 8), (h, w))
    # неравномерное освещение
    if rng.random() < 0.4:
        gx = np.linspace(0, 1, w)[None, :]
        img -= rng.uniform(0, 60) * (gx if rng.random() < 0.5 else 1 - gx)
    # линовка / клетка тетради
    r = rng.random()
    if r < 0.25:
        step = rng.randint(18, 30)
        for x in range(rng.randint(0, step), w, step):
            img[:, x] -= rng.uniform(20, 50)
        for y in range(rng.randint(0, step), h, step):
            img[y, :] -= rng.uniform(20, 50)
    elif r < 0.45:
        y = int(h * rng.uniform(0.75, 0.92))
        img[y, :] -= rng.uniform(30, 70)
    return np.clip(img, 0, 255)


def _elastic(img: np.ndarray, rng: random.Random, alpha: float = 6, sigma: float = 4) -> np.ndarray:
    h, w = img.shape
    dx = cv2.GaussianBlur((np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((np.random.rand(h, w).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def render_line(text: str, font_path: Path, rng: random.Random, height: int = 64) -> np.ndarray:
    """Рисует строку и возвращает grayscale-изображение высотой height."""
    size = rng.randint(36, 56)
    font = ImageFont.truetype(str(font_path), size)
    l, t, r, b = font.getbbox(text)
    angle = rng.uniform(-3, 3)
    pad_x = rng.randint(6, 30)
    # поле по вертикали с запасом под поворот: tg(3°)·ширина/2 ≈ 0.026·W
    pad_y = rng.randint(8, 22) + int(abs(np.tan(np.radians(angle))) * (r - l) / 2) + 2
    W, H = r - l + 2 * pad_x, b - t + 2 * pad_y
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).text((pad_x - l, pad_y - t), text, font=font, fill=255)
    m = np.array(mask, np.float32) / 255.0
    # наклон и поворот
    shear = rng.uniform(-0.35, 0.35)
    M =np.array([[1, shear, -shear * H / 2], [0, 1, 0]], np.float32)
    newW = int(W + abs(shear) * H)
    m = cv2.warpAffine(m, M, (newW, H), flags=cv2.INTER_LINEAR)
    R = cv2.getRotationMatrix2D((newW / 2, H / 2), angle, 1.0)
    m = cv2.warpAffine(m, R, (newW, H), flags=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        m = _elastic(m, rng)
    # толщина штриха
    if rng.random() < 0.3:
        k = np.ones((2, 2), np.uint8)
        m = cv2.dilate(m, k) if rng.random() < 0.6 else cv2.erode(m, k)
    paper = _paper(m.shape[0], m.shape[1], rng)
    ink = rng.uniform(0, 90)
    img = paper * (1 - m) + ink * m
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 80)])
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    # нормализация высоты
    h, w = img.shape
    new_w = max(8, int(round(w * height / h)))
    return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)


def generate_one(args: tuple) -> dict | None:
    idx, doc_id, text, font_path, out_dir, seed, height = args
    rng = random.Random(seed + idx)
    np.random.seed((seed + idx) % (2**32))
    try:
        img = render_line(text, Path(font_path), rng, height)
    except Exception:  # noqa: BLE001 — редкие сбои рендера шрифта
        return None
    name = f"synth_{idx:06d}.png"
    imwrite(str(Path(out_dir) / name), img)
    return {"id": f"synth_{idx:06d}", "page_id": f"wiki_{doc_id}", "writer_id": Path(font_path).stem,
            "doc_id": doc_id, "image_name": name, "text": text}
