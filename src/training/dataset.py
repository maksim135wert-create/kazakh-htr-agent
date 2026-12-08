"""Датасет строк для CRNN: чтение, аугментации, кодирование текста, батчи с паддингом по ширине."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.config import resolve
from src.imgio import imread


def _png_width(path: Path) -> int | None:
    """Ширина PNG из заголовка IHDR (байты 16–20) без декодирования изображения."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[1:4] == b"PNG":
            return int.from_bytes(head[16:20], "big")
    except OSError:
        pass
    return None


_WIDTH_CACHE = None


def _widths(images: list[str]) -> list[int]:
    """Ширины изображений с кешем на диске (data/processed/widths_cache.json): чтение 70 тыс.
    заголовков из папки OneDrive занимает ~1.5 мин, из кеша — доли секунды."""
    global _WIDTH_CACHE
    cache_path = resolve("data/processed/widths_cache.json")
    if _WIDTH_CACHE is None:
        _WIDTH_CACHE = json.load(open(cache_path, encoding="utf-8")) if cache_path.exists() else {}
    missing = [p for p in images if p not in _WIDTH_CACHE]
    for p in missing:
        _WIDTH_CACHE[p] = _png_width(resolve(p)) or 0
    if missing:
        json.dump(_WIDTH_CACHE, open(cache_path, "w", encoding="utf-8"))
    return [_WIDTH_CACHE[p] for p in images]


class CharCodec:
    """Символ ↔ индекс. Индекс 0 зарезервирован под CTC blank."""

    def __init__(self, alphabet: list[str]):
        self.alphabet = list(alphabet)
        self.idx = {c: i + 1 for i, c in enumerate(self.alphabet)}

    @property
    def n_classes(self) -> int:
        return len(self.alphabet) + 1

    def encode(self, text: str) -> list[int]:
        return [self.idx[c] for c in text if c in self.idx]

    def decode(self, ids) -> str:
        return "".join(self.alphabet[i - 1] for i in ids if 0 < i <= len(self.alphabet))


# --------------------------------------------------------------------------- аугментации
def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape
    if rng.random() < 0.5:   # наклон (shear)
        s = rng.uniform(-0.3, 0.3)
        M = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:   # поворот
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2, 2), 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:   # эластичные деформации
        a, sg = rng.uniform(2, 5), rng.uniform(3, 5)
        dx = cv2.GaussianBlur(np.random.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sg) * a
        dy = cv2.GaussianBlur(np.random.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sg) * a
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        img = cv2.remap(img, xs + dx, ys + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.3:   # горизонтальное растяжение/сжатие
        f = rng.uniform(0.8, 1.2)
        img = cv2.resize(img, (max(8, int(w * f)), h))
    if rng.random() < 0.25:  # размытие
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < 0.25:  # шум
        img = np.clip(img.astype(np.float32) + np.random.normal(0, rng.uniform(3, 12), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.2:   # контраст/яркость
        a, b = rng.uniform(0.6, 1.2), rng.uniform(-30, 30)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:  # толщина штриха
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k) if rng.random() < 0.5 else cv2.dilate(img, k)
    return img


def prepare_line(img: np.ndarray, height: int = 64, max_width: int = 1024) -> np.ndarray:
    """Серое изображение → высота height, ширина ≤ max_width, кратна 4."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    nw = int(round(w * height / h))
    nw = int(min(max(16, nw), max_width))
    nw = nw + (-nw) % 4
    return cv2.resize(img, (nw, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 (тёмный текст на светлом) → float [-1, 1] с инверсией (текст = большие значения)."""
    return torch.from_numpy((255 - img).astype(np.float32) / 127.5 - 1.0)[None]


class LineDataset(Dataset):
    def __init__(self, jsonl: str | Path | list[dict], codec: CharCodec, height: int = 64, max_width: int = 1024,
                 train: bool = False, seed: int = 42, limit: int | None = None, sources: list[str] | None = None):
        recs = jsonl if isinstance(jsonl, list) else [json.loads(l) for l in open(resolve(jsonl), encoding="utf-8")]
        if sources:
            recs = [r for r in recs if r.get("source") in sources]
        recs = [r for r in recs if r["text"]]
        if limit:
            rng = random.Random(seed)
            recs = rng.sample(recs, min(limit, len(recs)))
        self.recs, self.codec, self.h, self.max_w, self.train = recs, codec, height, max_width, train
        self.rng = random.Random(seed)
        # ширина для бакетинга — из заголовка PNG (строки уже приведены к высоте 64 при подготовке)
        self.approx_w = [min(max_width, w) for w in _widths([r["image"] for r in recs])] if recs else []
        self.approx_w = [w if w > 0 else min(max_width, 16 + 22 * len(r["text"])) for w, r in zip(self.approx_w, recs)]

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        r = self.recs[i]
        img = imread(resolve(r["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((self.h, 32), 255, np.uint8)
        if self.train:
            img = augment(img, self.rng)
        img = prepare_line(img, self.h, self.max_w)
        return to_tensor(img), torch.tensor(self.codec.encode(r["text"]), dtype=torch.long), r["text"], r["id"]


def collate(batch):
    imgs, labels, texts, ids = zip(*batch)
    W = max(t.shape[-1] for t in imgs)
    x = torch.full((len(imgs), 1, imgs[0].shape[1], W), -1.0)  # фон после инверсии = -1
    widths = torch.tensor([t.shape[-1] for t in imgs], dtype=torch.long)
    for i, t in enumerate(imgs):
        x[i, :, :, : t.shape[-1]] = t
    lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    targets = torch.cat(labels) if labels else torch.zeros(0, dtype=torch.long)
    return x, widths, targets, lengths, list(texts), list(ids)


class BucketSampler(Sampler):
    """Батчи из строк близкой ширины (меньше паддинга); размер батча ограничен бюджетом пикселей
    batch_size × budget_width: широких строк в батче меньше — пиковая память GPU стабильна
    (на 4 ГБ видеокарте фиксированный батч из широких строк переполнял память)."""

    def __init__(self, widths: list[int], batch_size: int, shuffle: bool = True, seed: int = 42,
                 budget_width: int = 512):
        self.widths, self.bs, self.shuffle, self.seed, self.epoch = widths, batch_size, shuffle, seed, 0
        self.budget = batch_size * budget_width
        self._batches = self._make(random.Random(seed))

    def _make(self, rng: random.Random) -> list[list[int]]:
        idx = list(range(len(self.widths)))
        if self.shuffle:
            rng.shuffle(idx)
        win = self.bs * 50
        batches = []
        for s in range(0, len(idx), win):
            chunk = sorted(idx[s:s + win], key=lambda i: self.widths[i])
            cur, cur_max = [], 0
            for i in chunk:
                w = max(cur_max, self.widths[i])
                if cur and (len(cur) + 1) * w > self.budget:
                    batches.append(cur)
                    cur, w = [], self.widths[i]
                cur.append(i)
                cur_max = w
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        if self.epoch > 0:
            self._batches = self._make(random.Random(self.seed + self.epoch))
        self.epoch += 1
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)
