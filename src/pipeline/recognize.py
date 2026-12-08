"""Распознавание строк: общий интерфейс Recognizer.predict(images) -> list[Hypothesis].

Реализации:
  * CRNNRecognizer  — обученная CRNN + CTC; декодирование greedy или beam search (+ n-граммная LM);
  * TrOCRRecognizer — готовая модель TrOCR (VisionEncoderDecoder) из Hugging Face, beam search генерации.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from src.config import get_device, load_config, resolve
from src.pipeline.decode import align_char_probs, beam_search, greedy_decode


@dataclass
class Hypothesis:
    text: str
    char_probs: list[float]
    nbest: list[tuple[str, float]] = field(default_factory=list)
    confidence: float = 0.0
    model: str = ""
    greedy_text: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["char_probs"] = [round(p, 4) for p in self.char_probs]
        d["nbest"] = [(t, round(s, 4)) for t, s in self.nbest]
        return d


class Recognizer:
    name = "base"

    def predict(self, images: list[np.ndarray]) -> list[Hypothesis]:  # grayscale uint8, тёмный текст на светлом
        raise NotImplementedError

    @property
    def version(self) -> str:
        return self.name


# =========================================================================== CRNN
class CRNNRecognizer(Recognizer):
    name = "crnn"

    def __init__(self, checkpoint: str | None = None, decode: str | None = None, beam_width: int | None = None,
                 nbest: int | None = None, use_lm: bool = True, lm_alpha: float | None = None,
                 lm_beta: float | None = None, device: str | None = None, cfg: dict | None = None):
        from src.training.crnn_model import CRNN
        from src.training.dataset import CharCodec

        self.cfg = cfg or load_config()
        dc = self.cfg["decode"]
        self.device = get_device(device)
        self.ckpt_path = resolve(checkpoint or self.cfg["recognize"]["crnn"]["checkpoint"])
        ck = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.codec = CharCodec(ck["alphabet"])
        hp = ck["hparams"]
        self.model = CRNN(self.codec.n_classes, hp["hidden"], hp["lstm_layers"], hp["dropout"]).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.meta = {k: ck.get(k) for k in ("epoch", "val_cer", "val_wer", "date", "arch")}
        self.height, self.max_w = hp["line_height"], hp["max_width"]
        self.decode = decode or dc["method"]
        self.beam_width = beam_width or dc["beam_width"]
        self.nbest = nbest or dc["nbest"]
        self.alpha = dc["lm_alpha"] if lm_alpha is None else lm_alpha
        self.beta = dc["lm_beta"] if lm_beta is None else lm_beta
        self.lm = None
        if use_lm and self.decode == "beam":
            from src.pipeline.ngram_lm import load_lm

            self.lm = load_lm(self.cfg)

    @property
    def version(self) -> str:
        return (f"CRNN epoch={self.meta['epoch']} val_cer={self.meta['val_cer']:.4f} "
                f"decode={self.decode}{'+lm' if self.lm else ''}")

    @torch.no_grad()
    def predict(self, images: list[np.ndarray], batch_size: int = 16) -> list[Hypothesis]:
        from src.training.crnn_model import CRNN
        from src.training.dataset import prepare_line, to_tensor

        out: list[Hypothesis] = []
        for s in range(0, len(images), batch_size):
            t0 = time.perf_counter()
            chunk = [prepare_line(im, self.height, self.max_w) for im in images[s:s + batch_size]]
            W = max(c.shape[1] for c in chunk)
            x = torch.full((len(chunk), 1, self.height, W), -1.0)
            for i, c in enumerate(chunk):
                x[i, :, :, : c.shape[1]] = to_tensor(c)
            widths = torch.tensor([c.shape[1] for c in chunk])
            lp = self.model(x.to(self.device)).float().log_softmax(2).cpu().numpy()
            lens = CRNN.output_lengths(widths).tolist()
            for b in range(len(chunk)):
                seq = lp[: lens[b], b]
                ids, probs = greedy_decode(seq)
                g_text = self.codec.decode(ids)
                if self.decode == "beam":
                    nb = beam_search(seq, self.codec.alphabet, self.beam_width, self.nbest, self.lm, self.alpha, self.beta)
                    text = nb[0][0] if nb else g_text
                    # апостериорная доля лучшей гипотезы среди n-best
                    post = 1.0 / sum(math.exp(sc - nb[0][1]) for _, sc in nb) if nb else 1.0
                    cp = align_char_probs(text, g_text, probs, post)
                else:
                    nb, text, cp = [(g_text, float(np.sum(np.log(np.maximum(probs, 1e-9)))))], g_text, probs
                conf = float(np.mean(cp)) if cp else 0.0
                out.append(Hypothesis(text, list(map(float, cp)), nb, conf, self.version, g_text))
            dt = (time.perf_counter() - t0) * 1000 / max(1, len(chunk))
            for h in out[-len(chunk):]:
                h.latency_ms = round(dt, 2)
        return out


# =========================================================================== TrOCR
class TrOCRRecognizer(Recognizer):
    name = "trocr"
    _cache: dict = {}

    def __init__(self, model_name: str | None = None, num_beams: int | None = None, nbest: int | None = None,
                 device: str | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        tc = self.cfg["recognize"]["trocr"]
        self.model_name = model_name or tc["name"]
        self.num_beams = num_beams or tc["num_beams"]
        self.nbest = min(nbest or tc["num_return_sequences"], self.num_beams)
        self.device = get_device(device)
        key = (self.model_name, self.device)
        if key not in self._cache:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            proc = TrOCRProcessor.from_pretrained(self.model_name)
            model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
            if self.device == "cuda":
                model = model.half()
            self._cache[key] = (proc, model.to(self.device).eval())
        self.processor, self.model = self._cache[key]
        cfgm = self.model.config
        if cfgm.decoder_start_token_id is None:
            cfgm.decoder_start_token_id = self.processor.tokenizer.cls_token_id or self.processor.tokenizer.bos_token_id
        if cfgm.pad_token_id is None:
            cfgm.pad_token_id = self.processor.tokenizer.pad_token_id

    @property
    def version(self) -> str:
        return f"TrOCR {self.model_name} beams={self.num_beams}"

    @torch.no_grad()
    def predict(self, images: list[np.ndarray], batch_size: int = 8) -> list[Hypothesis]:
        from PIL import Image

        out: list[Hypothesis] = []
        for s in range(0, len(images), batch_size):
            t0 = time.perf_counter()
            chunk = images[s:s + batch_size]
            pil = [Image.fromarray(im).convert("RGB") for im in chunk]
            pv = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
            if self.device == "cuda":
                pv = pv.half()
            gen = self.model.generate(pv, num_beams=self.num_beams, num_return_sequences=self.nbest,
                                      max_new_tokens=64, output_scores=True, return_dict_in_generate=True,
                                      early_stopping=True,
                                      # конфиг microsoft/trocr запрещает повтор 3-грамм токенов; кириллица
                                      # токенизируется почти посимвольно — запрет портит обычные слова
                                      no_repeat_ngram_size=0)
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            scores = gen.sequences_scores.float().cpu().numpy() if gen.sequences_scores is not None else np.zeros(len(texts))
            # вероятности токенов лучшей гипотезы → посимвольно
            try:
                trans = self.model.compute_transition_scores(gen.sequences, gen.scores, gen.beam_indices,
                                                             normalize_logits=False).float().cpu().numpy()
            except Exception:  # noqa: BLE001 — версии transformers отличаются
                trans = None
            for b in range(len(chunk)):
                rows = range(b * self.nbest, (b + 1) * self.nbest)
                nb = [(texts[r].strip(), float(scores[r])) for r in rows]
                text = nb[0][0]
                best_row = b * self.nbest
                if trans is not None:
                    tok_p = np.exp(trans[best_row])
                    toks = gen.sequences[best_row, 1:].tolist()
                    cp = []
                    for tid, p in zip(toks, tok_p):
                        piece = self.processor.tokenizer.decode([tid], skip_special_tokens=True)
                        cp += [float(p)] * len(piece)
                    cp = (cp + [float(np.exp(nb[0][1]))] * len(text))[: len(text)]
                else:
                    cp = [float(np.exp(nb[0][1]))] * len(text)
                conf = float(np.mean(cp)) if cp else 0.0
                out.append(Hypothesis(text, cp, nb, conf, self.version, text))
            dt = (time.perf_counter() - t0) * 1000 / max(1, len(chunk))
            for h in out[-len(chunk):]:
                h.latency_ms = round(dt, 2)
        return out


def build_recognizer(name: str | None = None, cfg: dict | None = None, **kw) -> Recognizer:
    cfg = cfg or load_config()
    name = name or cfg["recognize"]["model"]
    if name == "crnn":
        return CRNNRecognizer(cfg=cfg, **kw)
    if name == "trocr":
        return TrOCRRecognizer(cfg=cfg, **kw)
    raise ValueError(f"неизвестная модель {name}")
