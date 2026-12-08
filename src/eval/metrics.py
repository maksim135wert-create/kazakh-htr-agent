"""Метрики: CER, WER (jiwer), сопоставление строк страницы по IoU, правильность порядка чтения."""
from __future__ import annotations

import editdistance
import jiwer


def cer(refs: list[str], hyps: list[str]) -> float:
    """Character Error Rate по корпусу: сумма правок / сумма длин эталонов."""
    edits = sum(editdistance.eval(r, h) for r, h in zip(refs, hyps))
    return edits / max(1, sum(len(r) for r in refs))


def wer(refs: list[str], hyps: list[str]) -> float:
    refs_ = [r if r.strip() else "<empty>" for r in refs]
    hyps_ = [h if h.strip() else "" for h in hyps]
    return float(jiwer.wer(refs_, hyps_))


def cer_one(ref: str, hyp: str) -> float:
    return editdistance.eval(ref, hyp) / max(1, len(ref))


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_lines(gt_boxes: list, pred_boxes: list, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Жадное сопоставление эталонных и найденных строк по IoU ≥ thr. Возвращает (gt_idx, pred_idx, iou)."""
    pairs = sorted(((iou(g, p), gi, pi) for gi, g in enumerate(gt_boxes) for pi, p in enumerate(pred_boxes)),
                   reverse=True)
    used_g, used_p, out = set(), set(), []
    for v, gi, pi in pairs:
        if v < thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi, v))
    return sorted(out)


def order_correct(matches: list[tuple[int, int, float]]) -> bool:
    """Порядок чтения верен, если сопоставленные строки идут в том же порядке, что и эталон."""
    preds = [pi for _, pi, _ in sorted(matches)]
    return preds == sorted(preds)


def segmentation_scores(gt_boxes: list, pred_boxes: list, thr: float = 0.5) -> dict:
    m = match_lines(gt_boxes, pred_boxes, thr)
    tp = len(m)
    return {"n_gt": len(gt_boxes), "n_pred": len(pred_boxes), "tp": tp,
            "recall": tp / max(1, len(gt_boxes)), "precision": tp / max(1, len(pred_boxes)),
            "order_ok": order_correct(m), "all_found": tp == len(gt_boxes), "matches": m}
