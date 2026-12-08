"""Анализ ошибок: не менее 5 ошибок РАЗНЫХ типов с ожидаемым и фактическим результатом и причиной.

    python -m experiments.error_analysis --base crnn_beam_lm

Источники: предсказания на тесте (results/predictions), результаты коррекции (results/correction.json),
сегментации (results/segmentation_auto.json) и агента (results/agent_eval.json).
Типы: сегментация; путаница казахских букв (і/и, ү/у, ұ/у, қ/к, ң/н, ғ/г, ө/о, ә/а); число; имя;
ошибочная правка коррекции (n-граммы/LLM); пропуск/лишние символы; регистр.
Поле «вероятная причина» заполняется полуавтоматически по типу ошибки и может быть уточнено вручную
в results/error_analysis_notes.json (ключ — id примера).
Итог: results/error_analysis.json, results/error_analysis.md, изображения — results/figures/errors/.
"""
from __future__ import annotations

import argparse
import difflib
import json
import shutil

import cv2

from experiments.common import load_json, load_predictions, save_json
from src.config import load_config, resolve
from src.eval.metrics import cer_one
from src.imgio import imread, imwrite

PAIRS = [("і", "и"), ("ү", "у"), ("ұ", "у"), ("қ", "к"), ("ң", "н"), ("ғ", "г"), ("ө", "о"), ("ә", "а"), ("һ", "х")]
CAUSES = {
    "kazakh_letter": "буква с диакритикой/хвостиком (ң, қ, ұ, ү, ғ) отличается от русской пары одним коротким штрихом; "
                     "в беглом почерке штрих теряется, и модель выбирает более частую русскую букву",
    "punctuation": "расхождение только в пунктуации/пробеле перед знаком: в разметке OCRBench точка иногда "
                   "отделена пробелом, модель точку не видит или пишет слитно",
    "number": "цифры и единицы измерения редки в обучающих данных; n-граммы и LLM не могут проверить число по смыслу",
    "name": "имя собственное отсутствует в словаре n-грамм; LLM не знает правильного написания — нужна проверка пользователем",
    "correction": "коррекция заменила правильное, но редкое слово на более частое похожее слово из словаря/LLM",
    "segmentation": "детектор DBNet не нашёл бледный текст на фоне линовки/клетки или разрезал строку — "
                    "строка не попала в распознавание",
    "char_drop": "слитное письмо: соседние буквы сливаются в штрих, CTC пропускает или дублирует символ",
    "case": "заглавная и строчная буква в рукописи различаются только размером",
    "other": "сложный/нестандартный почерк, нехарактерный для обучающих данных",
}


def kazakh_confusion(ref: str, hyp: str) -> str | None:
    sm = difflib.SequenceMatcher(a=ref.lower(), b=hyp.lower(), autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "replace":
            for x, y in zip(ref.lower()[a0:a1], hyp.lower()[b0:b1]):
                for p in PAIRS:
                    if {x, y} == set(p):
                        return f"{x}→{y}"
    return None


def _letters(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum())


def classify(ref: str, hyp: str) -> str:
    if any(c.isdigit() for c in ref):
        return "number"
    if _letters(ref) == _letters(hyp):
        return "punctuation"
    if _letters(ref).lower() == _letters(hyp).lower():
        return "case"
    if kazakh_confusion(ref, hyp):
        return "kazakh_letter"
    if abs(len(ref) - len(hyp)) >= 2:
        return "char_drop"
    return "other"


def save_crop(image_rel: str, name: str) -> str:
    out = resolve("results/figures/errors")
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{name}.png"
    img = imread(resolve(image_rel), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        imwrite(dst, img)
    return str(dst.relative_to(resolve("."))).replace("\\", "/")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="crnn_beam_lm")
    ap.add_argument("--per-type", type=int, default=2)
    args = ap.parse_args()
    notes = load_json("error_analysis_notes.json") or {}
    preds = load_predictions(args.base, "test")
    errors = []
    by_type: dict[str, list] = {}
    for p in preds:
        if p["hyp"] == p["ref"]:
            continue
        t = classify(p["ref"], p["hyp"])
        by_type.setdefault(t, []).append(p)
    for t, items in by_type.items():
        items.sort(key=lambda p: cer_one(p["ref"], p["hyp"]))  # сначала «почти верные» — показательнее
        for p in items[: args.per_type]:
            conf = kazakh_confusion(p["ref"], p["hyp"])
            errors.append({"id": p["id"], "type": t, "stage": "распознавание", "expected": p["ref"],
                           "actual": p["hyp"], "cer": round(cer_one(p["ref"], p["hyp"]), 3),
                           "confidence": p["confidence"], "detail": conf,
                           "image": save_crop(p["image"], p["id"]),
                           "cause": notes.get(p["id"], CAUSES[t])})
    corr = load_json("correction.json")
    if corr:
        for mode in ("ngram+llm", "llm", "ngram"):
            m = corr["modes"].get(mode)
            if m and m["new_errors"]:
                img = {p["id"]: p["image"] for p in preds}
                for e in m["new_errors"][: args.per_type]:
                    errors.append({"id": e["id"], "type": "correction", "stage": f"коррекция ({mode})",
                                   "expected": e["ref"], "actual": e["after"], "before_correction": e["before"],
                                   "cer": round(cer_one(e["ref"], e["after"]), 3), "image": save_crop(img[e["id"]], e["id"] + "_corr"),
                                   "cause": notes.get(e["id"], CAUSES["correction"])})
                break
    seg = load_json("segmentation_auto.json")
    if seg:
        bad = [p for p in seg["pages"] if p["source"].startswith("ocrbench") and not p["all_found"]]
        for p in bad[:1]:
            vis = resolve("out/debug") / f"{p['page_id']}_lines.png"
            img_rel = None
            if vis.exists():
                dst = resolve("results/figures/errors") / f"{p['page_id']}_segmentation.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(vis, dst)
                img_rel = str(dst.relative_to(resolve("."))).replace("\\", "/")
            gt = next(json.loads(l) for l in open(resolve("data/processed/pages_kk.jsonl"), encoding="utf-8")
                      if json.loads(l)["page_id"] == p["page_id"])
            errors.append({"id": p["page_id"], "type": "segmentation", "stage": "детекция/сегментация",
                           "expected": f"{p['n_gt']} строк: " + " | ".join(l["text"] for l in gt["lines"]),
                           "actual": f"найдено {p['n_pred']} строк, совпало {p['tp']} (IoU ≥ 0.5)",
                           "image": img_rel, "cause": notes.get(p["page_id"], CAUSES["segmentation"])})
    types = sorted({e["type"] for e in errors})
    res = {"base": args.base, "n_errors": len(errors), "n_types": len(types), "types": types,
           "type_counts_on_test": {t: len(v) for t, v in by_type.items()}, "errors": errors}
    save_json(res, "error_analysis.json")
    md = ["| № | Тип | Этап | Изображение | Ожидаемый результат | Фактический результат | Вероятная причина |",
          "|---|---|---|---|---|---|---|"]
    for i, e in enumerate(errors, 1):
        act = e["actual"] + (f" (до коррекции: {e['before_correction']})" if e.get("before_correction") else "")
        if e.get("detail"):
            act += f" [{e['detail']}]"
        img = f"![]({e['image'].replace('results/', '')})" if e.get("image") else "—"
        md.append(f"| {i} | {e['type']} | {e['stage']} | {img} | {e['expected']} | {act} | {e['cause']} |")
    (resolve("results") / "error_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"ошибок: {len(errors)}, типов: {len(types)} {types}")
    print("распределение ошибок на тесте по типам:", res["type_counts_on_test"])


if __name__ == "__main__":
    main()
