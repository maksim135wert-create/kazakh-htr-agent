"""Сборка сводных таблиц из results/*.json → results/summary.md и графики results/figures/*.png.
Таблицы вставляются в docs/report_draft.md между маркерами <!-- TABLE:name --> … <!-- /TABLE:name -->.

    python docs/build_report_tables.py

Числа берутся ТОЛЬКО из файлов результатов; если файла нет — таблица заменяется на
«TODO: запустить <скрипт>».
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"


def load(name: str):
    p = RES / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def pct(x) -> str:
    return "—" if x is None else f"{100 * x:.2f} %"


def t_data() -> str:
    s = json.load(open(ROOT / "data/splits/stats.json", encoding="utf-8")) if (ROOT / "data/splits/stats.json").exists() else None
    if not s:
        return "TODO: запустить python -m src.data.split"
    rows = ["| Выборка | Единиц | Страниц / статей | Источники | Доля казахских букв |", "|---|---|---|---|---|"]
    for k in ("train", "val", "test", "test_kohtd", "test_notebooks"):
        v = s["splits"].get(k)
        if v:
            src = ", ".join(f"{a}: {b}" for a, b in v["by_source"].items())
            rows.append(f"| {k} | {v['n_units']} | {v['n_pages_or_docs']} | {src} | {pct(v['kazakh_letter_share'])} |")
    return "\n".join(rows)


def t_training() -> str:
    p = ROOT / "models/training_log.csv"
    meta = ROOT / "models/crnn_best.json"
    if not p.exists() or not meta.exists():
        return "TODO: запустить python -m src.training.train_crnn"
    m = json.load(open(meta, encoding="utf-8"))
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    out = [f"Лучший чекпойнт: эпоха {m['epoch']}, val CER {pct(m['val_cer'])}, val WER {pct(m['val_wer'])}, "
           f"параметров {m['params']:,}, sha256 {m['sha256_12']}, дата {m['date']}.", "",
           "| Эпоха | train loss | val loss | val CER | val CER (тетради) | val CER (синтетика kk) | val CER (KOHTD) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        kv = r.get("val_cer_kohtd")
        out.append(f"| {r['epoch']} | {r['train_loss']} | {r['val_loss']} | {pct(float(r['val_cer']))} | "
                   f"{pct(float(r['val_cer_notebooks']))} | {pct(float(r['val_cer_synth']))} | "
                   f"{pct(float(kv)) if kv not in (None, '', 'nan') else '—'} |")
    return "\n".join(out)


def t_segmentation() -> str:
    rows = ["| Режим Сауволы | Страницы | Recall строк | Precision строк | Все строки найдены | Порядок чтения верен | Время, с |",
            "|---|---|---|---|---|---|---|"]
    found = False
    for mode in ("auto", "always", "never"):
        r = load(f"segmentation_{mode}.json")
        if not r:
            continue
        found = True
        for k, v in r["summary"].items():
            if v:
                rows.append(f"| {mode} | {k} ({v['n_pages']}) | {pct(v['line_recall'])} | {pct(v['line_precision'])} | "
                            f"{pct(v['pages_all_lines_found'])} | {pct(v['pages_order_ok'])} | {v['mean_time_s']} |")
    return "\n".join(rows) if found else "TODO: запустить python -m experiments.check_segmentation"


def t_recognizers() -> str:
    r = load("recognizers.json")
    if not r:
        return "TODO: запустить python -m experiments.eval_recognizers"
    rows = ["| Подход | test (OCRBench): CER | WER | test_kohtd: CER | WER | CER (слова с каз. буквами, kohtd) | "
            "test_notebooks: CER | Задержка, мс/строку | Параметров | Размер, МБ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in r["variants"].items():
        t, k, n = v.get("test", {}), v.get("test_kohtd", {}), v.get("test_notebooks", {})
        rows.append(f"| {name} | {pct(t.get('cer'))} | {pct(t.get('wer'))} | {pct(k.get('cer'))} | {pct(k.get('wer'))} | "
                    f"{pct(k.get('cer_with_kazakh_letters'))} | {pct(n.get('cer'))} | {t.get('latency_ms_mean')} | "
                    f"{v['params']:,} | {v['size_mb']} |")
    rows.append(f"\ntest — {r['variants'][next(iter(r['variants']))]['test']['n']} реальных рукописных казахских слов; "
                f"test_notebooks — {r['meta']['n_notebooks']} реальных строк тетрадей. Устройство: {r['meta']['device']} "
                f"({r['meta'].get('gpu') or r['meta'].get('cpu')}). TrOCR: `{r['meta']['trocr_model']}`.")
    return "\n".join(rows)


def t_trocr_selection() -> str:
    r = load("trocr_selection.json")
    if not r:
        return "TODO: запустить python -m experiments.select_trocr"
    rows = ["| Модель TrOCR | val CER | val CER (тетради) | val CER (синтетика kk) | val CER (KOHTD) | с/строку |",
            "|---|---|---|---|---|---|"]
    for k, v in r["candidates"].items():
        if "cer" in v:
            rows.append(f"| `{k}` | {pct(v['cer'])} | {pct(v['cer_notebooks'])} | {pct(v['cer_synth_kk'])} | "
                        f"{pct(v.get('cer_kohtd'))} | {v['sec_per_line']} |")
        else:
            rows.append(f"| `{k}` | ошибка загрузки | | | |")
    rows.append(f"\nВыбрана: `{r['selected']}` (минимальный CER на {r['n']} строках валидации).")
    return "\n".join(rows)


def t_correction() -> str:
    r = load("correction.json")
    if not r:
        return "TODO: запустить python -m experiments.eval_correction"
    names = {"none": "до коррекции", "ngram": "после n-грамм", "llm": "после Qwen3", "ngram+llm": "n-граммы + Qwen3"}
    rows = ["| Этап | CER | WER | Правок | Исправлено слов | Новых ошибок (было верно → стало неверно) |",
            "|---|---|---|---|---|---|"]
    for k, v in r["modes"].items():
        rows.append(f"| {names.get(k, k)} | {pct(v['cer'])} | {pct(v['wer'])} | {v['n_edits']} | {v['n_fixed']} | {v['n_new_errors']} |")
    ex = []
    for k, v in r["modes"].items():
        for e in v["new_errors"][:4]:
            ex.append(f"- `{k}`: эталон «{e['ref']}», до коррекции «{e['before']}», после «{e['after']}»")
    if ex:
        rows += ["", "Новые ошибки, внесённые коррекцией (примеры):", *ex]
    rows.append(f"\nБазовая модель: `{r['meta']['base']}`; LLM: `{r['meta']['llm']}`.")
    return "\n".join(rows)


def t_agent() -> str:
    r = load("agent_eval.json")
    if not r:
        return "TODO: запустить python -m experiments.eval_agent"
    names = {"accept_proposed": "без помощи пользователя (принимает предложения)",
             "oracle": "с подтверждением сомнительных слов пользователем"}
    rows = ["| Режим | Доля успешных задач | Строки найдены по порядку | CER страницы < порога | Экспорт + verify_result | "
            "CER страницы до / после коррекции | Задержка, с/страницу (сред. / макс.) |", "|---|---|---|---|---|---|---|"]
    for u, v in r["users"].items():
        c = v["criteria_rates"]
        rows.append(f"| {names.get(u, u)} | {pct(v['task_success_rate'])} ({v['n_success']}/{v['n_tasks']}) | "
                    f"{pct(c['lines_found_in_order'])} | {pct(c['page_cer_below_threshold'])} | {pct(c['export_verified'])} | "
                    f"{pct(v['mean_page_cer_before_correction'])} / {pct(v['mean_page_cer'])} | "
                    f"{v['mean_latency_s']} / {v['max_latency_s']} |")
    e = r["error_inputs"]
    rows.append(f"\nОшибочные входы обработаны корректно (статус error, без экспорта): {pct(e['rate_handled'])} "
                f"({sum(x['handled_correctly'] for x in e['cases'])}/{len(e['cases'])}). "
                f"Порог CER страницы: {r['meta']['page_cer_threshold']}. Модель: {r['meta']['model']}.")
    return "\n".join(rows)


def t_scenarios() -> str:
    r = load("scenarios.json")
    if not r:
        return "TODO: запустить python -m scenarios.run_all"
    rows = ["| Сценарий | Статус | Ожидался | Шагов | Инструменты | Вопросы пользователю | Повторы | Журнал |",
            "|---|---|---|---|---|---|---|---|"]
    for x in r["runs"]:
        rows.append(f"| {x['scenario']} | {x['status']} | {x['expected_status']} | {x['n_steps']} | "
                    f"{len(set(x['tools_called']))} | {', '.join(q for q in x['questions'] if q) or '—'} | {x['retries']} | "
                    f"`{Path(x['log']).name}` |")
    rows.append(f"\nПройдено: {r['passed']}/{r['total']}.")
    return "\n".join(rows)


def t_errors() -> str:
    p = RES / "error_analysis.md"
    return p.read_text(encoding="utf-8") if p.exists() else "TODO: запустить python -m experiments.error_analysis"


TABLES = {"data": t_data, "training": t_training, "segmentation": t_segmentation, "trocr_selection": t_trocr_selection,
          "recognizers": t_recognizers, "correction": t_correction, "agent": t_agent, "scenarios": t_scenarios,
          "errors": t_errors}
TITLES = {"data": "Данные", "training": "Обучение CRNN", "segmentation": "Детекция и сегментация строк",
          "trocr_selection": "Выбор модели TrOCR (валидация)", "recognizers": "Сравнение распознавателей (тест)",
          "correction": "Коррекция: до и после", "agent": "Агент: доля успешно выполненных задач",
          "scenarios": "Демонстрационные сценарии", "errors": "Анализ ошибок"}


def figures() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir = RES / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    p = ROOT / "models/training_log.csv"
    if p.exists():
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        ep = [int(r["epoch"]) for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].plot(ep, [float(r["train_loss"]) for r in rows], "o-", label="train")
        ax[0].plot(ep, [float(r["val_loss"]) for r in rows], "s-", label="val")
        ax[0].set_title("CTC loss"), ax[0].set_xlabel("эпоха"), ax[0].legend()
        ax[1].plot(ep, [float(r["val_cer"]) for r in rows], "o-", label="val (всё)")
        ax[1].plot(ep, [float(r["val_cer_notebooks"]) for r in rows], "s--", label="тетради")
        ax[1].plot(ep, [float(r["val_cer_synth"]) for r in rows], "^--", label="синтетика kk")
        if rows and rows[0].get("val_cer_kohtd") not in (None, ""):
            ax[1].plot(ep, [float(r["val_cer_kohtd"]) for r in rows], "d-", label="KOHTD")
        ax[1].set_title("val CER"), ax[1].set_xlabel("эпоха"), ax[1].legend()
        fig.tight_layout(), fig.savefig(fig_dir / "training_curves.png", dpi=130), plt.close(fig)
    r = load("recognizers.json")
    if r:
        names = list(r["variants"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        x = range(len(names))
        ax.bar([i - 0.2 for i in x], [r["variants"][n]["test"]["cer"] for n in names], 0.4, label="test (kk слова)")
        ax.bar([i + 0.2 for i in x], [r["variants"][n]["test_notebooks"]["cer"] for n in names], 0.4, label="test_notebooks")
        ax.set_xticks(list(x)), ax.set_xticklabels(names), ax.set_ylabel("CER"), ax.legend(), ax.set_title("CER распознавателей")
        fig.tight_layout(), fig.savefig(fig_dir / "recognizers_cer.png", dpi=130), plt.close(fig)
    c = load("correction.json")
    if c:
        modes = list(c["modes"])
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.bar(modes, [c["modes"][m]["cer"] for m in modes], label="CER")
        ax.plot(modes, [c["modes"][m]["wer"] for m in modes], "ko-", label="WER")
        ax.set_title("Качество до и после коррекции"), ax.legend()
        fig.tight_layout(), fig.savefig(fig_dir / "correction.png", dpi=130), plt.close(fig)


def write_models_readme() -> None:
    """models/README.md: название, версия/хеш, гиперпараметры, объём данных, обоснование — из файлов метаданных."""
    lines = ["# Модели проекта", "", "Файл сгенерирован `docs/build_report_tables.py` из метаданных чекпойнтов и `results/*.json`.", ""]
    cfg_path = ROOT / "configs/config.yaml"
    import yaml

    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    for name in ("crnn_best", "crnn_v1_no_kohtd"):
        meta = ROOT / "models" / f"{name}.json"
        if not meta.exists():
            continue
        m = json.load(open(meta, encoding="utf-8"))
        title = "CRNN + CTC (основная модель)" if name == "crnn_best" else "CRNN + CTC, версия без KOHTD (для сравнения)"
        lines += [f"## {title} — `models/{name}.pt`", "",
                  f"- Архитектура: {m.get('arch')}; параметров: {m.get('params'):,}",
                  f"- Версия: эпоха {m['epoch']}, дата {m['date']}, sha256 (первые 12): `{m.get('sha256_12')}`",
                  f"- Качество на валидации: CER {pct(m['val_cer'])}, WER {pct(m['val_wer'])}",
                  f"- Обучающих примеров: {m.get('train_size')}, валидационных (подвыборка): {m.get('val_size')}",
                  f"- Гиперпараметры: `{json.dumps(m.get('hparams'), ensure_ascii=False)}`",
                  f"- Алфавит: {len(m.get('alphabet', []))} символов (configs/alphabet.txt) + CTC blank", ""]
    lines += ["**Почему CRNN + CTC.** Компактная (≈13 млн параметров) и быстрая на CPU модель; стандартный подход для "
              "рукописных строк. CTC даёт посимвольные вероятности → уверенность слов (порог для подтверждения пользователем) "
              "и n-best гипотезы для beam search с языковой моделью. Обучается с нуля под казахский алфавит (116 символов), "
              "чего не позволяют готовые англоязычные модели.", ""]
    lm = ROOT / "models/char_ngram.json"
    if lm.exists():
        m = json.load(open(lm, encoding="utf-8"))
        lines += ["## Символьная n-граммная LM — `models/char_ngram.pkl`", "",
                  f"- Порядок {m['order']}, сглаживание {m['smoothing']} (D = {m['discount']}); корпус: {m['n_lines']} абзацев, "
                  f"{m['n_chars']:,} символов казахской Википедии; словарь {m['vocab_words']:,} слов (частота ≥ 2)",
                  f"- Перплексия на отложенных абзацах: {m.get('heldout_perplexity')}; дата {m['created']}",
                  "- Применение: shallow fusion в CTC beam search (α, β в конфиге) и подбор вариантов для слов вне словаря.", ""]
    sel = load("trocr_selection.json")
    lines += ["## TrOCR (альтернативная модель, готовая)", "",
              f"- Модель: `{(sel or {}).get('selected') or cfg['recognize']['trocr']['name']}` (Hugging Face), выбрана по CER на валидации "
              "среди кириллических версий; англ. `microsoft/trocr-*` кириллицу не знает.",
              f"- Генерация: beam search, num_beams = {cfg['recognize']['trocr']['num_beams']}, n-best = {cfg['recognize']['trocr']['num_return_sequences']}.", "",
              "## DBNet — детекция текста", "", f"- `doctr`, архитектура `{cfg['detect']['arch']}`, веса предобучены авторами doctr; "
              "используется без дообучения, боксы слов объединяются в строки (src/pipeline/segment_lines.py).", "",
              "## Qwen3 — контекстная коррекция", "", f"- `{cfg['llm']['model']}` через `transformers` (или Ollama `{cfg['llm']['ollama_model']}`), "
              f"temperature = {cfg['llm']['temperature']}, без режима рассуждений; ответ — строгий JSON; правки, меняющие "
              f"> {int(cfg['llm']['max_change_ratio'] * 100)} % символов строки, отклоняются.", ""]
    (ROOT / "models/README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    figures()
    write_models_readme()
    md = ["# Сводка результатов", "", "Сгенерировано `docs/build_report_tables.py` из `results/*.json`.", ""]
    built = {}
    for k, fn in TABLES.items():
        built[k] = fn()
        md += [f"## {TITLES[k]}", "", built[k], ""]
    for f in sorted((RES / "figures").glob("*.png")):
        md.append(f"![{f.stem}](figures/{f.name})")
    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    rep = ROOT / "docs/report_draft.md"
    if rep.exists():
        text = rep.read_text(encoding="utf-8")
        for k, v in built.items():
            v_rep = v.replace("](figures/", "](../results/figures/").replace("![](figures/", "![](../results/figures/")
            text = re.sub(rf"(<!-- TABLE:{k} -->)(.*?)(<!-- /TABLE:{k} -->)",
                          lambda m: f"{m.group(1)}\n{v_rep}\n{m.group(3)}", text, flags=re.S)
        rep.write_text(text, encoding="utf-8")
    print("results/summary.md обновлён" + (", таблицы вставлены в docs/report_draft.md" if rep.exists() else ""))


if __name__ == "__main__":
    main()
