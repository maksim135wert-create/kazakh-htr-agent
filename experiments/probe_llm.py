"""Проверка, что LLM-корректор работает, на строках с ЗАВЕДОМЫМИ ошибками (казахские буквы заменены русскими).

    python -m experiments.probe_llm

Сохраняет сырые ответы Qwen3 и принятые правки в results/llm_probe.json.
"""
from __future__ import annotations

from experiments.common import run_meta, save_json
from src.pipeline.llm_correct import LLMCorrector

CASES = [  # (строка с ошибкой, правильная строка)
    ("Мен кітапты оқыдым және оган ұнады", "Мен кітапты оқыдым және оған ұнады"),
    ("Біз мектепке барамыз ертең таңертен", "Біз мектепке барамыз ертең таңертең"),
    ("Казакстан Республикасының астанасы", "Қазақстан Республикасының астанасы"),
    ("Бугін ауа райы жақсы", "Бүгін ауа райы жақсы"),
    ("Ол университетте окиды", "Ол университетте оқиды"),
]


def main() -> None:
    llm = LLMCorrector()
    rows = []
    for bad, good in CASES:
        user = f"Контекст: —\n\nСТРОКА ДЛЯ ПРОВЕРКИ:\n{bad}\n\nВерни JSON-массив правок."
        raw = llm._chat(user)
        r = llm.correct(bad, [], [])
        rows.append({"input": bad, "reference": good, "raw_response": raw, "output": r.text,
                     "edits": [e.to_dict() for e in r.edits], "rejected": r.rejected, "fixed": r.text == good})
        print(bad, "->", r.text, "| fixed:", r.text == good, flush=True)
    save_json({"meta": run_meta(None, llm=llm.version), "n": len(rows),
               "n_fixed": sum(x["fixed"] for x in rows), "rows": rows}, "llm_probe.json")


if __name__ == "__main__":
    main()
