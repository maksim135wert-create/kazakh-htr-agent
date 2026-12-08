# Модели проекта

Файл сгенерирован `docs/build_report_tables.py` из метаданных чекпойнтов и `results/*.json`.

## CRNN + CTC (основная модель) — `models/crnn_best.pt`

- Архитектура: CRNN(VGG-BN + 2xBiLSTM) + CTC; параметров: 13,221,429
- Версия: эпоха 6, дата 2026-12-01T01:07:53, sha256 (первые 12): `126693344f9e`
- Качество на валидации: CER 6.79 %, WER 28.68 %
- Обучающих примеров: 178594, валидационных (подвыборка): 4000
- Гиперпараметры: `{"hidden": 256, "lstm_layers": 2, "dropout": 0.2, "lr": 0.001, "batch_size": 32, "line_height": 64, "max_width": 1024, "optimizer": "AdamW(wd=1e-4)", "scheduler": "ReduceLROnPlateau(0.5, patience=2)", "amp": true, "seed": 42, "init_from": "models/crnn_v1_no_kohtd.pt", "train_sources": ["kohtd", "school_notebooks_ru", "synthetic_kk"]}`
- Алфавит: 116 символов (configs/alphabet.txt) + CTC blank

## CRNN + CTC, версия без KOHTD (для сравнения) — `models/crnn_v1_no_kohtd.pt`

- Архитектура: CRNN(VGG-BN + 2xBiLSTM) + CTC; параметров: 13,221,429
- Версия: эпоха 2, дата 2026-11-30T22:33:35, sha256 (первые 12): `d658b72b4c91`
- Качество на валидации: CER 11.75 %, WER 41.20 %
- Обучающих примеров: 69974, валидационных (подвыборка): 3000
- Гиперпараметры: `{"hidden": 256, "lstm_layers": 2, "dropout": 0.2, "lr": 0.001, "batch_size": 32, "line_height": 64, "max_width": 1024, "optimizer": "AdamW(wd=1e-4)", "scheduler": "ReduceLROnPlateau(0.5, patience=2)", "amp": true, "seed": 42}`
- Алфавит: 116 символов (configs/alphabet.txt) + CTC blank

**Почему CRNN + CTC.** Компактная (≈13 млн параметров) и быстрая на CPU модель; стандартный подход для рукописных строк. CTC даёт посимвольные вероятности → уверенность слов (порог для подтверждения пользователем) и n-best гипотезы для beam search с языковой моделью. Обучается с нуля под казахский алфавит (116 символов), чего не позволяют готовые англоязычные модели.

## Символьная n-граммная LM — `models/char_ngram.pkl`

- Порядок 5, сглаживание kneser_ney (D = 0.75); корпус: 51388 абзацев, 7,770,838 символов казахской Википедии; словарь 49,576 слов (частота ≥ 2)
- Перплексия на отложенных абзацах: 4.011; дата 2026-11-30T22:06:53
- Применение: shallow fusion в CTC beam search (α, β в конфиге) и подбор вариантов для слов вне словаря.

## TrOCR (альтернативная модель, готовая)

- Модель: `cyrillic-trocr/trocr-handwritten-cyrillic` (Hugging Face), выбрана по CER на валидации среди кириллических версий; англ. `microsoft/trocr-*` кириллицу не знает.
- Генерация: beam search, num_beams = 5, n-best = 5.

## DBNet — детекция текста

- `doctr`, архитектура `db_resnet50`, веса предобучены авторами doctr; используется без дообучения, боксы слов объединяются в строки (src/pipeline/segment_lines.py).

## Qwen3 — контекстная коррекция

- `Qwen/Qwen3-1.7B` через `transformers` (или Ollama `qwen3:1.7b`), temperature = 0.0, без режима рассуждений; ответ — строгий JSON; правки, меняющие > 30 % символов строки, отклоняются.
