# Распознавание, исправление и оцифровка рукописных документов на казахском языке с ИИ-агентом

Курсовая работа по дисциплине «Модели и методы интеллектуальных систем».

`DocumentAgent` выполняет следующие шаги:
1. принимает фото или скан страницы;
2. выравнивает её и при необходимости бинаризует методом Сауволы;
3. находит текст моделью **DBNet** и собирает строки в порядке чтения;
4. распознаёт строки обученной **CRNN + CTC**: beam search и символьные n-граммы, альтернатива — **TrOCR**;
5. предлагает исправления (n-граммы + **Qwen3**);
6. спрашивает пользователя о сомнительных словах, именах и числах;
7. экспортирует проверенный текст в TXT, DOCX или JSON и проверяет результат (`verify_result`).

Все действия записываются в журнал `logs/agent_*.jsonl`.

## Структура

```
configs/      config.yaml (все пути и параметры), alphabet.txt (116 символов)
src/data/     download, prepare, synth, split, make_pages, annotate_tool, text_norm
src/pipeline/ preprocess (Саувола), detect (DBNet), segment_lines, recognize (CRNN/TrOCR), decode (beam search),
              ngram_lm, llm_correct (Qwen3), confidence, export
src/training/ crnn_model, dataset, train_crnn
src/agent/    document_agent (DocumentAgent), policy, registry (ToolRegistry), tools (8 инструментов), logger (AgentLogger)
app/          streamlit_app.py, cli.py
scenarios/    success / clarification / error + run_all.py
experiments/  check_segmentation, select_trocr, eval_recognizers, eval_correction, eval_agent, error_analysis
docs/         требования, архитектура, UML (docs/uml/*.puml + PNG), черновик отчёта, build_report_tables.py
examples/     страницы для повторной проверки (см. examples/README.md)
notebooks/    train_colab.ipynb (обучение на GPU в Colab), demo.ipynb
tests/        pytest
```

## Установка

Нужен Python 3.10 или новее. GPU не обязателен: устройство определяется автоматически, CPU можно включить принудительно через `KHTR_DEVICE=cpu`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision     # подходящую сборку см. https://pytorch.org
pip install -r requirements.txt
```

Модели DBNet (doctr), TrOCR и Qwen3 скачиваются с Hugging Face автоматически при первом запуске. Ключи не нужны. Если нужен токен HF, его можно задать в `.env` (см. `.env.example`).

## Данные

Подробно данные описаны в [data/README.md](data/README.md): источники, лицензии, объём, разметка, предобработка и разбиение.

```bash
python -m src.data.download     # OCRBench-Kazakh, school_notebooks_RU (выборочно), kk-Википедия, шрифты
python -m src.data.prepare      # строки, нормализация, синтетика
python -m src.data.split        # data/splits/*.jsonl + stats.json (разбиение по страницам/статьям/авторам)
python -m src.data.make_pages   # тестовые казахские страницы для агента + examples/
```

## Обучение

```bash
python -m src.pipeline.ngram_lm --train                 # символьная 5-граммная LM (Кнезер–Ней), ~5 с
python -m src.training.train_crnn                       # CRNN + CTC; лучший чекпойнт → models/crnn_best.pt
python -m src.training.train_crnn --epochs 1 --limit-train 1500 --device cpu   # короткая проверка на CPU
```

Для обучения на GPU в Colab есть ноутбук `notebooks/train_colab.ipynb`. Подробности о моделях — в [models/README.md](models/README.md).

## Запуск прототипа

```bash
streamlit run app/streamlit_app.py
python -m app.cli --input examples/kk_page_01_clean.png --model crnn --export docx --out out/
python -m scenarios.run_all        # 3 демонстрационных сценария агента, журналы в logs/
```

## Эксперименты и отчёт

```bash
python -m experiments.check_segmentation     # детекция + сегментация строк (results/segmentation_*.json)
python -m experiments.select_trocr           # выбор модели TrOCR на валидации
python -m experiments.eval_recognizers       # CRNN greedy / beam / beam+LM vs TrOCR на одном тесте
python -m experiments.eval_correction        # CER/WER до и после n-грамм и Qwen3, новые ошибки
python -m experiments.eval_agent             # доля успешных задач агента, задержка
python -m experiments.error_analysis         # ≥ 5 ошибок разных типов
python docs/build_report_tables.py           # results/summary.md + таблицы в docs/report_draft.md
pytest -q
```

Все числа в отчёте берутся из файлов `results/*.json`.

## Примеры для повторной проверки

Примеры лежат в папке `examples/`, их описание и ожидаемое поведение агента — в [examples/README.md](examples/README.md):
- 4 казахские страницы с разным фоном (чистый, с тенью, тёмный, в клетку);
- реальная страница тетради;
- 4 ошибочных входа: пустая страница, засвеченная страница, повреждённый файл и файл неверного формата.
