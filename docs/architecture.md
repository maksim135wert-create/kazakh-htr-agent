# Архитектура системы

## Схема потоков данных

```mermaid
flowchart LR
    U([Пользователь]) -->|страница JPG/PNG/PDF,<br/>параметры| UI[Интерфейс<br/>Streamlit / CLI]
    UI -->|путь к файлу, настройки| AG{{DocumentAgent<br/>анализ → выбор действия →<br/>вызов инструмента → проверка}}
    AG <-->|имя инструмента, вход / выход| REG[ToolRegistry]
    AG -->|записи шагов| LOG[(AgentLogger<br/>logs/*.jsonl)]

    subgraph TOOLS[Инструменты агента]
        T1[preprocess_page]
        T2[detect_text_regions]
        T3[segment_lines]
        T4[recognize_lines]
        T5[suggest_corrections]
        T6[request_user_confirmation]
        T7[export_document]
        T8[verify_result]
    end
    REG --> T1 & T2 & T3 & T4 & T5 & T6 & T7 & T8

    subgraph MODELS[Модели и методы]
        M0[Бинаризация Сауволы<br/>+ deskew]
        M1[DBNet<br/>doctr db_resnet50]
        M2[CRNN + CTC<br/>обученная]
        M3[TrOCR<br/>альтернатива]
        M4[CTC beam search]
        M5[Символьная n-граммная LM]
        M6[Qwen3<br/>контекстная коррекция]
    end
    T1 --> M0
    T2 --> M1
    T4 --> M2 & M3
    M2 --> M4
    M4 -.shallow fusion.-> M5
    T5 --> M5 & M6

    T1 -->|бинаризованное изображение| T2
    T2 -->|боксы областей| T3
    T3 -->|изображения строк + bbox<br/>в порядке чтения| T4
    T4 -->|Hypothesis: text, n-best,<br/>char_probs, confidence| T5
    T5 -->|правки + сомнительные слова| T6
    T6 <-->|вопрос / ответ| UI
    T6 -->|подтверждённый текст| T7
    T7 -->|TXT / DOCX / JSON| OUT[(out/)]
    T7 --> T8
    T8 -->|ok / ошибка| AG
    AG -->|исходная и исправленная версии,<br/>файл экспорта, журнал| UI

    MS[(models/<br/>веса CRNN, n-граммы)] -.-> M2 & M5
    HF[(Hugging Face Hub<br/>DBNet, TrOCR, Qwen3)] -.-> M1 & M3 & M6
```

## Описание

| Слой | Компоненты | Ответственность |
|---|---|---|
| Интерфейс | `app/streamlit_app.py`, `app/cli.py` | Ввод страницы и параметров, показ версий текста, подтверждение сомнительных слов, экспорт, журнал и метрики |
| Агент | `DocumentAgent` (`src/agent/document_agent.py`), `policy.py`, `ToolRegistry`, `AgentLogger` | Цикл «анализ ввода → выбор действия → вызов инструмента → проверка», повторы и обработка ошибок, уточнение у пользователя |
| Инструменты | `src/agent/tools.py` → функции из `src/pipeline/` | Обёртки над шагами конвейера с единым форматом входа и выхода |
| Модели | DBNet, CRNN+CTC, TrOCR, n-граммы, Qwen3 | Детекция, распознавание, коррекция |
| Хранилище | `data/`, `models/`, `logs/`, `out/`, `results/` | Данные, веса, журналы, экспорт, результаты экспериментов |

### Политика выбора действия (`policy.py`)

Состояние агента — набор уже полученных артефактов: `image`, `binary`, `regions`, `lines`, `hypotheses`, `corrections`, `confirmed`, `exported`, `verified`. Следующее действие — первый инструмент, чьи входы уже есть, а выход ещё нет. Исключения:

- после `analyze_input` агент решает, включать ли Сауволу (по контрасту и неравномерности фона);
- если `segment_lines` вернул 0 строк, агент повторяет `preprocess_page` с другими параметрами: переключает Сауволу или меняет `window` и `k`. После `agent.max_retries` попыток он сообщает об ошибке и ничего не экспортирует;
- если после `suggest_corrections` есть сомнительные слова или пользователь не указал формат, вызывается `request_user_confirmation`;
- если `verify_result` не прошёл из-за чрезмерной правки LLM, правка откатывается к варианту n-грамм или исходному, и проверка повторяется.

Опционально (`agent.planner: llm`) действие выбирает Qwen3 и возвращает JSON `{"tool": ..., "reason": ...}`. Если ответ невалиден, агент возвращается к правилам.
