"""Streamlit-прототип: streamlit run app/streamlit_app.py"""
from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.agent.document_agent import DocumentAgent  # noqa: E402
from src.agent.tools import ToolContext  # noqa: E402
from src.config import load_config, resolve  # noqa: E402
from src.pipeline import export as exp  # noqa: E402
from src.pipeline.segment_lines import draw_lines  # noqa: E402

st.set_page_config(page_title="Оцифровка казахской рукописи", page_icon="📝", layout="wide")
CFG = load_config()
SRC_COLOR = {"ngram": "#fff3a0", "llm": "#b8f0f0", "user": "#c6f5c6"}


@st.cache_resource(show_spinner="Загрузка моделей…")
def get_ctx(model: str, correction: str, decode: str, llm_on: bool, threshold: float) -> ToolContext:
    cfg = json.loads(json.dumps(CFG))
    cfg["llm"]["enabled"] = llm_on
    cfg["confidence"]["threshold"] = threshold
    return ToolContext(cfg, model, correction, decode)


def highlight(line: dict, which: str) -> str:
    text = line["corrected_text"] if which == "corrected" else line["original_text"]
    words = text.split(" ")
    changed = {c["word_index"]: c for c in line["changes"]}
    doubt = {d["index"] for d in line.get("doubtful", [])}
    out = []
    for i, w in enumerate(words):
        esc = html.escape(w)
        if i in changed:
            c = changed[i]
            col = SRC_COLOR.get(c["source"], "#eee")
            tip = html.escape(f"{c['original']} → {c['corrected']} ({c['source']}: {c['reason']})")
            out.append(f'<span title="{tip}" style="background:{col};padding:0 2px;border-radius:3px">{esc}</span>')
        elif i in doubt and which == "original":
            out.append(f'<span style="border-bottom:2px dotted #d33">{esc}</span>')
        else:
            out.append(esc)
    return " ".join(out)


# ------------------------------------------------------------------ боковая панель
with st.sidebar:
    st.header("Настройки")
    model = st.selectbox("Модель распознавания", ["crnn", "trocr"], help="CRNN+CTC (обучена) или TrOCR (готовая)")
    decode = st.selectbox("Декодирование CRNN", ["beam", "greedy"], disabled=model != "crnn")
    sauvola = st.selectbox("Бинаризация Сауволы", ["auto", "always", "never"])
    use_ngram = st.checkbox("Символьные n-граммы", value=True)
    use_llm = st.checkbox("Контекстная коррекция Qwen3", value=CFG["llm"]["enabled"])
    threshold = st.slider("Порог уверенности", 0.3, 0.99, float(CFG["confidence"]["threshold"]), 0.01)
    fmt = st.selectbox("Формат экспорта", ["спросить", "docx", "txt", "json"])
    correction = {(True, True): "ngram+llm", (True, False): "ngram", (False, True): "llm", (False, False): "none"}[
        (use_ngram, use_llm)]
    st.caption(f"Режим коррекции: `{correction}`")

st.title("Распознавание, исправление и оцифровка рукописных документов на казахском языке")
tab_main, tab_log, tab_metrics = st.tabs(["Документ", "Журнал агента", "Метрики"])

with tab_main:
    up = st.file_uploader("Фото или скан страницы", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "pdf"])
    examples = sorted(p.name for p in resolve("examples").glob("*") if p.suffix.lower() in (".png", ".jpg", ".txt"))
    ex = st.selectbox("…или пример из examples/", ["—"] + examples)
    run = st.button("Обработать", type="primary")

    if run:
        if up is not None:
            tmp = Path(tempfile.gettempdir()) / f"khtr_{up.name}"
            tmp.write_bytes(up.getvalue())
            path = tmp
        elif ex != "—":
            path = resolve("examples") / ex
        else:
            st.warning("Загрузите файл или выберите пример.")
            st.stop()
        ctx = get_ctx(model, correction, decode, use_llm, threshold)
        agent = DocumentAgent(ctx=ctx, ask=None, export_format=None if fmt == "спросить" else fmt,
                              sauvola=sauvola, run_name="ui", out_dir=str(resolve("out") / "ui"))
        with st.spinner("Агент обрабатывает страницу…"):
            res = agent.run(path)
        st.session_state.update(agent=agent, res=res)

    agent: DocumentAgent | None = st.session_state.get("agent")
    res = st.session_state.get("res")
    if agent is not None and res is not None:
        stt = agent.state
        if stt.pre is not None:
            c1, c2 = st.columns(2)
            vis = draw_lines(stt.pre.gray, stt.lines or [])
            c1.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Страница и найденные строки (порядок чтения)")
            if stt.pre.binary is not None:
                c2.image(stt.pre.binary, caption="После бинаризации Сауволы")
            else:
                c2.image(stt.pre.gray, caption="Без бинаризации (Саувола не потребовалась)")

        if res.status == "needs_input" and res.question:
            q = res.question
            st.subheader("Требуют проверки" if q["kind"] == "doubtful_words" else "Уточнение")
            with st.form("confirm"):
                answers = {}
                if q["kind"] == "doubtful_words":
                    for it in q["items"]:
                        st.markdown(f"**{it['line_id']}**: «{html.escape(it['line_text'])}» — слово **{it['word']}** "
                                    f"(уверенность {it['confidence']:.2f}; {', '.join(it['reasons'])})")
                        cols = st.columns([3, 2])
                        choice = cols[0].radio("вариант", it["candidates"], key=f"r_{it['key']}", horizontal=True,
                                               label_visibility="collapsed")
                        manual = cols[1].text_input("свой вариант", key=f"t_{it['key']}", label_visibility="collapsed",
                                                    placeholder="свой вариант")
                        answers[it["key"]] = manual.strip() or choice
                    sub = st.form_submit_button("Подтвердить", type="primary")
                    payload = {"words": answers}
                else:
                    f = st.radio(q["text"], q["options"], horizontal=True)
                    sub = st.form_submit_button("Выбрать", type="primary")
                    payload = {"format": f}
            if sub:
                with st.spinner("Агент продолжает…"):
                    st.session_state["res"] = agent.resume(payload)
                st.rerun()

        if res.page:
            st.subheader("Исходная и исправленная версии")
            a, b = st.columns(2)
            a.markdown("**Исходный распознанный текст**")
            b.markdown("**Исправленный текст**")
            for line in res.page["lines"]:
                a.markdown(highlight(line, "original"), unsafe_allow_html=True)
                b.markdown(highlight(line, "corrected"), unsafe_allow_html=True)
            st.caption("Подсветка: жёлтый — n-граммы, голубой — Qwen3, зелёный — пользователь; "
                       "пунктир — сомнительное слово. Наведите на слово, чтобы увидеть исходный вариант.")
        if res.status == "success":
            st.success(f"Готово: {res.message}")
            cols = st.columns(3)
            for col, f in zip(cols, ["docx", "txt", "json"]):
                p = Path(res.export_path) if res.export_path and res.export_path.endswith(f) else \
                    exp.export_document(res.page, f, resolve("out") / "ui")
                col.download_button(f"Скачать {f.upper()}", p.read_bytes(), file_name=p.name)
            if res.verification:
                with st.expander("Проверки verify_result"):
                    st.dataframe(pd.DataFrame(res.verification["checks"])[["name", "ok", "value", "threshold"]])
        elif res.status == "error":
            st.error(f"Ошибка: {res.message}. Экспорт не выполнялся.")

with tab_log:
    res = st.session_state.get("res")
    if res is None:
        st.info("Журнал появится после обработки страницы.")
    else:
        df = pd.DataFrame(res.steps)
        st.caption(f"Файл журнала: {res.log_path}")
        st.dataframe(df[["step", "action", "tool", "status", "reason", "duration_ms"]], use_container_width=True)
        with st.expander("Полные записи (вход/выход инструментов)"):
            st.json(res.steps)

with tab_metrics:
    rdir = resolve(CFG["paths"]["results"])
    summ = rdir / "summary.md"
    if summ.exists():
        st.markdown(summ.read_text(encoding="utf-8"))
    else:
        st.info("Результаты экспериментов ещё не посчитаны (experiments/*.py).")
    for fig in sorted((rdir / "figures").glob("*.png")):
        st.image(str(fig), caption=fig.stem)
