import json

from src.agent.logger import AgentLogger
from src.agent.policy import AgentState, Policy
from src.agent.registry import ToolRegistry
from src.agent.tools import build_registry
from src.config import load_config

EXPECTED_TOOLS = ["preprocess_page", "detect_text_regions", "segment_lines", "recognize_lines",
                  "suggest_corrections", "request_user_confirmation", "export_document", "verify_result"]


def test_registry_has_all_tools_from_uml():
    assert build_registry().names == EXPECTED_TOOLS


def test_registry_errors_do_not_raise():
    reg = ToolRegistry()
    reg.register("boom", lambda: 1 / 0, "падает")
    r = reg.call("boom")
    assert not r.ok and "ZeroDivisionError" in r.error
    assert not reg.call("нет_такого").ok
    reg.register("need", lambda x: x, "x обязателен", {"x": {"required": True}})
    assert not reg.call("need").ok and reg.call("need", x=2).output == 2


def test_policy_starts_with_analysis_and_stops_on_bad_input():
    pol = Policy(load_config())
    st = AgentState("x.png")
    assert pol.next_action(st).name == "analyze_input"
    st.analysis, st.input_ok = {"error": "плохой файл"}, False
    a = pol.next_action(st)
    assert a.name == "finish" and a.params["status"] == "error"


def test_policy_retries_then_fails_when_no_lines():
    pol = Policy(load_config())
    st = AgentState("x.png", analysis={"ok": True, "sauvola_reason": "-"}, input_ok=True)
    assert pol.next_action(st).name == "preprocess_page"
    a = None
    for _ in range(6):
        st.preprocess_attempts.append({"sauvola": "auto", "used_sauvola": False})
        st.pre, st.regions, st.lines = object(), [], []
        a = pol.next_action(st)
        if a.name == "finish":
            break
        assert a.name == "preprocess_page"
    assert a.name == "finish" and "не найден" in a.reason
    assert len(st.preprocess_attempts) == 1 + load_config()["agent"]["max_retries"]


def test_logger_writes_jsonl(tmp_path):
    lg = AgentLogger("t", tmp_path)
    lg.log("tool", "причина", "segment_lines", {"a": 1}, {"n": 2}, "ok", 1.5)
    rec = json.loads(lg.path.read_text(encoding="utf-8").strip())
    for k in ("timestamp", "step", "state", "action", "reason", "tool", "tool_input", "tool_output", "status",
              "duration_ms"):
        assert k in rec
