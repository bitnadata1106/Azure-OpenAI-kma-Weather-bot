"""
LangGraph 계층 테스트: 라우팅, tool 실행, 메시지 제한, 그래프 전체 흐름 (mock LLM + 가짜 기상청).
"""

import json

import pytest
from langgraph.errors import GraphRecursionError

import graph
from graph import (
    END,
    MESSAGES_LIMIT,
    ask,
    new_chat_graph,
    pending_function_calls,
    route_after_llm,
    run_tool,
    trim_to_recent_messages,
)
from services import openai_service as svc


# ---- 테스트용 항목 만들기 ----
def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id, location="서울"):
    return {"type": "function_call", "call_id": call_id, "name": "get_weather",
            "arguments": json.dumps({"location": location}, ensure_ascii=False)}


def output(call_id):
    return {"type": "function_call_output", "call_id": call_id, "output": '{"status": "ok"}'}


# ---- 처리하지 않은 tool 요청 찾기 / 조건부 엣지 ----
def test_pending_matches_by_call_id():
    items = [user("q"), call("a"), call("b"), output("a")]
    assert [c["call_id"] for c in pending_function_calls(items)] == ["b"]  # 여러 개 중 결과 없는 것만


@pytest.mark.parametrize(
    "items, expected",
    [
        ([user("q"), call("a")], "tools"),
        ([user("q"), call("a"), output("a"), assistant("답")], END),
        ([user("q"), assistant("답")], END),
    ],
)
def test_route_after_llm(items, expected):
    assert route_after_llm({"items": items}) == expected


# ---- tool 실행: 어떤 실패든 dict로 ----
def test_run_tool_errors():
    assert "알 수 없는 tool" in run_tool("no_such_tool", "{}")["message"]
    assert "JSON" in run_tool("get_weather", "{bad json")["message"]
    assert "TypeError" in run_tool("get_weather", '{"city": "서울"}')["message"]


def test_tools_node_returns_outputs_with_same_call_id(fake_kma):
    result = graph.tools_node({"items": [user("q"), call("call_x", "전주")]})
    (out,) = result["items"]
    assert out["type"] == "function_call_output"
    assert out["call_id"] == "call_x"
    assert isinstance(out["output"], str)  # output은 문자열이어야 한다
    assert json.loads(out["output"])["location"] == "전북특별자치도 전주시"


# ---- 최근 6개 메시지 제한 ----
def _long_history(turns):
    items = []
    for i in range(turns):
        items += [user(f"q{i}"), call(f"c{i}"), output(f"c{i}"), assistant(f"a{i}")]
    return items


def test_trim_keeps_short_history():
    items = [user("q"), assistant("a")]
    assert trim_to_recent_messages(items) == items


def test_trim_cuts_at_user_and_keeps_pairs():
    items = _long_history(5) + [user("now")]
    trimmed = trim_to_recent_messages(items)

    assert trimmed[0]["role"] == "user"  # 항상 턴 시작에서 자른다
    assert trimmed[-1] == user("now")
    assert sum(graph._is_text_message(i) for i in trimmed) <= MESSAGES_LIMIT
    calls = {i["call_id"] for i in trimmed if i.get("type") == "function_call"}
    outputs = {i["call_id"] for i in trimmed if i.get("type") == "function_call_output"}
    assert outputs <= calls  # 짝 없는 function_call_output이 없다


def test_trim_keeps_current_turn_even_if_long():
    items = [user("old"), assistant("a")] + [user("now")] + [assistant(f"x{i}") for i in range(8)]
    assert trim_to_recent_messages(items)[0] == user("now")


# ---- 그래프 전체 실행 ----
@pytest.fixture
def chat(fake_kma):
    return new_chat_graph()


def _state(g, thread_id):
    return g.get_state({"configurable": {"thread_id": thread_id}}).values["items"]


def test_weather_question_flow(chat):
    answer = ask(chat, "전주 날씨 알려줘", thread_id="t1")
    assert "전북특별자치도 전주시" in answer

    types = [i.get("type", "user") for i in _state(chat, "t1")]
    assert types == ["user", "function_call", "function_call_output", "message"]


def test_plain_question_skips_tools(chat):
    ask(chat, "안녕?", thread_id="t2")
    assert [i.get("type", "user") for i in _state(chat, "t2")] == ["user", "message"]


def test_conversation_continues_by_thread_id(chat):
    ask(chat, "중구 날씨", thread_id="t3")
    answer = ask(chat, "부산 중구", thread_id="t3")  # 이전 대화(ambiguous)를 checkpointer가 기억
    assert "부산광역시 중구" in answer

    ask(chat, "부산 중구", thread_id="other")  # 다른 thread는 이전 대화를 모른다
    assert len(_state(chat, "other")) == 2


def test_llm_receives_trimmed_items(chat, monkeypatch):
    sent = []
    original = graph.create_response
    monkeypatch.setattr(graph, "create_response", lambda items, **kw: sent.append(items) or original(items, **kw))

    for q in ["안녕", "서울 날씨", "중구 날씨", "부산 중구", "반가워", "전주 날씨", "고마워"]:
        ask(chat, q, thread_id="t4")

    assert len(_state(chat, "t4")) > max(len(s) for s in sent)  # State는 지우지 않는다
    for items in sent:
        assert items[0]["role"] == "user"
        assert sum(graph._is_text_message(i) for i in items) <= MESSAGES_LIMIT


def test_recursion_limit_stops_endless_tool_calls(chat, monkeypatch):
    endless = lambda items, **kw: svc._build_response(
        [svc._function_call_item("get_weather", {"location": "서울"})], None)
    monkeypatch.setattr(graph, "create_response", endless)
    with pytest.raises(GraphRecursionError):
        ask(chat, "서울 날씨", thread_id="t5")


# ---- 이번 턴의 tool 호출 기록 (Streamlit 화면의 흐름 표시용) ----
def test_tool_traces_pair_by_call_id_in_current_turn():
    items = [
        user("부산 날씨"), call("c_old", "부산"), output("c_old"), assistant("부산은 맑아요"),  # 지난 턴
        user("서울 날씨"), call("c1", "서울"), call("c2", "중구"), output("c2"), output("c1"),
        assistant("서울은 ..."),
    ]
    traces = graph.tool_traces(graph.current_turn(items))
    assert [t.arguments for t in traces] == [{"location": "서울"}, {"location": "중구"}]  # 지난 턴은 빠진다
    assert all(t.name == "get_weather" for t in traces)
    assert all(t.result is not None for t in traces)  # 결과 순서가 달라도 call_id로 짝을 찾는다


def test_tool_traces_keep_raw_text_and_missing_result():
    items = [user("x"), {"type": "function_call", "call_id": "c1", "name": "get_weather", "arguments": "{not json"}]
    [trace] = graph.tool_traces(items)
    assert trace.arguments == "{not json"
    assert trace.result is None


def test_ask_turn_returns_answer_and_traces(fake_kma):
    g = graph.new_chat_graph()
    turn = graph.ask_turn(g, "전주 날씨 알려줘", thread_id="t-turn")
    assert "전주" in turn.answer
    [trace] = turn.tool_traces
    assert trace.arguments == {"location": "전주"}
    assert trace.result["status"] == "ok"

    # 다음 턴(일반 대화)에는 tool 기록이 없다: 지난 턴 것이 섞이지 않는다
    assert graph.ask_turn(g, "고마워", thread_id="t-turn").tool_traces == []
