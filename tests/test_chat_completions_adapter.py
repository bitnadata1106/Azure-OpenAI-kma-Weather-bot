"""
Gemini용 어댑터 테스트: Responses 형식 ↔ Chat Completions 형식 변환.
"""

import json

import pytest
from openai.types.chat import ChatCompletion

import graph
import services.openai_service as svc
from services.chat_completions_adapter import to_chat_messages, to_chat_tools, to_output_items, to_usage
from tools import TOOL_SCHEMAS


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id, location):
    return {"type": "function_call", "call_id": call_id, "name": "get_weather",
            "arguments": json.dumps({"location": location}, ensure_ascii=False)}


def output(call_id, result="{}"):
    return {"type": "function_call_output", "call_id": call_id, "output": result}


def completion(content=None, tool_calls=None, usage=None):
    data = {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "gemini-test",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
    }
    if usage:
        data["usage"] = usage
    return ChatCompletion.model_validate(data)


# ---- 보낼 때: Responses → Chat ----
def test_messages_conversion():
    items = [
        user("중구 날씨"),
        call("c1", "중구"), output("c1", '{"status": "ambiguous"}'),
        assistant("어느 중구인가요?"),
        {"role": "user", "content": [{"type": "input_text", "text": "부산 중구"}]},  # 파트 리스트 형식
        {"type": "reasoning", "id": "rs_1", "summary": []},                         # Chat에 없는 항목
    ]
    assert to_chat_messages(items, instructions="sys") == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "중구 날씨"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location": "중구"}'}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"status": "ambiguous"}'},
        {"role": "assistant", "content": "어느 중구인가요?"},
        {"role": "user", "content": "부산 중구"},
    ]


def test_consecutive_function_calls_grouped():
    items = [user("서울이랑 부산"), call("a", "서울"), call("b", "부산"), output("a"), output("b")]
    messages = to_chat_messages(items)
    assistant_msgs = [m for m in messages if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1  # 연속된 요청은 assistant 메시지 하나로 묶인다
    assert [tc["id"] for tc in assistant_msgs[0]["tool_calls"]] == ["a", "b"]
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["a", "b"]


def test_tools_conversion():
    (tool,) = to_chat_tools(TOOL_SCHEMAS)
    assert tool["type"] == "function"
    assert tool["function"]["name"] == "get_weather"
    assert tool["function"]["parameters"] == TOOL_SCHEMAS[0]["parameters"]
    assert "strict" not in tool["function"]
    assert to_chat_tools(None) is None and to_chat_tools([]) is None


# ---- 받을 때: Chat → Responses ----
def test_output_items_from_tool_calls():
    items = to_output_items(completion(tool_calls=[
        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"location": "전주"}'}},
    ]))
    assert [i["type"] for i in items] == ["function_call"]
    assert items[0]["call_id"] == "call_1"
    assert items[0]["arguments"] == '{"location": "전주"}'


def test_output_items_from_text():
    items = to_output_items(completion(content="맑아요"))
    assert items[0]["type"] == "message"
    assert items[0]["content"][0]["text"] == "맑아요"


def test_missing_tool_call_id_is_generated():
    items = to_output_items(completion(tool_calls=[
        {"id": "", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
    ]))
    assert items[0]["call_id"]  # 빈 id면 새로 만들어 짝짓기를 유지한다


def test_round_trip_keeps_call_id_pair():
    # Chat 응답 → Responses 항목(State) → 다시 Chat 메시지로 보낼 때 같은 id로 짝이 맞아야 한다
    (fc,) = to_output_items(completion(tool_calls=[
        {"id": "call_rt", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
    ]))
    messages = to_chat_messages([user("q"), fc, output(fc["call_id"])])
    assert messages[1]["tool_calls"][0]["id"] == messages[2]["tool_call_id"] == "call_rt"


# ---- 그래프 전체를 Gemini 경로로 (가짜 Chat client) ----
class ScriptedChatClient:
    """호출 순서대로 미리 정한 ChatCompletion을 돌려준다."""

    def __init__(self, completions):
        self.completions_queue = list(completions)
        self.sent = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.sent.append(kwargs)
        return self.completions_queue.pop(0)


def test_graph_runs_on_gemini_path(monkeypatch, use_settings, fake_kma):
    use_settings(llm_mode="real", llm_provider="gemini", gemini_api_key="gm-test")
    client = ScriptedChatClient([
        completion(tool_calls=[{"id": "call_g", "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"location": "전주"}'}}]),
        completion(content="전주는 2.1℃예요."),
    ])
    monkeypatch.setattr(svc, "_get_client", lambda: client)

    chat = graph.new_chat_graph()
    answer = graph.ask(chat, "전주 날씨 알려줘", thread_id="g")
    assert answer == "전주는 2.1℃예요."

    # State 순서는 mock/Responses 경로와 같다
    state = chat.get_state({"configurable": {"thread_id": "g"}}).values["items"]
    assert [i.get("type", "user") for i in state] == ["user", "function_call", "function_call_output", "message"]

    # 두 번째 요청에는 tool 결과가 role="tool"로 같은 id에 짝지어 들어간다
    second = client.sent[1]["messages"]
    tool_msg = next(m for m in second if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_g"
    assert json.loads(tool_msg["content"])["location"] == "전북특별자치도 전주시"


# ---- 토큰 사용량: Chat(prompt/completion) → Responses(input/output) ----
def test_usage_conversion_with_details():
    usage = to_usage(completion(content="hi", usage={
        "prompt_tokens": 12, "completion_tokens": 30, "total_tokens": 42,
        "prompt_tokens_details": {"cached_tokens": 2},
        "completion_tokens_details": {"reasoning_tokens": 25},  # Gemini 생각 토큰
    }))
    assert usage == {
        "input_tokens": 12, "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 0},
        "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 25},
        "total_tokens": 42,
    }


def test_usage_conversion_without_details_fills_zero():
    usage = to_usage(completion(content="hi", usage={"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}))
    assert usage["input_tokens_details"] == {"cached_tokens": 0, "cache_write_tokens": 0}
    assert usage["output_tokens_details"] == {"reasoning_tokens": 0}


def test_usage_missing_is_none():
    assert to_usage(completion(content="hi")) is None


def test_gemini_response_carries_usage(monkeypatch, use_settings):
    """service를 거친 최종 Response에도 usage가 들어간다 (전에는 항상 None이었다)."""
    use_settings(llm_mode="real", llm_provider="gemini", gemini_api_key="gm-test")
    reply = completion(content="맑아요", usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14})
    monkeypatch.setattr(svc, "_get_client", lambda: ScriptedChatClient([reply]))
    response = svc.create_response([user("서울 날씨")])
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 4
    assert response.usage.total_tokens == 14
