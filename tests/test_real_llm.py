"""
실제 LLM + 실제 기상청으로 그래프 전체를 돌리는 통합 테스트.

    LLM_MODE=real LLM_PROVIDER=groq .venv/bin/pytest -m real -s

- 기본 pytest 실행에서는 빠진다 (pytest.ini의 -m "not real"). 무료 한도를 쓰기 때문이다.
- 실제 모델은 답변 문장이 매번 달라서, 문장이 아니라 구조를 확인한다:
  State에 쌓인 항목 종류와 순서, tool 인자, tool 결과의 status.
- LLM 호출 수: 약 7회 (날씨 2 + 되묻기 4 + 일반 대화 1).
"""

import json

import pytest

import graph
from config.settings import settings

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(
        settings.llm_mode != "real" or not settings.llm_api_key,
        reason="LLM_MODE=real과 선택한 제공자의 키가 있어야 실행한다",
    ),
]


@pytest.fixture
def chat(monkeypatch):
    """그래프를 만들고, LLM 호출 횟수와 토큰 사용량을 기록한다 (-s로 실행하면 출력된다)."""
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    original = graph.create_response

    def counting(items, **kwargs):
        response = original(items, **kwargs)
        usage["calls"] += 1
        if response.usage:
            usage["input_tokens"] += response.usage.input_tokens
            usage["output_tokens"] += response.usage.output_tokens
        return response

    monkeypatch.setattr(graph, "create_response", counting)
    yield graph.new_chat_graph()
    print(f"\n  [{settings.llm_provider}] LLM 호출 {usage['calls']}회, "
          f"토큰 in/out = {usage['input_tokens']}/{usage['output_tokens']}")


def state_items(g, thread_id):
    return g.get_state({"configurable": {"thread_id": thread_id}}).values["items"]


def tool_calls(items):
    return [i for i in items if i.get("type") == "function_call"]


def tool_results(items):
    return [json.loads(i["output"]) for i in items if i.get("type") == "function_call_output"]


def test_weather_question(chat):
    answer = graph.ask(chat, "전주 날씨 알려줘", thread_id="weather")
    items = state_items(chat, "weather")

    (call,) = tool_calls(items)
    assert call["name"] == "get_weather"
    assert "전주" in json.loads(call["arguments"])["location"]

    (result,) = tool_results(items)
    assert result["status"] == "ok"
    assert result["location"] == "전북특별자치도 전주시"

    assert items[0]["role"] == "user"
    assert items[-1]["type"] == "message"  # 최종 답변으로 끝난다
    assert answer.strip()


def test_ambiguous_then_follow_up(chat):
    graph.ask(chat, "중구 날씨 알려줘", thread_id="ambiguous")
    first = tool_results(state_items(chat, "ambiguous"))
    assert first[0]["status"] == "ambiguous"  # 여러 중구 → tool이 후보를 돌려준다

    graph.ask(chat, "부산 중구", thread_id="ambiguous")  # LLM이 앞 대화를 보고 다시 tool을 부른다
    results = tool_results(state_items(chat, "ambiguous"))
    assert results[-1]["status"] == "ok"
    assert results[-1]["location"] == "부산광역시 중구"


def test_plain_chat_does_not_call_tool(chat):
    answer = graph.ask(chat, "안녕? 너는 무엇을 도와줄 수 있어?", thread_id="plain")
    assert tool_calls(state_items(chat, "plain")) == []
    assert answer.strip()
