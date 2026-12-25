"""
OpenAI SDK 계층 테스트: mock 응답 형식, function_call 생성, real 호출 인자 (실제 API는 부르지 않는다).
"""

import json

import pytest
from openai.types.responses import Response, ResponseFunctionToolCall

import services.openai_service as svc
from tools import TOOL_SCHEMAS


def _user(text):
    return {"role": "user", "content": text}


def _tool_output(call_id, result: dict):
    return {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result, ensure_ascii=False)}


# ---- mock 응답은 실제 SDK 타입이다 ----
def test_mock_returns_sdk_response():
    response = svc.create_response([_user("안녕?")])
    assert isinstance(response, Response)  # model_validate를 통과했다 = 실제 응답과 같은 구조
    assert response.output_text == "[mock] '안녕?'에 대한 답변입니다."
    assert response.output[0].type == "message"


@pytest.mark.parametrize(
    "text, expected_location",
    [
        ("오늘 전주의 날씨 알려줘", "전주"),   # 군더더기 단어('오늘')와 조사('의') 제거
        ("부산 중구 날씨 어때?", "부산 중구"),
        ("서귀포 성산읍 날씨", "서귀포 성산읍"),
    ],
)
def test_mock_requests_function_call(text, expected_location):
    response = svc.create_response([_user(text)], tools=TOOL_SCHEMAS)
    call = response.output[0]
    assert isinstance(call, ResponseFunctionToolCall)
    assert call.name == "get_weather"
    assert isinstance(call.arguments, str)  # 실제 API처럼 dict가 아니라 JSON 문자열
    assert json.loads(call.arguments) == {"location": expected_location}
    assert call.call_id
    assert response.output_text == ""  # tool 요청 응답에는 텍스트가 없다


def test_mock_without_tools_does_not_call_function():
    response = svc.create_response([_user("서울 날씨")])  # tools를 안 주면 tool을 요청할 수 없다
    assert response.output[0].type == "message"


def test_mock_asks_location_when_missing():
    response = svc.create_response([_user("날씨 알려줘")], tools=TOOL_SCHEMAS)
    assert "어느 지역" in response.output_text


def test_mock_answers_from_tool_output():
    items = [
        _user("서울 날씨"),
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"location": "서울"}'},
        _tool_output("call_1", {
            "status": "ok", "location": "서울특별시", "observed_at": "20261225 1300",
            "temperature_c": "-3", "humidity_pct": "40", "precipitation_type": "강수 없음",
            "rain_1h_mm": "0", "wind_speed_ms": "2.0",
        }),
    ]
    text = svc.create_response(items, tools=TOOL_SCHEMAS).output_text
    assert "서울특별시" in text and "-3℃" in text


def test_mock_follow_up_after_ambiguous():
    # tool이 ambiguous를 돌려준 뒤, 사용자가 '부산 중구'라고만 답해도 다시 tool을 요청한다
    items = [
        _user("중구 날씨"),
        {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"location": "중구"}'},
        _tool_output("call_1", {"status": "ambiguous", "query": "중구", "candidates": ["부산광역시 중구"]}),
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "어느 중구?"}]},
        _user("부산 중구"),
    ]
    call = svc.create_response(items, tools=TOOL_SCHEMAS).output[0]
    assert json.loads(call.arguments) == {"location": "부산 중구"}


# ---- 응답 → 다음 호출의 input 항목 ----
def test_to_input_items_keeps_every_output_item():
    response = svc.create_response([_user("전주 날씨")], tools=TOOL_SCHEMAS)
    items = svc.to_input_items(response)
    assert len(items) == len(response.output)
    assert items[0]["type"] == "function_call"
    assert set(items[0]) >= {"call_id", "name", "arguments"}
    assert all(v is not None for v in items[0].values())  # None 필드는 보내지 않는다


# ---- real 모드: 실제 API 대신 가짜 client로 보낼 인자만 확인 ----
class FakeClient:
    def __init__(self):
        self.kwargs = None
        self.responses = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        return svc._build_response([svc._text_item("ok")], kwargs.get("tools"))


@pytest.fixture
def fake_client(monkeypatch, use_settings):
    use_settings(llm_mode="real", openai_api_key="sk-test")
    client = FakeClient()
    monkeypatch.setattr(svc, "_get_client", lambda: client)
    return client


def test_real_sends_full_state_with_store_false(fake_client):
    items = [_user("서울 날씨")]
    svc.create_response(items, tools=TOOL_SCHEMAS, instructions="system prompt")
    kwargs = fake_client.kwargs
    assert kwargs["input"] == items
    assert kwargs["store"] is False  # 상태는 LangGraph State가 관리한다
    assert kwargs["tools"] == TOOL_SCHEMAS
    assert kwargs["instructions"] == "system prompt"
    assert kwargs["model"] == "test-model"


def test_real_omits_empty_optional_args(fake_client):
    svc.create_response([_user("안녕")])
    assert "tools" not in fake_client.kwargs
    assert "instructions" not in fake_client.kwargs
