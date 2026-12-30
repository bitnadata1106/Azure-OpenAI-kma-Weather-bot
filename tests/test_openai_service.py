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
class FakeResponsesClient:
    """client.responses.create(**kwargs)를 가로채 받은 인자를 기록한다."""

    def __init__(self):
        self.kwargs = None
        self.responses = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        return svc._build_response([svc._text_item("ok")], kwargs.get("tools"))


@pytest.fixture
def real_client(monkeypatch, use_settings):
    """제공자를 정하고 가짜 client를 끼운다. 예: real_client("groq")"""

    def _use(provider, **overrides):
        keys = {"openai_api_key": "sk-test", "groq_api_key": "gsk-test", "gemini_api_key": "gm-test"}
        use_settings(llm_mode="real", llm_provider=provider, **{**keys, **overrides})
        client = FakeResponsesClient()
        monkeypatch.setattr(svc, "_get_client", lambda: client)
        return client

    return _use


def test_openai_sends_full_state_with_store_false(real_client):
    client = real_client("openai")
    items = [_user("서울 날씨")]
    svc.create_response(items, tools=TOOL_SCHEMAS, instructions="system prompt")
    kwargs = client.kwargs
    assert kwargs["input"] == items
    assert kwargs["store"] is False  # 상태는 LangGraph State가 관리한다
    assert kwargs["tools"] == TOOL_SCHEMAS
    assert kwargs["instructions"] == "system prompt"
    assert kwargs["model"] == "test-model"  # LLM_MODEL이 있으면 그 모델


def test_groq_does_not_send_store(real_client):
    client = real_client("groq")
    svc.create_response([_user("서울 날씨")], tools=TOOL_SCHEMAS)
    assert "store" not in client.kwargs  # Groq는 store 인자를 지원하지 않는다
    assert client.kwargs["tools"] == TOOL_SCHEMAS  # Responses 형식 그대로


def test_real_omits_empty_optional_args(real_client):
    client = real_client("openai")
    svc.create_response([_user("안녕")])
    assert "tools" not in client.kwargs
    assert "instructions" not in client.kwargs


@pytest.mark.parametrize(
    "provider, expected_base_url, expected_key, expected_model",
    [
        ("openai", None, "sk-test", "gpt-4o-mini"),
        ("groq", "https://api.groq.com/openai/v1", "gsk-test", "openai/gpt-oss-20b"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "gm-test", "gemini-flash-latest"),
    ],
)
def test_provider_presets(real_client, provider, expected_base_url, expected_key, expected_model):
    real_client(provider, llm_model=None)  # LLM_MODEL이 없으면 제공자 기본 모델
    assert svc._client_config() == (expected_key, expected_base_url)
    assert svc._model_name() == expected_model


def test_base_url_override(real_client):
    real_client("groq", openai_base_url="http://localhost:8000/v1")
    assert svc._client_config()[1] == "http://localhost:8000/v1"


# ---- gemini: Chat Completions로 보내고 Responses 형식으로 받는다 ----
class FakeChatClient:
    """client.chat.completions.create(**kwargs)를 가로챈다. 돌려줄 ChatCompletion을 미리 정한다."""

    def __init__(self, completion):
        self.kwargs = None
        self.completion = completion
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.completion


def chat_completion(content=None, tool_calls=None):
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate({
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "gemini-test",
        "choices": [{
            "index": 0, "finish_reason": "tool_calls" if tool_calls else "stop",
            "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
        }],
    })


@pytest.fixture
def gemini_client(monkeypatch, use_settings):
    def _use(completion):
        use_settings(llm_mode="real", llm_provider="gemini", gemini_api_key="gm-test")
        client = FakeChatClient(completion)
        monkeypatch.setattr(svc, "_get_client", lambda: client)
        return client

    return _use


def test_gemini_converts_request_and_response(gemini_client):
    client = gemini_client(chat_completion(tool_calls=[{
        "id": "call_g1", "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location": "전주"}'},
    }]))
    response = svc.create_response([_user("전주 날씨")], tools=TOOL_SCHEMAS, instructions="system prompt")

    # 보낸 것: Chat Completions 형식
    assert client.kwargs["messages"][0] == {"role": "system", "content": "system prompt"}
    assert client.kwargs["messages"][1] == {"role": "user", "content": "전주 날씨"}
    assert client.kwargs["tools"][0]["function"]["name"] == "get_weather"
    assert "input" not in client.kwargs and "store" not in client.kwargs

    # 받은 것: Responses 형식 (그래프는 Gemini인지 모른다)
    assert isinstance(response, Response)
    call = response.output[0]
    assert isinstance(call, ResponseFunctionToolCall)
    assert call.call_id == "call_g1"
    assert json.loads(call.arguments) == {"location": "전주"}
    assert response.model == "gemini-test"


def test_gemini_text_answer(gemini_client):
    gemini_client(chat_completion(content="서울은 맑아요."))
    response = svc.create_response([_user("서울 날씨")], tools=TOOL_SCHEMAS)
    assert response.output_text == "서울은 맑아요."


def test_client_has_timeout_and_retries(monkeypatch, use_settings):
    use_settings(llm_mode="real", llm_provider="groq", groq_api_key="gsk-test")
    svc._get_client.cache_clear()  # lru_cache로 만들어 둔 client가 있으면 지운다
    try:
        client = svc._get_client()
        assert client.timeout == 15
        assert client.max_retries == 0  # SDK 재시도는 끄고 common.retry로 직접 재시도한다
        assert str(client.base_url).startswith("https://api.groq.com/openai/v1")
    finally:
        svc._get_client.cache_clear()  # 다른 테스트에 테스트용 client가 남지 않게 한다


# ---- 재시도 정책: timeout/연결/408/429/5xx/일시적 빈 응답만 1회, 최종 실패는 LLMError ----
import httpx2  # noqa: E402  (openai SDK가 쓰는 HTTP 라이브러리. 오류 객체를 만들 때만 쓴다)
import openai  # noqa: E402

_REQUEST = httpx2.Request("POST", "https://llm.invalid/v1/responses")


def _status_error(code, headers=None):
    response = httpx2.Response(code, headers=headers or {}, request=_REQUEST)
    return openai.APIStatusError(f"HTTP {code}", response=response, body=None)


def _ok():
    return svc._build_response([svc._text_item("ok")], None)


def _empty(status="completed", incomplete_reason=None):
    response = svc._build_response([], None)
    update = {"status": status}
    if incomplete_reason:
        update["incomplete_details"] = {"reason": incomplete_reason}
    return response.model_copy(update=update)


class ScriptedClient:
    """responses.create가 outcomes를 순서대로 돌려주거나(Response) 던진다(예외)."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.responses = self

    def create(self, **kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def scripted(monkeypatch, use_settings):
    def _use(*outcomes):
        use_settings(llm_mode="real", llm_provider="groq", groq_api_key="gsk-test")
        client = ScriptedClient(*outcomes)
        monkeypatch.setattr(svc, "_get_client", lambda: client)
        return client

    return _use


@pytest.mark.parametrize(
    "transient",
    [
        openai.APITimeoutError(request=_REQUEST),
        openai.APIConnectionError(request=_REQUEST),
        _status_error(408), _status_error(429), _status_error(500),
        _status_error(502), _status_error(503), _status_error(504),
    ],
)
def test_llm_transient_error_retried_once(scripted, retry_sleeps, transient):
    client = scripted(transient, _ok())
    assert svc.create_response([_user("안녕")]).output_text == "ok"
    assert client.calls == 2
    assert retry_sleeps == [1.0]


def test_llm_gives_up_after_one_retry(scripted, retry_sleeps):
    client = scripted(_status_error(503), _status_error(503))
    with pytest.raises(svc.LLMError) as exc:
        svc.create_response([_user("안녕")])
    assert client.calls == 2
    assert exc.value.kind == "unavailable"


@pytest.mark.parametrize(
    "code, kind",
    [(400, "bad_request"), (401, "auth"), (403, "auth"), (404, "not_found"), (422, "bad_request")],
)
def test_llm_permanent_error_not_retried(scripted, retry_sleeps, code, kind):
    client = scripted(_status_error(code))
    with pytest.raises(svc.LLMError) as exc:
        svc.create_response([_user("안녕")])
    assert client.calls == 1
    assert retry_sleeps == []
    assert exc.value.kind == kind
    assert f"HTTP {code}" in str(exc.value)


def test_llm_429_uses_retry_after(scripted, retry_sleeps):
    scripted(_status_error(429, {"retry-after": "2"}), _ok())
    svc.create_response([_user("안녕")])
    assert retry_sleeps == [2.0]


def test_llm_429_with_long_retry_after_fails_fast(scripted, retry_sleeps):
    client = scripted(_status_error(429, {"retry-after": "30"}), _ok())
    with pytest.raises(svc.LLMError) as exc:
        svc.create_response([_user("안녕")])
    assert client.calls == 1  # 30초는 최대 대기 5초보다 길다 → 기다리지 않고 안내한다
    assert exc.value.kind == "rate_limit"


def test_llm_empty_completed_response_retried_once(scripted, retry_sleeps):
    client = scripted(_empty(), _ok())
    assert svc.create_response([_user("안녕")]).output_text == "ok"
    assert client.calls == 2


def test_llm_incomplete_empty_response_not_retried(scripted, retry_sleeps):
    client = scripted(_empty("incomplete", "max_output_tokens"), _ok())
    with pytest.raises(svc.LLMError) as exc:
        svc.create_response([_user("안녕")])
    assert client.calls == 1
    assert exc.value.kind == "empty"


def test_llm_function_call_without_text_is_not_empty(scripted, retry_sleeps):
    call = svc._build_response([svc._function_call_item("get_weather", {"location": "서울"})], TOOL_SCHEMAS)
    client = scripted(call)
    assert svc.create_response([_user("서울 날씨")], tools=TOOL_SCHEMAS).output[0].type == "function_call"
    assert client.calls == 1


def test_llm_error_message_has_no_api_key(scripted):
    scripted(_status_error(401))
    with pytest.raises(svc.LLMError) as exc:
        svc.create_response([_user("안녕")])
    assert "gsk-test" not in str(exc.value)
