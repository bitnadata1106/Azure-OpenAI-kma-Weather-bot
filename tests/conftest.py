"""
pytest 공통 설정.

안전장치 세 가지 (모든 테스트에 자동 적용):
1. 설정을 테스트용 mock 설정으로 바꾼다. .env에 LLM_MODE=real이나 실제 키가 있어도 테스트는 쓰지 않는다.
2. requests.get을 막는다. 테스트가 fake_kma로 가짜 응답을 넣었을 때만 응답이 돌아온다.
3. 재시도 대기(sleep)를 실제로 하지 않고, 기다리려던 시간만 기록한다 (retry_sleeps fixture).

단, @pytest.mark.real 테스트(tests/test_real_llm.py)는 실제 LLM과 기상청을 부르는 것이 목적이라 둘 다 끈다.
"""

import json
from dataclasses import replace

import pytest
import requests

import common.retry as retry
import services.openai_service as openai_service
import tools.weather_tool as weather_tool
from config.settings import Settings

FAKE_WEATHER_KEY = "FAKEKEY_FOR_TESTS_0123456789"

TEST_SETTINGS = Settings(
    llm_mode="mock",
    llm_provider=None,
    llm_model="test-model",
    weather_api_key=FAKE_WEATHER_KEY,
    weather_api_url="https://example.invalid/getUltraSrtNcst",
)

# 각 모듈은 `from config.settings import settings`로 settings를 가져간다.
# 그래서 config.settings만 바꾸면 안 되고, 가져간 모듈마다 바꿔야 한다.
MODULES_USING_SETTINGS = (openai_service, weather_tool)


def _is_real_test(request) -> bool:
    return request.node.get_closest_marker("real") is not None


@pytest.fixture(autouse=True)
def test_settings(request, monkeypatch):
    if _is_real_test(request):
        return None  # 실제 .env 설정을 그대로 쓴다
    for module in MODULES_USING_SETTINGS:
        monkeypatch.setattr(module, "settings", TEST_SETTINGS)
    return TEST_SETTINGS


@pytest.fixture
def use_settings(monkeypatch):
    """테스트 안에서 설정 일부를 바꿀 때 쓴다. 예: use_settings(weather_api_key=None)"""

    def _use(**overrides) -> Settings:
        new = replace(TEST_SETTINGS, **overrides)
        for module in MODULES_USING_SETTINGS:
            monkeypatch.setattr(module, "settings", new)
        return new

    return _use


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    if _is_real_test(request):
        return  # 실제 네트워크 호출을 허용한다

    def _blocked(*args, **kwargs):
        raise AssertionError("테스트에서 실제 네트워크 호출이 일어났습니다. fake_kma fixture를 쓰세요.")

    monkeypatch.setattr(requests, "get", _blocked)


@pytest.fixture(autouse=True)
def retry_sleeps(monkeypatch):
    """재시도 사이 대기 시간을 기록만 한다. 예: 기상청 2회 재시도 → [1.0, 2.0]"""
    sleeps: list[float] = []
    monkeypatch.setattr(retry, "_sleep", sleeps.append)
    token = retry._notifier.set(None)  # 앞 테스트가 등록한 안내 함수가 남지 않게 한다
    yield sleeps
    retry._notifier.reset(token)


class FakeResponse:
    """requests.Response 대신 쓰는 최소한의 가짜 응답."""

    def __init__(self, status_code=200, body=None, text=None, headers=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 400
        self.headers = headers or {}
        self._body = body
        self.text = text if text is not None else json.dumps(body or {}, ensure_ascii=False)

    def json(self):
        if self._body is None:
            # 실제 requests처럼 JSON이 아니면 JSONDecodeError를 던진다 (RequestException의 하위 클래스)
            raise requests.exceptions.JSONDecodeError("Expecting value", self.text, 0)
        return self._body


def kma_body(result_code="00", items=None):
    """기상청 초단기실황 응답 형식."""
    if items is None:
        items = [
            {"category": "T1H", "obsrValue": "2.1"},
            {"category": "REH", "obsrValue": "55"},
            {"category": "PTY", "obsrValue": "0"},
            {"category": "RN1", "obsrValue": "0"},
            {"category": "WSD", "obsrValue": "1.8"},
        ]
    return {
        "response": {
            "header": {"resultCode": result_code, "resultMsg": "NORMAL_SERVICE" if result_code == "00" else "ERROR"},
            "body": {"items": {"item": items}},
        }
    }


@pytest.fixture
def fake_kma(monkeypatch):
    """
    기상청 응답을 가짜로 바꾼다. 반환된 함수로 응답(또는 던질 예외)을 정한다.
    여러 개를 넘기면 호출 순서대로 하나씩 돌려주고, 마지막 것은 계속 반복한다 (재시도 테스트용).
    호출 기록(calls)으로 어떤 파라미터로 요청했는지도 확인할 수 있다.
    """
    state = {"responses": [FakeResponse(body=kma_body())], "calls": []}

    def _get(url, params=None, timeout=None):
        state["calls"].append({"url": url, "params": params, "timeout": timeout})
        queue = state["responses"]
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(requests, "get", _get)

    def _set(*responses):
        state["responses"] = list(responses)

    _set.calls = state["calls"]
    return _set
