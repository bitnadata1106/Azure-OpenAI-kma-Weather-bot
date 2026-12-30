"""
Streamlit 화면 테스트 (streamlit.testing.v1.AppTest): 브라우저 없이 app.py를 실행하고 화면 요소를 확인한다.
mock LLM과 가짜 기상청 응답(fake_kma)을 쓴다. conftest의 안전장치가 그대로 적용된다.
"""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import services.openai_service as svc
from tests.conftest import FakeResponse

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.run()
    assert not at.exception
    return at


def _ask(at, text):
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def _chat_tab(at):
    return at.tabs[0]


def _developer_tab(at):
    return at.tabs[1]


def test_first_screen(app):
    assert app.title[0].value == "🌤️ 기상청 날씨 AI Agent"
    assert [t.label for t in app.tabs] == ["💬 채팅", "🛠️ 개발자 화면"]
    assert any("☀️🌧️⛄🌈" in m.value for m in _chat_tab(app).markdown)  # 첫 화면 인사
    assert any("`mock`" in m.value for m in _developer_tab(app).markdown)  # LLM 설정은 개발자 화면에만
    assert not any("`mock`" in m.value for m in _chat_tab(app).markdown)
    assert app.session_state.messages == []


def test_chat_tab_shows_only_answer_and_weather_card(app, fake_kma):
    _ask(app, "전주 날씨 알려줘")
    messages = app.session_state.messages
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert "전주" in messages[1]["content"]

    chat = _chat_tab(app)
    assert len(chat.expander) == 0 and len(chat.json) == 0  # tool, Agent 흐름은 채팅 탭에 없다
    cards = [m.value for m in chat.markdown if "weather-card" in m.value]
    assert len(cards) == 1
    assert "전북특별자치도 전주시" in cards[0] and "2.1℃" in cards[0] and "🧣" in cards[0]  # 2.1℃, 강수 없음


def test_developer_tab_shows_tool_trace_and_state(app, fake_kma):
    _ask(app, "전주 날씨 알려줘")
    dev = _developer_tab(app)
    # 질문마다 접이식 칸: tool 이름, 인자, 결과 status
    assert dev.expander[0].label == "🔧 Agent 흐름: tool 호출 1회"
    assert any("get_weather" in m.value and "ok" in m.value for m in dev.expander[0].markdown)
    assert int(dev.metric[0].value) == 4  # State 항목: user, function_call, function_call_output, message
    assert json.loads(app.json[0].value) == {"location": "전주"}   # LLM(mock)이 만든 인자
    assert json.loads(app.json[1].value)["status"] == "ok"          # tool 결과


def test_conversation_continues_and_ambiguous_follow_up(app, fake_kma):
    _ask(app, "중구 날씨 어때?")
    _ask(app, "부산 중구")
    answers = [m["content"] for m in app.session_state.messages if m["role"] == "assistant"]
    assert "여러 지역" in answers[0]
    assert "부산광역시 중구" in answers[1]  # 같은 thread_id라서 앞 대화(ambiguous)를 이어받았다


def test_example_button_asks_question(app, fake_kma):
    app.sidebar.button[1].click().run()  # [0]은 '새 대화', [1]부터 예시 질문
    assert app.session_state.messages[0]["content"] == "전주 날씨 알려줘"


def test_new_chat_resets_screen_and_thread(app, fake_kma):
    _ask(app, "전주 날씨 알려줘")
    old_thread = app.session_state.thread_id
    app.sidebar.button[0].click().run()
    assert app.session_state.messages == []
    assert app.session_state.thread_id != old_thread


def test_weather_api_error_is_answered_not_crashed(app, fake_kma):
    fake_kma(FakeResponse(status_code=401, text="unauthorized"))
    _ask(app, "전주 날씨 알려줘")
    answer = app.session_state.messages[-1]
    assert not answer.get("error")  # 기상청 오류는 LLM 답변 안에서 안내된다
    assert "HTTP 401" in answer["content"]


def test_llm_error_is_shown_as_error(app, monkeypatch):
    def _fail(*args, **kwargs):
        raise svc.LLMError("auth", "[LLM 오류] 인증에 실패했어요. API 키와 권한을 확인해 주세요. (HTTP 401)")

    monkeypatch.setattr("graph.create_response", _fail)
    _ask(app, "안녕")
    assert app.session_state.messages[-1]["error"] is True
    assert "[LLM 오류]" in app.error[0].value


def test_retry_notice_is_shown_in_status(app, monkeypatch, use_settings, retry_sleeps):
    """LLM이 한 번 503을 내면 상태 칸에 재시도 안내가 뜨고, 재시도가 성공하면 답변이 나온다."""
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://llm.invalid/v1/responses")
    outcomes = [openai.APIStatusError("503", response=httpx2.Response(503, request=request), body=None),
                svc._build_response([svc._text_item("재시도 후 답변")], None)]

    class Client:
        responses = None

        def create(self, **kwargs):
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    client = Client()
    client.responses = client
    use_settings(llm_mode="real", llm_provider="groq", groq_api_key="gsk-test")
    monkeypatch.setattr(svc, "_get_client", lambda: client)

    _ask(app, "안녕")
    assert app.session_state.messages[-1]["content"] == "재시도 후 답변"
    assert retry_sleeps == [1.0]
    status_box = app.get("status")[0]  # st.status 칸
    assert any("LLM 응답이 원활하지 않아 다시 시도하는 중" in m.value for m in status_box.markdown)

