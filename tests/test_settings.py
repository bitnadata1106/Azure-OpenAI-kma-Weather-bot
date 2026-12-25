"""
설정 검증 테스트: real 모드는 시작 시점에 제공자와 키를 확인한다.
"""

import pytest

from config.settings import Settings, load_settings


def test_mock_needs_no_provider_or_key():
    s = Settings(llm_mode="mock")
    assert s.llm_provider is None and s.llm_api_key is None


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(llm_mode="fake"), "LLM_MODE는"),
        (dict(llm_mode="real"), "LLM_PROVIDER를"),                                # 제공자 없음
        (dict(llm_mode="real", llm_provider="claude"), "LLM_PROVIDER를"),         # 목록에 없는 제공자
        (dict(llm_mode="real", llm_provider="groq"), "GROQ_API_KEY가 필요"),      # 키 없음
        (dict(llm_mode="real", llm_provider="groq", openai_api_key="sk"), "GROQ_API_KEY가 필요"),  # 다른 제공자 키만 있음
        (dict(llm_mode="real", llm_provider="gemini"), "GEMINI_API_KEY가 필요"),
    ],
)
def test_invalid_settings_fail_fast(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Settings(**kwargs)


@pytest.mark.parametrize(
    "provider, expected",
    [("openai", "sk"), ("groq", "gsk"), ("gemini", "gm")],
)
def test_llm_api_key_follows_provider(provider, expected):
    s = Settings(llm_mode="real", llm_provider=provider,
                 openai_api_key="sk", groq_api_key="gsk", gemini_api_key="gm")
    assert s.llm_api_key == expected


def test_load_settings_from_env(monkeypatch):
    env = {
        "LLM_MODE": " REAL ", "LLM_PROVIDER": "Groq", "GROQ_API_KEY": "gsk",
        "LLM_MODEL": "", "OPENAI_BASE_URL": "", "DEBUG": "1",
    }
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    s = load_settings()
    assert (s.llm_mode, s.llm_provider) == ("real", "groq")  # 공백과 대소문자 정리
    assert s.llm_model is None and s.openai_base_url is None  # 'KEY=' 빈 값 → None
    assert s.debug is True
