"""환경변수를 한 곳에서 읽어 Settings 객체로 제공한다.

기존 코드는 함수마다 os.getenv()를 호출했다.
설정을 여기로 모으면 다음과 같은 장점이 있다.
- 어떤 환경변수가 필요한지 이 파일만 보면 알 수 있다.
- 잘못된 값(예: LLM_MODE=fake)을 시작 시점에 바로 잡을 수 있다.
- 테스트에서 Settings(...)를 직접 만들어 넘기면 .env 없이도 테스트할 수 있다.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# .env를 os.environ으로 불러온다. 이미 설정된 OS 환경변수가 있으면 그 값이 우선한다.
load_dotenv()

VALID_LLM_MODES = ("mock", "real")


@dataclass(frozen=True)  # frozen: 실행 도중 설정이 바뀌지 않도록 막는다
class Settings:
    # LLM
    llm_mode: str = "mock"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None

    # 기상청
    weather_api_key: str | None = None
    weather_api_url: str | None = None

    # 디버그 로그 (노드 진입, tool 인자/결과 출력)
    debug: bool = False

    def __post_init__(self):
        if self.llm_mode not in VALID_LLM_MODES:
            raise ValueError(
                f"LLM_MODE는 {VALID_LLM_MODES} 중 하나여야 합니다. 현재 값: {self.llm_mode!r}"
            )
        # real 모드는 키가 없으면 어차피 호출할 때 실패한다. 그 전에 시작 시점에서 바로 알려준다.
        if self.llm_mode == "real" and not self.openai_api_key:
            raise ValueError("LLM_MODE=real 이면 OPENAI_API_KEY가 필요합니다.")


def _empty_to_none(value: str | None) -> str | None:
    """.env에 'KEY='처럼 값을 비워두면 빈 문자열이 되므로, None으로 바꿔 '미설정'으로 통일한다."""
    return value or None


def load_settings() -> Settings:
    return Settings(
        llm_mode=os.getenv("LLM_MODE", "mock").strip().lower(),
        openai_api_key=_empty_to_none(os.getenv("OPENAI_API_KEY")),
        openai_model=os.getenv("OPENAI_MODEL") or "gpt-4o-mini",
        openai_base_url=_empty_to_none(os.getenv("OPENAI_BASE_URL")),
        weather_api_key=_empty_to_none(os.getenv("WEATHER_API_KEY")),
        weather_api_url=_empty_to_none(os.getenv("GET_KOREA_WEATHER")),
        debug=os.getenv("DEBUG", "").lower() in ("1", "true", "yes"),
    )


# 다른 모듈은 `from config.settings import settings`로 가져다 쓴다.
settings = load_settings()


def setup_logging() -> None:
    """진입점(main.py, app.py)에서 한 번 호출한다. DEBUG=1이면 노드/엣지/tool 흐름 로그를 출력한다."""
    import logging

    logging.basicConfig(
        level=logging.DEBUG if settings.debug else logging.WARNING,
        format="%(levelname)s %(name)s | %(message)s",
    )
    # 라이브러리 내부 로그(HTTP 요청 등)는 우리 흐름을 따라가는 데 방해되므로 줄인다
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
