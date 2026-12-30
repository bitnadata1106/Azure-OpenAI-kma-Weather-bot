"""공통 재시도: 지수형 대기(Exponential Backoff) + Retry-After 우선 + 최대 대기 시간 제한.

LLM 호출(services/openai_service.py)과 기상청 호출(tools/weather_tool.py)이 같은 규칙으로 재시도한다.
- 무엇을 재시도할지(classify)는 호출하는 쪽이 정한다. 이 모듈은 '어떻게' 재시도할지만 안다.
- SDK 내장 재시도는 끈다(max_retries=0). 재시도가 두 군데서 겹치면 실제 횟수와 대기 시간을 알기 어렵다.
- 로그에는 오류 '유형'과 상태 코드만 남긴다. 예외 메시지(str(e))에는 키가 든 URL이 들어 있을 수 있다.
"""

import logging
import time
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Callable, Mapping, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# 재시도 사이에 기다리는 시간의 최대값(초). 사용자가 화면 앞에서 기다리고 있으므로 짧게 둔다.
# Retry-After가 이보다 길면 기다리지 않고 바로 실패를 알린다 (한도가 풀릴 때까지 몇 분씩 붙잡지 않는다).
MAX_DELAY_SECONDS = 5.0


@dataclass(frozen=True)
class RetryPolicy:
    name: str                 # 로그와 사용자 안내에 쓸 이름. 예: "LLM", "기상청 API"
    max_retries: int          # 첫 시도 뒤에 몇 번 더 시도할지
    base_delay: float = 1.0   # 첫 재시도 전 대기. 이후 2배씩 늘린다 (1초 → 2초 → 4초 ...)
    max_delay: float = MAX_DELAY_SECONDS


@dataclass(frozen=True)
class RetryDecision:
    retryable: bool
    reason: str                       # 오류 유형. 예: "timeout", "HTTP 503", "resultCode 05"
    retry_after: float | None = None  # 서버가 Retry-After로 알려 준 대기 시간(초)


@dataclass(frozen=True)
class RetryEvent:
    """재시도 직전에 사용자 안내(notifier)로 보내는 정보."""
    name: str
    attempt: int      # 이번이 몇 번째 재시도인지 (1부터)
    max_retries: int
    reason: str
    delay: float


# ---- 사용자 안내 연결점: CLI(main.py)나 Streamlit(app.py)이 등록한다 ----
# 전역 변수가 아니라 ContextVar다. Streamlit은 사용자(세션)마다 다른 스레드에서 스크립트를 돌리므로,
# 전역 변수면 A 사용자의 재시도 안내가 B 사용자 화면에 뜰 수 있다. ContextVar는 실행 흐름(스레드)마다 따로 저장된다.
_notifier: ContextVar[Callable[[RetryEvent], None] | None] = ContextVar("retry_notifier", default=None)


def set_retry_notifier(callback: Callable[[RetryEvent], None] | None) -> None:
    """재시도할 때마다 불릴 함수를 등록한다. 서비스/tool 코드는 화면이 무엇인지 몰라도 된다."""
    _notifier.set(callback)


# 테스트에서 실제로 기다리지 않도록 바꿔 끼울 수 있게 모듈 변수로 둔다
_sleep = time.sleep


def call_with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy,
    classify: Callable[[Exception], RetryDecision],
) -> T:
    """fn()을 실행하고, classify가 '일시적 오류'라고 판단한 예외만 정책대로 다시 시도한다.

    재시도하지 않는 오류나 마지막 시도의 오류는 원래 예외를 그대로 올린다.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:
            decision = classify(e)
            if not decision.retryable:
                logger.warning("[RETRY] %s: %s → 재시도 대상 아님", policy.name, decision.reason)
                raise
            if attempt >= policy.max_retries:
                logger.warning("[RETRY] %s: %s → 재시도 %d회 모두 실패", policy.name, decision.reason,
                               policy.max_retries)
                raise
            delay = backoff_delay(policy, attempt, decision.retry_after)
            if delay is None:
                logger.warning("[RETRY] %s: %s → Retry-After %.0f초가 최대 대기 %.0f초보다 길어 재시도하지 않음",
                               policy.name, decision.reason, decision.retry_after, policy.max_delay)
                raise

            attempt += 1
            logger.warning("[RETRY] %s: %s → %.1f초 후 재시도 (%d/%d)",
                           policy.name, decision.reason, delay, attempt, policy.max_retries)
            if notify := _notifier.get():
                notify(RetryEvent(policy.name, attempt, policy.max_retries, decision.reason, delay))
            _sleep(delay)


def backoff_delay(policy: RetryPolicy, attempt: int, retry_after: float | None) -> float | None:
    """이번 재시도 전에 기다릴 시간(초). None이면 기다릴 수 없으니 재시도하지 않는다.

    - Retry-After가 있으면 그 값을 우선한다. 서버가 '언제 다시 오라'고 알려 준 것이기 때문이다.
      단, 최대 대기 시간보다 길면 None.
    - 없으면 지수형 대기: base_delay × 2^attempt, 최대 대기 시간에서 자른다.
    """
    if retry_after is not None:
        return max(retry_after, 0.0) if retry_after <= policy.max_delay else None
    return min(policy.base_delay * (2 ** attempt), policy.max_delay)


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """응답 헤더에서 대기 시간(초)을 읽는다.

    - retry-after-ms: 밀리초 (OpenAI 계열이 보내는 비표준 헤더)
    - Retry-After: 초(숫자) 또는 HTTP 날짜 형식
    """
    if not headers:
        return None
    headers = {k.lower(): v for k, v in headers.items()}  # 헤더 이름은 대소문자를 가리지 않는다
    if (ms := headers.get("retry-after-ms")) is not None:
        try:
            return float(ms) / 1000
        except ValueError:
            pass
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return max(parsedate_to_datetime(value).timestamp() - time.time(), 0.0)
    except (TypeError, ValueError):
        return None
