"""
공통 재시도(common/retry.py) 테스트: 지수형 대기, Retry-After 우선, 최대 대기 제한, 사용자 안내.
"""

import pytest

import common.retry as retry
from common.retry import RetryDecision, RetryPolicy, backoff_delay, call_with_retry, parse_retry_after

POLICY = RetryPolicy(name="테스트", max_retries=2)


class Transient(Exception):
    pass


class Permanent(Exception):
    pass


def _classify(e):
    retry_after = getattr(e, "retry_after", None)
    return RetryDecision(isinstance(e, Transient), type(e).__name__, retry_after)


def _flaky(*outcomes):
    """outcomes를 순서대로 돌려주거나(값) 던진다(예외). 호출 횟수는 calls에 남는다."""
    calls = []

    def fn():
        calls.append(1)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    fn.calls = calls
    return fn


def test_succeeds_after_transient_errors_with_exponential_backoff(retry_sleeps):
    fn = _flaky(Transient(), Transient(), "ok")
    assert call_with_retry(fn, POLICY, _classify) == "ok"
    assert len(fn.calls) == 3
    assert retry_sleeps == [1.0, 2.0]  # 1초 → 2초 (2배씩)


def test_gives_up_after_max_retries(retry_sleeps):
    fn = _flaky(Transient(), Transient(), Transient())
    with pytest.raises(Transient):
        call_with_retry(fn, POLICY, _classify)
    assert len(fn.calls) == 3  # 첫 시도 1 + 재시도 2


def test_permanent_error_is_not_retried(retry_sleeps):
    fn = _flaky(Permanent())
    with pytest.raises(Permanent):
        call_with_retry(fn, POLICY, _classify)
    assert len(fn.calls) == 1
    assert retry_sleeps == []


def test_retry_after_takes_priority(retry_sleeps):
    err = Transient()
    err.retry_after = 3.0
    call_with_retry(_flaky(err, "ok"), POLICY, _classify)
    assert retry_sleeps == [3.0]


def test_retry_after_longer_than_max_delay_fails_fast(retry_sleeps):
    err = Transient()
    err.retry_after = 60.0  # 5초보다 길면 기다리지 않는다
    fn = _flaky(err, "ok")
    with pytest.raises(Transient):
        call_with_retry(fn, POLICY, _classify)
    assert len(fn.calls) == 1
    assert retry_sleeps == []


def test_backoff_is_capped_at_max_delay():
    assert backoff_delay(POLICY, attempt=10, retry_after=None) == 5.0


def test_notifier_is_called_before_each_retry(monkeypatch):
    events = []
    retry.set_retry_notifier(events.append)
    call_with_retry(_flaky(Transient(), "ok"), POLICY, _classify)
    assert [(e.name, e.attempt, e.max_retries, e.reason, e.delay) for e in events] == [
        ("테스트", 1, 2, "Transient", 1.0)
    ]


@pytest.mark.parametrize(
    "headers, expected",
    [
        ({"retry-after": "2"}, 2.0),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0.0),  # 지난 날짜 → 바로
        ({"retry-after": "soon"}, None),
        ({}, None),
        (None, None),
    ],
)
def test_parse_retry_after(headers, expected):
    assert parse_retry_after(headers) == expected
