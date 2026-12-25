"""
get_weather tool과 기상청 API 호출 테스트 (기상청 응답은 fake_kma로 가짜).
"""

from datetime import datetime

import pytest
import requests

from tests.conftest import FAKE_WEATHER_KEY, FakeResponse, kma_body
from tools import TOOL_SCHEMAS, TOOLS
from tools.location_resolver import load_regions
from tools.weather_tool import (
    GET_WEATHER_SCHEMA,
    WeatherAPIError,
    convert_lat_lon_to_grid,
    fetch_ultra_srt_ncst,
    get_base_time_for_ncst,
    get_weather,
)


# ---- 기준시각 계산 ----
@pytest.mark.parametrize(
    "now, expected",
    [
        (datetime(2026, 12, 25, 13, 39), ("20261225", "1200")),  # 40분 전 → 한 시간 전 자료
        (datetime(2026, 12, 25, 13, 40), ("20261225", "1300")),  # 40분부터 → 이번 정시 자료
        (datetime(2026, 12, 25, 0, 10), ("20261224", "2300")),   # 자정 직후 → 날짜도 전날
    ],
)
def test_base_time(now, expected):
    assert get_base_time_for_ncst(now) == expected


# ---- 위경도 → 격자 변환: 기상청 공식 격자 파일과 비교 ----
def test_convert_lat_lon_to_grid_seoul():
    assert convert_lat_lon_to_grid(37.5635694444444, 126.980008333333) == (60, 127)  # 파일의 서울특별시 행


def test_convert_matches_official_grid_file():
    # 위경도가 0.0인 행(이어도 2행)은 파일에 위치 정보가 없으므로 뺀다.
    # 나머지 3,837행 중 3,794행이 정확히 일치하고, 43행은 1칸 차이다 (2026-12 파일 기준).
    # 위치는 갱신됐지만 격자는 그대로인 행이나 격자 경계에 걸린 행으로 보인다.
    regions = [r for r in load_regions() if r.lat and r.lon]
    assert len(regions) == 3837
    diffs = [
        (abs(gx - r.nx), abs(gy - r.ny))
        for r in regions
        for gx, gy in [convert_lat_lon_to_grid(r.lat, r.lon)]
    ]
    exact = sum(d == (0, 0) for d in diffs)
    assert exact / len(regions) >= 0.98
    assert all(dx <= 1 and dy <= 1 for dx, dy in diffs)


# ---- 기상청 API 호출 ----
def test_fetch_ok_and_request_params(fake_kma):
    obs = fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert obs["T1H"] == "2.1"

    call = fake_kma.calls[0]
    assert call["params"]["nx"] == 60 and call["params"]["ny"] == 127
    assert call["params"]["dataType"] == "JSON"
    assert call["timeout"] == (3, 7)  # (연결, 읽기) timeout 없이 요청하지 않는다


@pytest.mark.parametrize(
    "response, expected_message",
    [
        (FakeResponse(status_code=403, text=f"forbidden key={FAKE_WEATHER_KEY}"), "HTTP 403"),
        (requests.exceptions.ConnectionError(f"failed url=?serviceKey={FAKE_WEATHER_KEY}"), "ConnectionError"),
        (requests.exceptions.Timeout("timed out"), "Timeout"),
        (FakeResponse(status_code=200, text=f"<xml>key={FAKE_WEATHER_KEY}</xml>"), "JSON이 아닙니다"),
        (FakeResponse(body=kma_body(result_code="03")), "기상청 API 오류: 03"),
    ],
)
def test_fetch_errors_never_leak_key(fake_kma, response, expected_message):
    fake_kma(response)
    with pytest.raises(WeatherAPIError) as exc:
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    message = str(exc.value)
    assert expected_message in message
    assert FAKE_WEATHER_KEY not in message  # 이 메시지는 LLM에 그대로 전달된다


def test_debug_log_redacts_key(fake_kma, caplog):
    fake_kma(requests.exceptions.ConnectionError(f"url=?serviceKey={FAKE_WEATHER_KEY}&nx=60"))
    with caplog.at_level("DEBUG", logger="tools.weather_tool"), pytest.raises(WeatherAPIError):
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert "serviceKey=***" in caplog.text
    assert FAKE_WEATHER_KEY not in caplog.text


def test_fetch_requires_settings(use_settings):
    use_settings(weather_api_key=None)
    with pytest.raises(WeatherAPIError, match="설정되지 않았습니다"):
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")


# ---- get_weather: 항상 dict, status 4종 ----
def test_get_weather_ok(fake_kma):
    result = get_weather("전주")
    assert result["status"] == "ok"
    assert result["location"] == "전북특별자치도 전주시"
    assert result["grid"] == {"nx": 63, "ny": 89}
    assert result["temperature_c"] == "2.1"
    assert result["precipitation_type"] == "강수 없음"  # PTY 코드 0 → 설명


def test_get_weather_ambiguous_does_not_call_api(fake_kma):
    result = get_weather("중구")
    assert result["status"] == "ambiguous"
    assert "부산광역시 중구" in result["candidates"]
    assert fake_kma.calls == []  # 어느 지역인지 모르면 API를 부르지 않는다


def test_get_weather_not_found():
    result = get_weather("해운")
    assert result == {"status": "not_found", "query": "해운", "suggestions": ["부산광역시 해운대구"]}


def test_get_weather_error_is_returned_not_raised(fake_kma):
    fake_kma(FakeResponse(status_code=500, text="server error"))
    result = get_weather("서울")
    assert result["status"] == "error"
    assert "HTTP 500" in result["message"]


# ---- tool 스키마와 레지스트리 ----
def test_schema_is_responses_api_format():
    assert GET_WEATHER_SCHEMA["type"] == "function"
    assert GET_WEATHER_SCHEMA["name"] == "get_weather"
    assert "function" not in GET_WEATHER_SCHEMA  # Chat Completions처럼 한 번 더 감싸지 않는다
    params = GET_WEATHER_SCHEMA["parameters"]
    assert params["required"] == ["location"]
    assert params["additionalProperties"] is False  # strict 모드의 조건


def test_registry_matches_schemas():
    assert {s["name"] for s in TOOL_SCHEMAS} == set(TOOLS)


# ---- 재시도 정책: timeout/연결/408/429/5xx/일시적 resultCode만 최대 2회 ----
@pytest.mark.parametrize(
    "transient",
    [
        requests.exceptions.ConnectTimeout("connect timeout"),
        requests.exceptions.ReadTimeout("read timeout"),
        requests.exceptions.ConnectionError("conn"),
        FakeResponse(status_code=503, text="unavailable"),
        FakeResponse(status_code=429, text="too many"),
        FakeResponse(body=kma_body(result_code="05")),  # SERVICETIME_OUT
    ],
)
def test_transient_error_is_retried_then_succeeds(fake_kma, retry_sleeps, transient):
    fake_kma(transient, FakeResponse(body=kma_body()))
    assert fetch_ultra_srt_ncst(60, 127, "20261225", "1300")["T1H"] == "2.1"
    assert len(fake_kma.calls) == 2
    assert retry_sleeps == [1.0]


def test_gives_up_after_two_retries_and_says_try_later(fake_kma, retry_sleeps):
    fake_kma(FakeResponse(status_code=502, text="bad gateway"))
    with pytest.raises(WeatherAPIError, match="HTTP 502.*잠시 후 다시 시도"):
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert len(fake_kma.calls) == 3  # 첫 시도 + 재시도 2회
    assert retry_sleeps == [1.0, 2.0]


@pytest.mark.parametrize(
    "permanent",
    [
        FakeResponse(status_code=400, text="bad request"),
        FakeResponse(status_code=401, text="unauthorized"),
        FakeResponse(status_code=404, text="not found"),
        FakeResponse(status_code=200, text="<xml>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</xml>"),  # 키 오류(비JSON)
        FakeResponse(body=kma_body(result_code="10")),  # 잘못된 파라미터
        FakeResponse(body=kma_body(result_code="30")),  # 등록되지 않은 키
        FakeResponse(body=kma_body(result_code="22")),  # 일일 한도 초과: 다시 보내도 같다
        FakeResponse(body=kma_body(result_code="03")),  # NODATA
    ],
)
def test_permanent_error_is_not_retried(fake_kma, retry_sleeps, permanent):
    fake_kma(permanent)
    with pytest.raises(WeatherAPIError) as exc:
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert len(fake_kma.calls) == 1
    assert retry_sleeps == []
    assert "잠시 후" not in str(exc.value)  # 다시 시도해도 안 되는 오류에 '잠시 후'라고 안내하지 않는다


def test_kma_retry_after_header_is_used(fake_kma, retry_sleeps):
    fake_kma(FakeResponse(status_code=429, text="slow down", headers={"Retry-After": "4"}),
             FakeResponse(body=kma_body()))
    fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert retry_sleeps == [4.0]


def test_retry_log_never_leaks_key(fake_kma, caplog):
    fake_kma(requests.exceptions.ConnectionError(f"url=?serviceKey={FAKE_WEATHER_KEY}"))
    with caplog.at_level("DEBUG"), pytest.raises(WeatherAPIError):
        fetch_ultra_srt_ncst(60, 127, "20261225", "1300")
    assert "[RETRY] 기상청 API: ConnectionError" in caplog.text
    assert FAKE_WEATHER_KEY not in caplog.text
