"""get_weather tool: 지역명을 받아 기상청 초단기실황(현재 날씨)을 조회한다.

Tool 계층은 LLM도 LangGraph도 모르는 순수 Python 함수다.
- get_weather()는 성공이든 실패든 항상 dict를 돌려준다 (예외를 던지지 않는다).
  그래야 tool 노드가 결과를 그대로 function_call_output으로 넘기고, LLM이 상황에 맞게 답할 수 있다.
- GET_WEATHER_SCHEMA는 LLM에게 "이런 tool이 있다"고 알려주는 설명서다 (Responses API 형식).

기존 weather_api.py와 달라진 점:
- 9개 도시 좌표 딕셔너리 → 기상청 공식 격자 파일로 전국 지역명 조회 (location_resolver)
- 사람에게 보여줄 문장을 만들어 반환 → 구조화된 dict 반환 (문장은 LLM이 만든다)
- print 디버깅 → logging, 요청 timeout 추가, API 오류를 dict로 반환
- 일시적 오류(timeout, 연결 실패, 408/429/5xx, 기상청 일시 오류 코드)는 common.retry로 최대 2회 재시도
"""

import logging
import math
from datetime import datetime, timedelta
from urllib.parse import quote, quote_plus

import requests

from common.retry import RetryDecision, RetryPolicy, call_with_retry, parse_retry_after
from config.settings import settings
from tools.location_resolver import resolve_location

logger = logging.getLogger(__name__)

# (연결 timeout, 읽기 timeout). 연결이 3초 안에 안 되면 서버가 닿지 않는 것이므로 빨리 포기하고 재시도한다.
REQUEST_TIMEOUT_SECONDS = (3, 7)
KMA_RETRY_POLICY = RetryPolicy(name="기상청 API", max_retries=2)

# 재시도하면 나아질 수 있는 HTTP 상태
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}

# 공공데이터포털 resultCode 중 일시적인 것만 재시도한다.
#   02 DB_ERROR, 04 HTTP_ERROR, 05 SERVICETIME_OUT
# 나머지(03 NODATA, 10/11 잘못된 파라미터, 20/30/31 키·권한, 22 일일 한도 초과 등)는 다시 보내도 결과가 같다.
RETRYABLE_RESULT_CODES = {"02", "04", "05"}

# 강수 형태(PTY) 코드 → 설명
PTY_CODE = {
    "0": "강수 없음",
    "1": "비",
    "2": "비/눈",
    "3": "눈",
    "5": "빗방울",
    "6": "빗방울/눈날림",
    "7": "눈날림",
}


# ==========================
# LLM에게 보여줄 tool 설명서 (Responses API 형식)
# ==========================
GET_WEATHER_SCHEMA = {
    "type": "function",
    "name": "get_weather",
    "description": (
        "대한민국 지역의 현재 날씨(기상청 초단기실황: 기온, 습도, 강수형태, 1시간 강수량, 풍속)를 조회한다. "
        "사용자가 날씨를 물으면 호출한다. "
        "결과의 status가 'ambiguous'면 candidates 중 어느 지역인지 사용자에게 되묻고, "
        "'not_found'면 지역명을 다시 확인해 달라고 안내한다."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": (
                    "지역명. 시도/시군구/읍면동을 공백으로 구분해 사용자가 말한 만큼만 넣는다. "
                    "예: '서울', '전주', '부산 중구', '서귀포 성산읍'"
                ),
            },
        },
        "required": ["location"],
        "additionalProperties": False,
    },
    "strict": True,  # 모델이 위 스키마를 정확히 지킨 인자만 만들도록 강제한다
}


# ==========================
# tool 본체
# ==========================
def get_weather(location: str) -> dict:
    """지역명 → 격자 좌표 → 기상청 API 조회 → 결과 dict."""
    resolved = resolve_location(location)
    logger.debug("[TOOL] resolve %r -> %s %s", location, resolved.status,
                 resolved.name or resolved.candidates)

    if resolved.status == "ambiguous":
        return {"status": "ambiguous", "query": location, "candidates": resolved.candidates}
    if resolved.status == "not_found":
        return {"status": "not_found", "query": location, "suggestions": resolved.candidates}

    region = resolved.region
    base_date, base_time = get_base_time_for_ncst()
    try:
        obs = fetch_ultra_srt_ncst(region.nx, region.ny, base_date, base_time)
    except WeatherAPIError as e:
        return {"status": "error", "query": location, "message": str(e)}

    return {
        "status": "ok",
        "location": resolved.name,
        "observed_at": f"{base_date} {base_time}",
        "temperature_c": obs.get("T1H"),
        "humidity_pct": obs.get("REH"),
        "precipitation_type": PTY_CODE.get(obs.get("PTY"), obs.get("PTY")),
        "rain_1h_mm": obs.get("RN1"),
        "wind_speed_ms": obs.get("WSD"),
        "grid": {"nx": region.nx, "ny": region.ny},
    }


# ==========================
# 기상청 API 호출
# ==========================
class WeatherAPIError(Exception):
    """기상청 API 호출 실패 (설정 누락, 네트워크 오류, 응답 오류 코드).

    retryable/reason/retry_after는 재시도 판단(classify_weather_error)에 쓴다. 메시지에는 키를 넣지 않는다.
    """

    def __init__(self, message: str, *, retryable: bool = False, reason: str = "",
                 retry_after: float | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.reason = reason or message
        self.retry_after = retry_after


def classify_weather_error(e: Exception) -> RetryDecision:
    if isinstance(e, WeatherAPIError):
        return RetryDecision(e.retryable, e.reason, e.retry_after)
    return RetryDecision(False, type(e).__name__)


def fetch_ultra_srt_ncst(nx: int, ny: int, base_date: str, base_time: str) -> dict[str, str]:
    """초단기실황 API를 호출해 {category: obsrValue} 형태로 돌려준다. 예: {"T1H": "3.2", "REH": "45", ...}"""
    if not settings.weather_api_key or not settings.weather_api_url:
        raise WeatherAPIError("WEATHER_API_KEY 또는 GET_KOREA_WEATHER가 설정되지 않았습니다.")

    params = {
        "serviceKey": settings.weather_api_key,
        "pageNo": 1,
        "numOfRows": 100,
        "dataType": "JSON",
        "base_date": base_date,
        "base_time": base_time,
        "nx": nx,
        "ny": ny,
    }
    logger.debug("[TOOL] KMA 요청 nx=%s ny=%s base=%s %s", nx, ny, base_date, base_time)

    try:
        return call_with_retry(lambda: _request_ncst_once(params), KMA_RETRY_POLICY, classify_weather_error)
    except WeatherAPIError as e:
        if e.retryable:  # 재시도까지 다 했는데 실패: 잠시 뒤에 다시 물어보면 될 수 있다고 알린다
            raise WeatherAPIError(f"{e} - 잠시 후 다시 시도해 주세요.", retryable=False) from None
        raise


def _request_ncst_once(params: dict) -> dict[str, str]:
    """기상청에 한 번 요청한다. 실패하면 재시도할 만한 오류인지 표시한 WeatherAPIError를 던진다."""
    # 에러 메시지는 tool 결과로 LLM에 그대로 넘어가고, LLM은 그걸 답변에 옮길 수 있다.
    # requests의 예외 메시지에는 serviceKey가 든 요청 URL 전체가 들어 있으므로 str(e)를 메시지에 넣지 않는다.
    # 자세한 내용은 키를 가린 채로 DEBUG 로그에만 남긴다.

    # 1) 요청: 타임아웃/연결 실패 등은 상태 코드가 없으므로 예외 종류만 알린다
    try:
        response = requests.get(settings.weather_api_url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as e:
        logger.debug("[TOOL] KMA 요청 실패: %s", _redact(str(e)))
        # Timeout(ConnectTimeout/ReadTimeout), ConnectionError만 일시적이다. 잘못된 URL 등은 재시도하지 않는다.
        retryable = isinstance(e, (requests.Timeout, requests.ConnectionError))
        raise WeatherAPIError(f"기상청 API 요청 실패 ({type(e).__name__})",
                              retryable=retryable, reason=type(e).__name__) from None

    # 2) 상태 코드 (예: 401 = 서비스 키 오류)
    if not response.ok:
        logger.debug("[TOOL] KMA HTTP %s: %s", response.status_code, _redact(response.text[:300]))
        retryable = response.status_code in RETRYABLE_STATUS
        raise WeatherAPIError(f"기상청 API 요청 실패 (HTTP {response.status_code})",
                              retryable=retryable, reason=f"HTTP {response.status_code}",
                              retry_after=parse_retry_after(getattr(response, "headers", None)) if retryable else None)

    # 3) JSON 파싱. requests 2.27+에서는 JSONDecodeError가 RequestException의 하위 클래스라서,
    #    1)과 같은 try에 두면 이 분기가 1)의 except에 먼저 잡힌다. 그래서 단계를 나눈다.
    try:
        data = response.json()
    except ValueError:
        # 키가 틀리면 기상청이 JSON 대신 XML 에러 문서를 돌려주는 경우가 있다
        logger.debug("[TOOL] KMA 비JSON 응답: %s", _redact(response.text[:300]))
        raise WeatherAPIError("기상청 API 응답이 JSON이 아닙니다. 서비스 키와 요청 값을 확인하세요.") from None

    # 4) 기상청은 오류도 HTTP 200으로 보내고 본문의 resultCode로 알린다
    header = data.get("response", {}).get("header", {})
    code = header.get("resultCode")
    if code != "00":
        raise WeatherAPIError(f"기상청 API 오류: {code} / {header.get('resultMsg')}",
                              retryable=code in RETRYABLE_RESULT_CODES, reason=f"resultCode {code}")

    items = data["response"]["body"]["items"]["item"]
    return {item["category"]: item["obsrValue"] for item in items}


def _redact(text: str) -> str:
    """로그에 남기기 전에 서비스 키를 *** 로 가린다 (원문과 URL 인코딩된 형태 모두)."""
    key = settings.weather_api_key
    if not key:
        return text
    for form in {key, quote(key, safe=""), quote_plus(key)}:
        text = text.replace(form, "***")
    return text


def get_base_time_for_ncst(now: datetime | None = None) -> tuple[str, str]:
    """초단기실황 조회 기준일자/시각을 계산한다.

    초단기실황은 매시 정각 자료가 약 40분 뒤에 올라온다.
    그래서 40분 전이면 한 시간 전 자료를 요청한다. (now 인자는 테스트에서 시각을 고정하려고 둔다)
    """
    now = now or datetime.now()
    if now.minute < 40:
        now = now - timedelta(hours=1)
    return now.strftime("%Y%m%d"), now.strftime("%H00")


# ==========================
# 위경도 → 격자 변환 (기상청 LCC 투영)
# 지금은 격자 파일에 좌표가 이미 있어 쓰지 않는다.
# 나중에 지오코딩(주소 → 위경도)을 붙일 때 쓰려고 남겨 둔다.
# ==========================
def convert_lat_lon_to_grid(lat: float, lon: float) -> tuple[int, int]:
    RE = 6371.00877  # 지구 반지름(km)
    GRID = 5.0       # 격자 간격(km)
    SLAT1, SLAT2 = 30.0, 60.0  # 투영 기준 위도
    OLON, OLAT = 126.0, 38.0   # 기준점 경도/위도
    XO, YO = 43, 136           # 기준점 격자 좌표

    DEGRAD = math.pi / 180.0
    re = RE / GRID
    slat1, slat2 = SLAT1 * DEGRAD, SLAT2 * DEGRAD
    olon, olat = OLON * DEGRAD, OLAT * DEGRAD

    sn = math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(sn)
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5)
    sf = (sf ** sn) * math.cos(slat1) / sn
    ro = math.tan(math.pi * 0.25 + olat * 0.5)
    ro = re * sf / (ro ** sn)

    ra = math.tan(math.pi * 0.25 + lat * DEGRAD * 0.5)
    ra = re * sf / (ra ** sn)
    theta = lon * DEGRAD - olon
    if theta > math.pi:
        theta -= 2.0 * math.pi
    if theta < -math.pi:
        theta += 2.0 * math.pi
    theta *= sn

    x = int(ra * math.sin(theta) + XO + 0.5)
    y = int(ro - ra * math.cos(theta) + YO + 0.5)
    return x, y
