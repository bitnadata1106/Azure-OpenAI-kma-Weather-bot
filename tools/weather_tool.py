"""get_weather tool: 지역명을 받아 기상청 초단기실황(현재 날씨)을 조회한다.

Tool 계층은 LLM도 LangGraph도 모르는 순수 Python 함수다.
- get_weather()는 성공이든 실패든 항상 dict를 돌려준다 (예외를 던지지 않는다).
  그래야 tool 노드가 결과를 그대로 function_call_output으로 넘기고, LLM이 상황에 맞게 답할 수 있다.
- GET_WEATHER_SCHEMA는 LLM에게 "이런 tool이 있다"고 알려주는 설명서다 (Responses API 형식).

기존 weather_api.py와 달라진 점:
- 9개 도시 좌표 딕셔너리 → 기상청 공식 격자 파일로 전국 지역명 조회 (location_resolver)
- 사람에게 보여줄 문장을 만들어 반환 → 구조화된 dict 반환 (문장은 LLM이 만든다)
- print 디버깅 → logging, 요청 timeout 추가, API 오류를 dict로 반환
"""

import logging
import math
from datetime import datetime, timedelta

import requests

from config.settings import settings
from tools.location_resolver import resolve_location

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT_SECONDS = 10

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
    """기상청 API 호출 실패 (설정 누락, 네트워크 오류, 응답 오류 코드)."""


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
        response = requests.get(settings.weather_api_url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as e:
        raise WeatherAPIError(f"기상청 API 요청 실패: {e}") from e
    except ValueError as e:
        # 키가 틀리면 기상청이 JSON 대신 XML 에러 문서를 돌려주는 경우가 있다
        raise WeatherAPIError(f"기상청 API 응답이 JSON이 아닙니다: {response.text[:200]}") from e

    header = data.get("response", {}).get("header", {})
    if header.get("resultCode") != "00":
        raise WeatherAPIError(f"기상청 API 오류: {header.get('resultCode')} / {header.get('resultMsg')}")

    items = data["response"]["body"]["items"]["item"]
    return {item["category"]: item["obsrValue"] for item in items}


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
