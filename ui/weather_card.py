"""
채팅 탭의 '결과' 날씨 카드: get_weather 결과(dict) → 이모지와 HTML 카드.

Streamlit을 모르는 순수 함수라서 따로 테스트할 수 있다. 모양(색, 둥근 모서리)은 app.py의 PASTEL_CSS가 정한다.
"""

import html

from graph import ToolTrace

# 강수 형태 → 이모지. tool 결과에 있는 값만으로 고른다.
# 하늘 상태(맑음/흐림)는 데이터에 없으므로 ☀️처럼 '맑다'고 말하는 이모지는 쓰지 않는다 (SYSTEM_PROMPT 규칙과 같다).
PRECIPITATION_EMOJI = {
    "비": "🌧️", "비/눈": "🌨️", "눈": "❄️",
    "빗방울": "🌦️", "빗방울/눈날림": "🌨️", "눈날림": "❄️",
}


def weather_emoji(result: dict) -> str:
    """강수가 있으면 강수 이모지, 없으면 기온에 어울리는 이모지."""
    if emoji := PRECIPITATION_EMOJI.get(result.get("precipitation_type")):
        return emoji
    try:
        temp = float(result.get("temperature_c"))
    except (TypeError, ValueError):
        return "🌈"
    if temp <= 0:
        return "⛄"
    if temp < 10:
        return "🧣"
    if temp < 25:
        return "🌷"
    return "🍉"


def weather_results(traces: list[ToolTrace]) -> list[dict]:
    """이번 답변에서 성공한(get_weather status=ok) 조회 결과만."""
    return [t.result for t in traces
            if t.name == "get_weather" and isinstance(t.result, dict) and t.result.get("status") == "ok"]


def weather_card_html(result: dict) -> str:
    # 값은 기상청 응답과 격자 파일에서 온다. HTML에 넣기 전에 escape한다.
    e = lambda key: html.escape(str(result.get(key, "-")))  # noqa: E731
    observed = e("observed_at")
    if len(observed) == 13:  # '20261226 1000' → '2026.12.26 10:00'
        observed = f"{observed[:4]}.{observed[4:6]}.{observed[6:8]} {observed[9:11]}:{observed[11:13]}"
    return f"""
<div class="weather-card">
  <div class="top">
    <div class="emoji">{weather_emoji(result)}</div>
    <div>
      <div class="place">{e("location")}</div>
      <div class="temp">{e("temperature_c")}℃</div>
    </div>
  </div>
  <div class="chips">
    <span class="chip">💧 습도 {e("humidity_pct")}%</span>
    <span class="chip">☂️ {e("precipitation_type")}</span>
    <span class="chip">🫧 1시간 강수 {e("rain_1h_mm")}mm</span>
    <span class="chip">🍃 바람 {e("wind_speed_ms")}m/s</span>
  </div>
  <div class="time">기상청 초단기실황 · {observed} 기준</div>
</div>
"""
