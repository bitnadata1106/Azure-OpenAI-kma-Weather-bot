"""
채팅 탭의 날씨 카드 테스트: 이모지는 실제 데이터(강수 형태, 기온)로만 고르고, HTML 값은 escape한다.
"""

import pytest

from graph import ToolTrace
from ui.weather_card import weather_card_html, weather_emoji, weather_results

OK_RESULT = {
    "status": "ok", "location": "전북특별자치도 전주시", "observed_at": "20261226 1000",
    "temperature_c": "-5.4", "humidity_pct": "59", "precipitation_type": "강수 없음",
    "rain_1h_mm": "0", "wind_speed_ms": "4",
}


@pytest.mark.parametrize(
    "result, emoji",
    [
        ({"precipitation_type": "비", "temperature_c": "12"}, "🌧️"),   # 강수가 있으면 강수 이모지
        ({"precipitation_type": "눈", "temperature_c": "-3"}, "❄️"),
        ({"precipitation_type": "강수 없음", "temperature_c": "-5.4"}, "⛄"),  # 없으면 기온으로
        ({"precipitation_type": "강수 없음", "temperature_c": "5"}, "🧣"),
        ({"precipitation_type": "강수 없음", "temperature_c": "18"}, "🌷"),
        ({"precipitation_type": "강수 없음", "temperature_c": "30"}, "🍉"),
        ({"precipitation_type": "강수 없음", "temperature_c": None}, "🌈"),
    ],
)
def test_weather_emoji_uses_only_real_data(result, emoji):
    assert weather_emoji(result) == emoji


def test_never_uses_sunny_emoji():
    # 하늘 상태는 데이터에 없으므로 '맑음'을 뜻하는 이모지는 어떤 경우에도 쓰지 않는다
    for temp in ("-10", "0", "9", "15", "24", "35"):
        assert weather_emoji({"precipitation_type": "강수 없음", "temperature_c": temp}) not in ("☀️", "🌞", "⛅")


def test_card_shows_values_and_formats_time():
    card = weather_card_html(OK_RESULT)
    for text in ("전북특별자치도 전주시", "-5.4℃", "습도 59%", "강수 없음", "바람 4m/s", "2026.12.26 10:00", "⛄"):
        assert text in card


def test_card_escapes_html():
    card = weather_card_html({**OK_RESULT, "location": "<script>alert(1)</script>"})
    assert "<script>" not in card
    assert "&lt;script&gt;" in card


def test_weather_results_keeps_only_successful_get_weather():
    traces = [
        ToolTrace("get_weather", {"location": "중구"}, {"status": "ambiguous", "candidates": []}),
        ToolTrace("get_weather", {"location": "전주"}, OK_RESULT),
        ToolTrace("get_weather", {"location": "x"}, None),
        ToolTrace("other_tool", {}, {"status": "ok"}),
    ]
    assert weather_results(traces) == [OK_RESULT]
