"""Tool 레지스트리.

- TOOL_SCHEMAS: LLM에게 보낼 tool 설명서 목록 (responses.create의 tools 인자)
- TOOLS: tool 이름 → 실제 실행할 함수. tool 노드는 LLM이 돌려준 function_call의 name으로 여기서 함수를 찾는다.

tool을 추가하려면 함수와 스키마를 만들고 아래 두 곳에 등록하면 된다.
"""

from tools.weather_tool import GET_WEATHER_SCHEMA, get_weather

TOOL_SCHEMAS: list[dict] = [GET_WEATHER_SCHEMA]

TOOLS = {
    "get_weather": get_weather,
}
