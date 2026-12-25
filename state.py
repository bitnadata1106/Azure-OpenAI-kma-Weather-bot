"""
LangGraph State 정의: 그래프의 모든 노드가 함께 읽고 쓰는 데이터.

기존 코드는 전역 변수 messages 리스트에 대화를 쌓았지만,
이제 대화 내역은 이 State가 가지고, LangGraph가 노드 사이에 전달한다.
"""

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict):
    # Responses API의 input 항목 리스트 (store=False라서 대화 전체를 매번 보낸다). 예:
    #   {"role": "user", "content": "..."}                         사용자 질문
    #   {"type": "message", "role": "assistant", ...}              LLM 텍스트 답변
    #   {"type": "function_call", "call_id": ..., "name": ..., ...} LLM의 tool 호출 요청
    #   {"type": "function_call_output", "call_id": ..., ...}      tool 실행 결과
    #
    # Annotated[..., operator.add]는 reducer다.
    # 노드가 {"items": [새 항목]}을 반환하면, LangGraph가 기존 리스트를 덮어쓰지 않고 뒤에 이어 붙인다 (old + new).
    # 그래서 각 노드는 '이번에 새로 생긴 항목'만 반환하면 된다.
    items: Annotated[list[dict], operator.add]
