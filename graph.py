"""LangGraph 계층: LLM 호출과 Tool 실행을 잇는 전체 실행 흐름을 정의한다.

    START → llm ──(tool 호출 요청 있음)──→ tools ─┐
             ↑                                     │
             └─────────────────────────────────────┘
             └──(요청 없음: 최종 답변)──→ END

- llm 노드: services.openai_service로 LLM을 호출한다. OpenAI 클라이언트는 여기서 만들지 않는다.
- tools 노드: LLM이 요청한 function_call을 실행하고 결과(function_call_output)를 State에 넣는다.
- route_after_llm: 처리하지 않은 tool 호출 요청이 있는지 보고 다음 노드를 고른다 (조건부 엣지).

기존 코드는 if "날씨" in user_input 분기로 흐름을 정했다.
이제는 LLM이 tool 호출을 요청했는지에 따라 그래프가 흐름을 정한다.

실행해서 그래프 구조(mermaid) 보기:  .venv/bin/python graph.py
"""

import json
import logging

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from services.openai_service import create_response, to_input_items
from state import AgentState
from tools import TOOL_SCHEMAS, TOOLS

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "너는 기상청 데이터로 대한민국 지역의 현재 날씨를 친절하게 알려주는 챗봇이야. "
    "날씨를 물으면 반드시 get_weather tool로 조회한 결과만 근거로 답하고, 값을 지어내지 마. "
    "tool 결과의 status가 ambiguous면 후보 지역을 보여주고 어느 곳인지 되물어."
)

# LLM에 보낼 최근 메시지 수 (user + assistant 텍스트 메시지만 센다). 기존 코드의 messages_limit = 6과 같다.
MESSAGES_LIMIT = 6

# 질문 하나에 llm↔tools를 최대 몇 번 오갈지 정한다 (무한 루프 방지).
# 노드 실행 한 번이 1 step이다. 예: llm→tools→llm = 3 step. 넘으면 GraphRecursionError가 난다.
RECURSION_LIMIT = 10


# ==========================
# 노드
# ==========================
def llm_node(state: AgentState) -> dict:
    """
    지금까지의 대화 전체와 tool 목록을 LLM에 보내고, 응답 항목을 State에 추가한다.
    """
    recent = trim_to_recent_messages(state["items"])
    logger.debug("[NODE] llm (state items=%d, 보낼 items=%d)", len(state["items"]), len(recent))
    response = create_response(recent, tools=TOOL_SCHEMAS, instructions=SYSTEM_PROMPT)
    # 응답 output을 '전부' 추가한다 (텍스트, function_call, reasoning 항목 모두)
    return {"items": to_input_items(response)}


def tools_node(state: AgentState) -> dict:
    """
    처리하지 않은 function_call을 실행하고, 같은 call_id로 function_call_output을 만든다.
    """
    outputs = []
    for call in pending_function_calls(state["items"]):
        logger.debug("[NODE] tools: %s(%s)", call["name"], call["arguments"])
        result = run_tool(call["name"], call["arguments"])
        logger.debug("[NODE] tools 결과: %s", result)
        outputs.append({
            "type": "function_call_output",
            "call_id": call["call_id"],  # 어떤 요청에 대한 결과인지 LLM이 짝을 맞추는 키
            "output": json.dumps(result, ensure_ascii=False),  # output은 문자열이어야 한다
        })
    return {"items": outputs}


def run_tool(name: str, arguments_json: str) -> dict:
    """
    tool 이름으로 함수를 찾아 실행한다. 어떤 실패든 dict로 돌려줘서, LLM이 상황을 보고 답하게 한다.
    """
    func = TOOLS.get(name)
    if func is None:
        return {"status": "error", "message": f"알 수 없는 tool: {name}"}
    try:
        arguments = json.loads(arguments_json)  # LLM이 준 인자는 JSON '문자열'이다
    except json.JSONDecodeError as e:
        return {"status": "error", "message": f"tool 인자가 올바른 JSON이 아닙니다: {e}"}
    try:
        return func(**arguments)
    except Exception as e:  # tool 안의 예상 못 한 버그가 그래프 전체를 멈추지 않게 한다
        logger.exception("tool %s 실행 중 오류", name)
        return {"status": "error", "message": f"{type(e).__name__}: {e}"}


def trim_to_recent_messages(items: list[dict], limit: int = MESSAGES_LIMIT) -> list[dict]:
    """
    LLM에 보낼 최근 대화만 남긴다. State 자체는 바꾸지 않는다.

    - user/assistant 텍스트 메시지만 센다 (function_call, function_call_output, reasoning은 그 턴에 딸린 항목).
    - 항상 user 메시지(턴 시작) 앞에서 자른다.
      중간에서 자르면 function_call_output만 남고 짝인 function_call이 잘려서, 실제 API가 에러를 낸다.
    - 그래서 남는 메시지 수는 limit '이하'다 (턴 단위로 자르기 때문).

    기존 코드: messages = [messages[0]] + messages[-messages_limit:]  (system 프롬프트는 instructions로 따로 보낸다)
    """
    count = 0
    start = None  # 남길 구간의 시작 (항상 user 메시지 위치)
    for idx in range(len(items) - 1, -1, -1):
        if _is_text_message(items[idx]):
            count += 1
            if count > limit:
                break
        if items[idx].get("role") == "user":
            start = idx
    else:
        return items  # 전체가 limit 이하라서 자를 필요 없음

    # 현재 턴 하나만으로 limit을 넘는 극단적인 경우에도 현재 턴은 통째로 보낸다
    if start is None:
        start = max(i for i, item in enumerate(items) if item.get("role") == "user")
    return items[start:]


def _is_text_message(item: dict) -> bool:
    # user 항목은 {"role": "user", ...}, assistant 답변은 {"type": "message", "role": "assistant", ...}
    return item.get("role") in ("user", "assistant") and item.get("type", "message") == "message"


# ==========================
# 조건부 엣지
# ==========================
def route_after_llm(state: AgentState) -> str:
    """
    LLM이 tool 호출을 요청했으면 'tools', 아니면 END(최종 답변).
    """
    next_node = "tools" if pending_function_calls(state["items"]) else END
    logger.debug("[EDGE] llm → %s", next_node)
    return next_node


def pending_function_calls(items: list[dict]) -> list[dict]:
    """
    아직 결과(function_call_output)가 없는 function_call 항목들.

    '마지막 항목이 function_call인가'만 보지 않고 call_id로 짝을 맞춘다.
    한 번에 tool을 여러 개 요청한 경우에도 빠짐없이 처리하기 위해서다.
    """
    answered = {i["call_id"] for i in items if i.get("type") == "function_call_output"}
    return [i for i in items if i.get("type") == "function_call" and i["call_id"] not in answered]


# ==========================
# 그래프 조립
# ==========================
def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)
    builder.add_node("llm", llm_node)
    builder.add_node("tools", tools_node)

    builder.add_edge(START, "llm")
    builder.add_conditional_edges("llm", route_after_llm, ["tools", END])
    builder.add_edge("tools", "llm")  # tool 결과를 보고 LLM이 다시 판단한다

    # checkpointer: thread_id별로 State를 저장해 둔다. 다음 질문 때 이전 대화가 이어진다.
    return builder.compile(checkpointer=checkpointer)


def new_chat_graph():
    """
    대화를 기억하는 그래프 (메모리에 저장, 프로그램을 끄면 사라진다).
    """
    return build_graph(checkpointer=InMemorySaver())


# ==========================
# 실행 helper
# ==========================
def ask(graph, user_text: str, thread_id: str = "default") -> str:
    """
    질문 하나를 그래프에 넣고 최종 답변 텍스트를 돌려준다.
    """
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    # 새 user 항목만 넣는다. 이전 대화는 checkpointer가 갖고 있고, reducer가 뒤에 이어 붙인다.
    final_state = graph.invoke({"items": [{"role": "user", "content": user_text}]}, config)
    return last_assistant_text(final_state["items"])


def last_assistant_text(items: list[dict]) -> str:
    """
    가장 최근 assistant 텍스트 메시지 (Responses API의 output_text와 같은 방식으로 이어 붙인다).
    """
    for item in reversed(items):
        if item.get("type") == "message" and item.get("role") == "assistant":
            return "".join(p.get("text", "") for p in item.get("content", [])
                           if p.get("type") == "output_text")
    return ""


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
