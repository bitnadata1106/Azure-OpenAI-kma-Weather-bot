"""
Responses API 형식 ↔ Chat Completions 형식 변환 (Gemini용 어댑터).

왜 필요한가:
- 이 프로젝트는 Responses API 형식(input 항목 리스트, function_call / function_call_output)으로 State를 쌓는다.
- Gemini의 OpenAI 호환 엔드포인트는 Chat Completions만 지원한다 (messages, tool_calls, role="tool").
- 그래서 보낼 때는 Responses → Chat으로, 받을 때는 Chat → Responses로 바꾼다.
  덕분에 graph.py와 tools/는 제공자가 무엇이든 똑같은 형식만 다룬다.

이 모듈은 순수 변환 함수만 둔다 (네트워크, 설정을 모른다). 호출은 services/openai_service.py가 한다.

    Responses (State)                        Chat Completions
    {"role": "user", "content": ...}      →  {"role": "user", "content": ...}
    {"type": "message", role=assistant}   →  {"role": "assistant", "content": "..."}
    {"type": "function_call", call_id}    →  {"role": "assistant", "tool_calls": [{"id": call_id, ...}]}
    {"type": "function_call_output"}      →  {"role": "tool", "tool_call_id": call_id, "content": ...}
    usage.input_tokens / output_tokens    ←  usage.prompt_tokens / completion_tokens
"""

import uuid

from openai.types.chat import ChatCompletion


# ==========================
# 보낼 때: Responses → Chat Completions
# ==========================
def to_chat_messages(input_items: list[dict], instructions: str | None = None) -> list[dict]:
    messages: list[dict] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})

    for item in input_items:
        kind = item.get("type", "message")  # user 항목은 type 없이 role만 있다

        if kind == "message" and item.get("role") in ("user", "system", "developer"):
            role = "system" if item["role"] == "developer" else item["role"]
            messages.append({"role": role, "content": _text_of(item.get("content"))})

        elif kind == "message" and item.get("role") == "assistant":
            messages.append({"role": "assistant", "content": _text_of(item.get("content"))})

        elif kind == "function_call":
            tool_call = {
                "id": item["call_id"],  # Responses의 call_id가 Chat의 tool_call id가 된다
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }
            # 연속된 function_call은 assistant 메시지 하나의 tool_calls로 묶는다 (Chat 형식의 규칙)
            last = messages[-1] if messages else None
            if last and last["role"] == "assistant" and "tool_calls" in last:
                last["tool_calls"].append(tool_call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call]})

        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]})

        # reasoning 등 그 밖의 항목은 Chat Completions에 해당 형식이 없으므로 보내지 않는다

    return messages


def to_chat_tools(tool_schemas: list[dict] | None) -> list[dict] | None:
    """
    평평한 Responses 스키마 → Chat 스키마({"type": "function", "function": {...}}).
    strict는 Gemini가 받는지 확실하지 않아서 보내지 않는다 (남은 단계 3에서 확인).
    """
    if not tool_schemas:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema.get("description", ""),
                "parameters": schema["parameters"],
            },
        }
        for schema in tool_schemas
        if schema.get("type") == "function"
    ]


# ==========================
# 받을 때: Chat Completions → Responses output 항목
# ==========================
def to_output_items(completion: ChatCompletion) -> list[dict]:
    """
    Chat 응답을 Responses의 output 항목 dict 리스트로 바꾼다.
    호출하는 쪽에서 Response.model_validate()로 검증해 Response 객체로 만든다.
    """
    message = completion.choices[0].message
    items: list[dict] = []

    if message.content:
        items.append({
            "type": "message",
            "id": _new_id("msg"),
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": message.content, "annotations": []}],
        })

    for tool_call in message.tool_calls or []:
        items.append({
            "type": "function_call",
            "id": _new_id("fc"),
            # 이 id로 다음 요청의 tool 결과(tool_call_id)를 짝짓는다. 비어 있으면 새로 만든다.
            "call_id": tool_call.id or _new_id("call"),
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments or "{}",
            "status": "completed",
        })

    return items


def to_usage(completion: ChatCompletion) -> dict | None:
    """
    Chat의 토큰 사용량(prompt/completion)을 Responses 형식(input/output)으로 바꾼다.
    없으면 None (Responses의 usage도 선택 항목이다). 세부 항목이 없으면 0으로 채운다.
    """
    usage = completion.usage
    if usage is None:
        return None
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    return {
        "input_tokens": usage.prompt_tokens,
        # cache_write_tokens는 SDK Response 형식의 필수 항목이지만 Chat 응답에는 없어서 0으로 둔다
        "input_tokens_details": {"cached_tokens": (prompt_details and prompt_details.cached_tokens) or 0,
                                 "cache_write_tokens": 0},
        "output_tokens": usage.completion_tokens,
        # Gemini의 생각(thinking) 토큰은 reasoning_tokens로 온다
        "output_tokens_details": {"reasoning_tokens": (completion_details and completion_details.reasoning_tokens) or 0},
        "total_tokens": usage.total_tokens,
    }


# ==========================
# helper
# ==========================
def _text_of(content) -> str:
    """content가 문자열이든 파트 리스트([{"type": "output_text", "text": ...}])든 텍스트로 합친다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"
