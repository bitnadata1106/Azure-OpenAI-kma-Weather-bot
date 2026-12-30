"""OpenAI SDK 계층: Responses API로 LLM을 호출하고, Tool Calling 요청/응답을 다룬다.

- LangGraph를 모른다. 그래프는 이 모듈의 함수만 호출한다.
- mock/real, 제공자(openai/groq/gemini) 분기는 이 파일 안에만 있다. 바깥에서는 어느 경우든
  똑같이 openai.types.responses.Response 객체를 받는다.
- 상태는 직접 관리한다. 대화 내역(input 항목 리스트)은 호출하는 쪽(LangGraph State)이
  가지고 있다가 매번 전체를 보낸다. 서버에 저장된 대화(previous_response_id)는 쓰지 않는다.
"""

import json
import logging
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import openai
from openai import OpenAI
from openai.types.responses import Response

from common.retry import RetryDecision, RetryPolicy, call_with_retry, parse_retry_after
from config.settings import settings
from services import chat_completions_adapter as chat_adapter

logger = logging.getLogger(__name__)

# 날씨 안내는 사실 전달이 중요하므로 창의성(temperature)을 낮게 둔다.
# 사실은 tool 결과와 시스템 프롬프트 규칙으로 고정하고, 인사말의 자유로움도 프롬프트로 허용한다 (graph.SYSTEM_PROMPT).
DEFAULT_TEMPERATURE = 0.3

# SDK 기본값(timeout 600초, 재시도 2회)이면 제공자가 느리거나 한도에 걸렸을 때 사용자가 몇 분씩 기다린다.
# 요청 한 번은 최대 15초, 일시적 오류일 때만 1회 더 시도한다 (LLM 재시도 정책).
# SDK 내장 재시도는 끄고(max_retries=0) common.retry로 직접 재시도한다. 대상과 횟수, 로그를 우리가 정하기 위해서다.
REQUEST_TIMEOUT_SECONDS = 15
SDK_MAX_RETRIES = 0
LLM_RETRY_POLICY = RetryPolicy(name="LLM", max_retries=1)

# 재시도하면 나아질 수 있는 HTTP 상태: 요청 시간 초과, 한도 초과, 서버 쪽 오류
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


# ==========================
# 제공자 프리셋: 같은 OpenAI SDK를 쓰고 base_url만 바꾼다
# ==========================
@dataclass(frozen=True)
class ProviderPreset:
    base_url: str | None  # None이면 SDK 기본값(api.openai.com)
    default_model: str    # LLM_MODEL이 없을 때 쓸 모델
    api: Literal["responses", "chat_completions"]  # 이 엔드포인트가 지원하는 API
    supports_store: bool  # Responses API의 store 인자를 받는지


PROVIDERS: dict[str, ProviderPreset] = {
    # TODO(남은 단계 3): default_model은 잠정값이다. 실제 엔드포인트의 models.list()로 확인하고 확정한다.
    "openai": ProviderPreset(base_url=None, default_model="gpt-4o-mini",
                             api="responses", supports_store=True),
    # Groq: Responses API를 지원한다(beta). store, include, previous_response_id는 미지원.
    "groq": ProviderPreset(base_url="https://api.groq.com/openai/v1", default_model="openai/gpt-oss-20b",
                           api="responses", supports_store=False),
    # Gemini: OpenAI 호환 엔드포인트가 Chat Completions만 지원한다 → chat_completions_adapter로 변환
    "gemini": ProviderPreset(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                             default_model="gemini-flash-latest",
                             api="chat_completions", supports_store=False),
}


# ==========================
# 공개 인터페이스
# ==========================
def create_response(
    input_items: list[dict],
    tools: list[dict] | None = None,
    instructions: str | None = None,
) -> Response:
    """대화 내역(input_items)과 사용할 수 있는 tool 목록을 LLM에 보내고 응답을 받는다.

    input_items 예:
        [{"role": "user", "content": "서울 날씨 어때?"},
         {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "..."},
         {"type": "function_call_output", "call_id": "call_1", "output": "..."}]
    instructions: system 프롬프트. store=False라서 서버가 기억하지 못하므로 매번 함께 보낸다.
    """
    logger.debug("[LLM] mode=%s, provider=%s, input=%d개, tools=%d개",
                 settings.llm_mode, settings.llm_provider, len(input_items), len(tools or []))

    if settings.llm_mode == "real":
        return _real_response_with_retry(input_items, tools, instructions)
    return _mock_response(input_items, tools, instructions)


def describe_llm() -> str:
    """화면에 보여 줄 현재 LLM 설정. 예: 'mock', 'groq · openai/gpt-oss-20b'. 키는 넣지 않는다."""
    if settings.llm_mode != "real":
        return "mock"
    return f"{settings.llm_provider} · {_model_name()}"


def to_input_items(response: Response) -> list[dict]:
    """응답의 output 항목을 다음 호출의 input 형식(dict)으로 바꾼다.

    output을 '전부' 돌려보내야 한다. text 메시지뿐 아니라 function_call 항목과
    (reasoning 모델이라면) reasoning 항목까지 그대로 넘겨야 모델이 흐름을 이어간다.
    """
    return [item.model_dump(exclude_none=True) for item in response.output]


# ==========================
# 오류: 바깥(main.py, app.py)은 LLMError 하나만 잡으면 된다
# ==========================
class LLMError(Exception):
    """LLM 호출이 (재시도까지 해 보고) 최종 실패했다. str(e)는 사용자에게 보여줄 안내 문구다."""

    def __init__(self, kind: str, user_message: str):
        super().__init__(user_message)
        self.kind = kind  # auth / not_found / bad_request / rate_limit / unavailable / empty / unknown


class EmptyResponseError(Exception):
    """응답은 왔지만 텍스트도 tool 호출도 없다. transient=True면 일시적 오류로 보고 재시도한다."""

    def __init__(self, reason: str, transient: bool):
        super().__init__(reason)
        self.reason = reason
        self.transient = transient


def classify_llm_error(e: Exception) -> RetryDecision:
    """예외를 보고 재시도할지 정한다. APITimeoutError는 APIConnectionError의 하위 클래스라 먼저 검사한다."""
    if isinstance(e, openai.APITimeoutError):
        return RetryDecision(True, "timeout")
    if isinstance(e, openai.APIConnectionError):
        return RetryDecision(True, "connection error")
    if isinstance(e, openai.APIStatusError):
        retryable = e.status_code in RETRYABLE_STATUS
        retry_after = parse_retry_after(e.response.headers) if retryable else None
        return RetryDecision(retryable, f"HTTP {e.status_code}", retry_after)
    if isinstance(e, EmptyResponseError):
        return RetryDecision(e.transient, f"empty response ({e.reason})")
    return RetryDecision(False, type(e).__name__)  # 우리 코드의 버그 등: 재시도해도 같다


def to_llm_error(e: Exception) -> LLMError:
    """최종 실패한 예외를 사용자 안내 문구가 담긴 LLMError로 바꾼다. 키나 요청 내용은 문구에 넣지 않는다."""
    if isinstance(e, openai.APITimeoutError):
        return LLMError("unavailable", "[LLM 오류] 응답 시간이 초과됐어요. 잠시 후 다시 시도해 주세요.")
    if isinstance(e, openai.APIConnectionError):
        return LLMError("unavailable", "[LLM 오류] LLM 서버에 연결하지 못했어요. 네트워크를 확인하고 다시 시도해 주세요.")
    if isinstance(e, openai.APIStatusError):
        code = e.status_code
        if code in (401, 403):
            return LLMError("auth", f"[LLM 오류] 인증에 실패했어요. API 키와 권한을 확인해 주세요. (HTTP {code})")
        if code == 404:
            return LLMError("not_found", "[LLM 오류] 모델이나 주소를 찾지 못했어요. "
                                         "LLM_MODEL, OPENAI_BASE_URL 설정을 확인해 주세요. (HTTP 404)")
        if code == 429:
            return LLMError("rate_limit", "[LLM 오류] 사용 한도에 도달했어요. 잠시 후 다시 시도해 주세요. (HTTP 429)")
        if code in RETRYABLE_STATUS:
            return LLMError("unavailable", f"[LLM 오류] LLM 서버에 문제가 있어요. 잠시 후 다시 시도해 주세요. (HTTP {code})")
        return LLMError("bad_request", f"[LLM 오류] 요청 형식이 올바르지 않아요. 모델 이름과 요청 설정을 확인해 주세요. (HTTP {code})")
    if isinstance(e, EmptyResponseError):
        return LLMError("empty", "[LLM 오류] 답변이 비어 있어요. 질문을 조금 바꿔서 다시 시도해 주세요.")
    return LLMError("unknown", f"[LLM 오류] 알 수 없는 오류가 발생했어요. ({type(e).__name__})")


def check_not_empty(response: Response) -> Response:
    """빈 응답이면 원인을 진단해 EmptyResponseError를 던진다.

    - incomplete(출력 토큰 한도, 콘텐츠 필터): 같은 요청을 다시 보내도 결과가 같다 → 재시도 안 함
    - failed, 또는 completed인데 비어 있음: 서버 쪽 일시적 문제일 수 있다 → 1회 재시도
    reasoning 항목만 있는 응답도 비어 있는 것으로 본다 (사용자에게 줄 답도, 실행할 tool도 없다).
    """
    has_tool_call = any(item.type == "function_call" for item in response.output)
    if response.output_text.strip() or has_tool_call:
        return response
    if response.status == "incomplete":
        reason = getattr(response.incomplete_details, "reason", None) or "unknown"
        raise EmptyResponseError(f"incomplete: {reason}", transient=False)
    raise EmptyResponseError(f"status={response.status}", transient=True)


# ==========================
# real: 실제 API 호출 (제공자는 PROVIDERS 표로 고른다)
# ==========================
def _preset() -> ProviderPreset:
    return PROVIDERS[settings.llm_provider]


def _model_name() -> str:
    return settings.llm_model or _preset().default_model


def _client_config() -> tuple[str | None, str | None]:
    """(api_key, base_url). OPENAI_BASE_URL을 직접 지정했으면 프리셋 주소보다 우선한다."""
    return settings.llm_api_key, settings.openai_base_url or _preset().base_url


@lru_cache(maxsize=1)  # 클라이언트는 한 번만 만들어 재사용한다 (기존 코드는 호출할 때마다 새로 만들었다)
def _get_client() -> OpenAI:
    api_key, base_url = _client_config()
    return OpenAI(api_key=api_key, base_url=base_url,
                  timeout=REQUEST_TIMEOUT_SECONDS, max_retries=SDK_MAX_RETRIES)


def _real_response_with_retry(
    input_items: list[dict],
    tools: list[dict] | None,
    instructions: str | None,
) -> Response:
    """실제 호출 + 빈 응답 검사를 한 번의 시도로 묶어 재시도한다. 최종 실패하면 LLMError를 던진다."""
    def attempt() -> Response:
        return check_not_empty(_real_response(input_items, tools, instructions))

    try:
        return call_with_retry(attempt, LLM_RETRY_POLICY, classify_llm_error)
    except Exception as e:
        raise to_llm_error(e) from e


def _real_response(
    input_items: list[dict],
    tools: list[dict] | None,
    instructions: str | None,
) -> Response:
    if _preset().api == "chat_completions":
        return _chat_completions_response(input_items, tools, instructions)

    kwargs = {
        "model": _model_name(),
        "input": input_items,
        "temperature": DEFAULT_TEMPERATURE,
    }
    # 상태는 LangGraph State가 관리하므로 서버에 저장하지 않는다.
    # 단, store 인자 자체를 받지 않는 제공자(Groq)에는 보내지 않는다.
    if _preset().supports_store:
        kwargs["store"] = False
    # 값이 없는 인자는 아예 보내지 않는다 (tools=[]처럼 빈 값을 보내면 API가 거부할 수 있다)
    if tools:
        kwargs["tools"] = tools
    if instructions:
        kwargs["instructions"] = instructions
    # 확인함(2026-12-26, Groq gpt-oss-20b): reasoning 항목을 to_input_items()로 그대로 돌려보내도
    #   store 없이 정상 동작한다. Groq는 include를 지원하지 않으므로 보내지 않는다.
    # TODO(남은 단계 8, OpenAI): OpenAI reasoning 모델 + store=False 조합이면
    #   include=["reasoning.encrypted_content"]가 필요할 수 있다. OpenAI로 전환할 때 확인한다.
    return _get_client().responses.create(**kwargs)


def _chat_completions_response(
    input_items: list[dict],
    tools: list[dict] | None,
    instructions: str | None,
) -> Response:
    """Chat Completions만 지원하는 제공자(Gemini): 보낼 때와 받을 때 형식을 바꾼다."""
    kwargs = {
        "model": _model_name(),
        "messages": chat_adapter.to_chat_messages(input_items, instructions),
        "temperature": DEFAULT_TEMPERATURE,
    }
    if chat_tools := chat_adapter.to_chat_tools(tools):
        kwargs["tools"] = chat_tools
    completion = _get_client().chat.completions.create(**kwargs)
    # 받은 응답을 Responses 형식으로 바꾸고, mock과 같은 방법(model_validate)으로 검증한다
    return _build_response(chat_adapter.to_output_items(completion), tools, model=completion.model,
                           usage=chat_adapter.to_usage(completion))


# ==========================
# mock: API 없이 SDK와 같은 형식의 응답 생성
# ==========================
def _mock_response(
    input_items: list[dict],
    tools: list[dict] | None,
    instructions: str | None,
) -> Response:
    """실제 모델이 하는 판단을 간단한 규칙으로 흉내 낸다.

    ※ 아래의 '날씨' 키워드 규칙은 mock 안에만 있다. 실제 모드에서는 LLM이 스스로 판단한다.
      (기존 챗봇은 이 키워드 규칙이 앱 로직 자체였다. 이제는 '가짜 LLM'의 역할로만 남는다)

    1) 바로 앞 항목이 tool 결과(function_call_output)면 → 결과를 보고 텍스트로 답한다
    2) 사용자가 날씨를 묻고 get_weather tool이 있으면 → function_call 항목을 돌려준다
    3) 그 외 → 일반 텍스트로 답한다
    """
    tool_outputs = _trailing_tool_outputs(input_items)
    if tool_outputs:
        answer = "\n".join(_mock_answer_from_tool_output(o["output"]) for o in tool_outputs)
        return _build_response([_text_item(answer)], tools)

    user_text = _last_user_text(input_items)
    if _has_tool(tools, "get_weather"):
        location = _mock_extract_location(user_text, input_items)
        if location:
            return _build_response([_function_call_item("get_weather", {"location": location})], tools)
        if "날씨" in user_text:
            return _build_response([_text_item("[mock] 어느 지역의 날씨가 궁금하신가요?")], tools)

    return _build_response([_text_item(f"[mock] '{user_text}'에 대한 답변입니다.")], tools)


# ---- mock의 '판단' 규칙 ----
_MOCK_FILLER_WORDS = ("오늘", "지금", "현재", "요즘")


def _mock_extract_location(user_text: str, input_items: list[dict]) -> str | None:
    """'전주 날씨 알려줘' → '전주'. 앞선 tool 결과가 ambiguous였다면 사용자의 답 자체를 지역명으로 본다."""
    if "날씨" in user_text:
        before = user_text.split("날씨")[0]
        words = [w.removesuffix("의") for w in before.split() if w not in _MOCK_FILLER_WORDS]
        return " ".join(w for w in words if w) or None

    # 예: (tool: '중구'는 여러 곳) → 사용자: '부산 중구'
    last_output = _last_tool_output(input_items)
    if last_output and last_output.get("status") == "ambiguous":
        return user_text.strip() or None
    return None


def _mock_answer_from_tool_output(output: str) -> str:
    data = json.loads(output)
    status = data.get("status")
    if status == "ok":
        return (
            f"[mock] {data['location']}의 현재 날씨예요. "
            f"기온 {data['temperature_c']}℃, 습도 {data['humidity_pct']}%, {data['precipitation_type']}, "
            f"1시간 강수량 {data['rain_1h_mm']}mm, 풍속 {data['wind_speed_ms']}m/s "
            f"(기상청 초단기실황 {data['observed_at']} 기준)."
        )
    if status == "ambiguous":
        return (f"[mock] '{data['query']}'은(는) 여러 지역에 있어요: "
                f"{', '.join(data['candidates'])}. 어느 지역인가요?")
    if status == "not_found":
        hint = f" 혹시 {', '.join(data['suggestions'])}을(를) 찾으시나요?" if data.get("suggestions") else ""
        return f"[mock] '{data['query']}' 지역을 찾지 못했어요.{hint}"
    return f"[mock] 날씨 정보를 가져오지 못했어요. ({data.get('message')})"


# ---- input 항목 탐색 helper ----
def _trailing_tool_outputs(input_items: list[dict]) -> list[dict]:
    """리스트 끝에 연속으로 붙어 있는 function_call_output 항목들 (tool을 여러 개 호출했을 수도 있다)."""
    result = []
    for item in reversed(input_items):
        if item.get("type") != "function_call_output":
            break
        result.append(item)
    return list(reversed(result))


def _last_tool_output(input_items: list[dict]) -> dict | None:
    for item in reversed(input_items):
        if item.get("type") == "function_call_output":
            try:
                return json.loads(item["output"])
            except (ValueError, KeyError):
                return None
    return None


def _has_tool(tools: list[dict] | None, name: str) -> bool:
    return any(t.get("name") == name for t in tools or [])


def _last_user_text(input_items: list[dict]) -> str:
    """가장 최근 user 메시지의 텍스트를 찾는다 (content가 문자열이든 파트 리스트든 처리)."""
    for item in reversed(input_items):
        if item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):  # [{"type": "input_text", "text": "..."}] 형식
            return " ".join(p.get("text", "") for p in content if "text" in p)
    return ""


def _new_id(prefix: str) -> str:
    return f"{prefix}_mock_{uuid.uuid4().hex[:12]}"


def _text_item(text: str) -> dict:
    """assistant의 텍스트 답변 항목 (output 안에 type='message'로 들어간다)."""
    return {
        "type": "message",
        "id": _new_id("msg"),
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _function_call_item(name: str, arguments: dict) -> dict:
    """tool 호출 요청 항목. 실제 API처럼 arguments는 dict가 아니라 'JSON 문자열'이다."""
    return {
        "type": "function_call",
        "id": _new_id("fc"),
        "call_id": _new_id("call"),  # tool 결과(function_call_output)를 이 id로 짝지어 돌려보낸다
        "name": name,
        "arguments": json.dumps(arguments, ensure_ascii=False),
        "status": "completed",
    }


def _build_response(output_items: list[dict], tools: list[dict] | None, model: str = "mock",
                    usage: dict | None = None) -> Response:
    """Responses API 응답 형식에 맞는 dict를 만들고, SDK 모델로 검증해서 반환한다.

    model_validate()가 실패하면 실제 응답과 형식이 다르다는 뜻이다.
    그래서 mock과 Gemini 변환 결과가 실제 Responses 응답과 '모양이 같다'는 것을 SDK가 대신 보장해 준다.
    """
    data = {
        "id": _new_id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "model": model,
        "status": "completed",
        "output": output_items,
        "tools": tools or [],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    if usage:  # Gemini 변환 결과에만 있다. mock은 토큰을 쓰지 않으므로 넣지 않는다
        data["usage"] = usage
    return Response.model_validate(data)
