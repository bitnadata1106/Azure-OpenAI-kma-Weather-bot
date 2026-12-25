"""
CLI 진입점: 터미널에서 날씨 AI Agent와 대화한다.

    .venv/bin/python main.py            # 기본: LLM_MODE=mock
    DEBUG=1 .venv/bin/python main.py    # 노드/엣지/tool 흐름 로그 같이 보기

기존 main.py는 generate_chat_response()를 직접 호출했다.
이제는 질문을 그래프에 넣기만 하고, LLM 호출과 tool 실행 순서는 그래프가 정한다.
"""

from langgraph.errors import GraphRecursionError

from common.retry import RetryEvent, set_retry_notifier
from config.settings import settings, setup_logging
from graph import ask, new_chat_graph
from services.openai_service import LLMError

EXIT_WORDS = {"그만", "그만해", "종료", "끝", "stop", "exit", "quit"}


def print_retry_notice(event: RetryEvent) -> None:
    """재시도 중 간단한 진행 안내. 오류 내용은 로그에 남기고, 화면에는 기다려 달라는 말만 보여 준다."""
    print(f"   ⏳ {event.name} 응답이 원활하지 않아 다시 시도하는 중이에요... "
          f"({event.attempt}/{event.max_retries})")


def main():
    setup_logging()
    set_retry_notifier(print_retry_notice)
    graph = new_chat_graph()

    print(f"🌦️ 기상청 날씨 AI Agent입니다. (LLM_MODE={settings.llm_mode})")
    print("예: '전주 날씨 알려줘', '부산 중구 날씨 어때?'  /  종료: '그만'")
    print("-" * 50)

    while True:
        try:
            user_input = input("user: ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl+D / Ctrl+C로도 깔끔하게 종료
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in EXIT_WORDS:
            break

        try:
            answer = ask(graph, user_input, thread_id="cli")
        except GraphRecursionError:
            answer = "처리 단계가 너무 많아 중단했어요. 질문을 바꿔서 다시 시도해 주세요."
        except LLMError as e:
            # LLM 쪽 최종 실패. 기상청 오류는 예외가 아니라 tool 결과(status: error)로 LLM에 전달되어
            # LLM이 '기상청 API 요청 실패'라고 답한다. 그래서 두 오류는 문구로 구분된다.
            answer = str(e)

        print("bot:", answer)
        print("-" * 50)

    print("대화를 종료합니다.")


if __name__ == "__main__":
    main()
