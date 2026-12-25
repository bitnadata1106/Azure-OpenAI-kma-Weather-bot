"""
CLI 진입점: 터미널에서 날씨 AI Agent와 대화한다.

    .venv/bin/python main.py            # 기본: LLM_MODE=mock
    DEBUG=1 .venv/bin/python main.py    # 노드/엣지/tool 흐름 로그 같이 보기

기존 main.py는 generate_chat_response()를 직접 호출했다.
이제는 질문을 그래프에 넣기만 하고, LLM 호출과 tool 실행 순서는 그래프가 정한다.
"""

from langgraph.errors import GraphRecursionError

from config.settings import settings, setup_logging
from graph import ask, new_chat_graph

EXIT_WORDS = {"그만", "그만해", "종료", "끝", "stop", "exit", "quit"}


def main():
    setup_logging()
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

        print("bot:", answer)
        print("-" * 50)

    print("대화를 종료합니다.")


if __name__ == "__main__":
    main()
