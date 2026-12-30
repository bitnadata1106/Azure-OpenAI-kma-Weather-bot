"""
Streamlit UI: 브라우저에서 날씨 AI Agent와 대화한다.

    .venv/bin/streamlit run app.py
    DEBUG=1 .venv/bin/streamlit run app.py    # 터미널에 노드/엣지/tool 흐름 로그도 출력

main.py(CLI)와 같은 그래프를 쓴다. 화면은 질문을 그래프에 넣고 결과를 보여 주기만 한다.
- 탭 두 개가 같은 대화를 다르게 보여 준다.
  - 💬 채팅: 사용자 화면. 채팅과 결과(답변 + 날씨 카드)만 보여 준다. tool, Agent 흐름은 숨긴다.
  - 🛠️ 개발자 화면: LLM 설정, 대화 ID, State 크기, 질문마다 tool 호출(인자, 결과)을 보여 준다.
- 대화 기억: 그래프 하나를 모든 세션이 같이 쓰고, 세션마다 다른 thread_id로 State를 나눈다.
- 화면 기록: st.session_state.messages. 그래프 State에는 tool 항목까지 다 있어서, 화면용 기록을 따로 둔다.
- 디자인: 색은 .streamlit/config.toml의 theme, 모양(둥근 말풍선, 날씨 카드)은 아래 CSS.

기존 streamlit_app.py는 음성(STT/TTS) 챗봇이었고, 없는 모듈(audio_stt, chatbot, audio_tts)을 import해서 동작하지 않았다.
지금은 텍스트 채팅만 지원한다.
"""

import uuid

import streamlit as st
from langgraph.errors import GraphRecursionError

from common.retry import RetryEvent, set_retry_notifier
from config.settings import settings, setup_logging
from graph import MESSAGES_LIMIT, ToolTrace, ask_turn, new_chat_graph, saved_items, trim_to_recent_messages
from services.openai_service import LLMError, describe_llm
from ui.weather_card import weather_card_html, weather_results

EXAMPLE_QUESTIONS = ("전주 날씨 알려줘", "중구 날씨 어때?", "서귀포 성산읍 지금 비 와?")

USER_AVATAR = "🐰"
BOT_AVATAR = "🌤️"

STATUS_ICON = {"ok": "✅", "ambiguous": "❓", "not_found": "🔍", "error": "⚠️"}

PASTEL_CSS = """
<style>
/* 말풍선: 둥글고 부드럽게 */
[data-testid="stChatMessage"] {
    border-radius: 22px;
    padding: 0.8rem 1rem;
    box-shadow: 0 2px 10px rgba(180, 160, 200, 0.15);
}
/* 탭 글자 */
button[data-baseweb="tab"] p { font-size: 1.05rem; }
/* 날씨 카드 */
.weather-card {
    background: linear-gradient(135deg, #DDF0FF 0%, #F1E6FF 55%, #FFE6EF 100%);
    border-radius: 24px;
    padding: 1rem 1.2rem;
    margin: 0.2rem 0 0.8rem 0;
    box-shadow: 0 4px 14px rgba(170, 150, 210, 0.22);
    color: #4A4458;
}
.weather-card .top { display: flex; align-items: center; gap: 0.8rem; }
.weather-card .emoji { font-size: 2.6rem; line-height: 1; }
.weather-card .place { font-weight: 700; font-size: 1.05rem; }
.weather-card .temp { font-size: 1.7rem; font-weight: 800; color: #6B5B95; }
.weather-card .chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.7rem; }
.weather-card .chip {
    background: rgba(255, 255, 255, 0.75);
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.88rem;
}
.weather-card .time { margin-top: 0.5rem; font-size: 0.78rem; color: #8A80A0; }
.hero { text-align: center; margin-bottom: 0.4rem; }
.hero .emojis { font-size: 2rem; letter-spacing: 0.4rem; }
.hero .sub { color: #8A80A0; font-size: 0.95rem; }
</style>
"""


# ==========================
# 그래프와 세션 상태
# ==========================
@st.cache_resource  # 앱 프로세스에 하나만 만든다. 질문할 때마다 새로 만들면 대화 기억(checkpointer)이 사라진다
def get_graph():
    setup_logging()
    return new_chat_graph()


def init_session() -> None:
    if "thread_id" not in st.session_state:
        start_new_chat()


def start_new_chat() -> None:
    """새 thread_id를 받으면 그래프 입장에서는 처음 보는 대화가 된다 (이전 State는 쓰이지 않는다)."""
    st.session_state.thread_id = f"web-{uuid.uuid4().hex[:12]}"
    st.session_state.messages = []


def queue_question(text: str) -> None:
    """예시 버튼 콜백: 다음 실행에서 이 질문을 입력한 것처럼 처리한다."""
    st.session_state.pending_question = text


# ==========================
# 💬 채팅 탭
# ==========================
def render_chat_message(message: dict) -> None:
    avatar = USER_AVATAR if message["role"] == "user" else BOT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        render_chat_body(message)


def render_chat_body(message: dict) -> None:
    """답변과 날씨 카드만. tool 이름이나 인자는 보여 주지 않는다."""
    for result in weather_results(message.get("tool_traces", [])):
        st.markdown(weather_card_html(result), unsafe_allow_html=True)
    if message.get("error"):
        st.error(message["content"], icon="🥺")
    else:
        st.markdown(message["content"])


def render_hero() -> None:
    st.markdown(
        '<div class="hero"><div class="emojis">☀️🌧️⛄🌈</div>'
        '<div class="sub">궁금한 동네 날씨를 물어보세요. 기상청 실황으로 알려 드려요!</div></div>',
        unsafe_allow_html=True,
    )


# ==========================
# 🛠️ 개발자 화면 탭
# ==========================
def render_developer_tab() -> None:
    items = saved_items(get_graph(), st.session_state.thread_id)
    # 모델 이름은 길어서(예: groq · openai/gpt-oss-20b) metric 칸에 넣으면 잘린다 → 글자 줄로 보여 준다
    st.markdown(f"**LLM:** `{describe_llm()}`")
    col1, col2 = st.columns(2)
    col1.metric("State 항목", len(items))
    col2.metric(f"LLM에 보낼 항목 (최근 {MESSAGES_LIMIT}개 메시지)", len(trim_to_recent_messages(items)))
    st.caption(f"대화 ID(thread_id): `{st.session_state.thread_id}`")
    if settings.llm_mode != "real":
        st.caption("mock 모드: 실제 LLM 대신 규칙으로 흉내 낸 응답입니다. 기상청 API는 실제로 호출합니다.")

    st.divider()
    if not st.session_state.messages:
        st.info("채팅 탭에서 질문하면 여기에 질문별 Agent 흐름이 표시됩니다.")
    for message in st.session_state.messages:
        render_developer_message(message)


def render_developer_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        if message.get("tool_traces"):
            render_tool_traces(message["tool_traces"])


def render_tool_traces(traces: list[ToolTrace]) -> None:
    with st.expander(f"🔧 Agent 흐름: tool 호출 {len(traces)}회"):
        for number, trace in enumerate(traces, start=1):
            status = trace.result.get("status") if isinstance(trace.result, dict) else None
            st.markdown(f"**{number}. `{trace.name}`** {STATUS_ICON.get(status, '')} `{status or '결과 없음'}`")
            st.caption("LLM이 만든 인자 (function_call.arguments)")
            st.json(trace.arguments)
            st.caption("tool 결과 (function_call_output.output)")
            st.json(trace.result if trace.result is not None else {})


# ==========================
# 사이드바
# ==========================
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### 🌈 날씨 친구")
        st.button("🧹 새 대화", on_click=start_new_chat, width="stretch")
        st.markdown("#### 💡 이렇게 물어보세요")
        for question in EXAMPLE_QUESTIONS:
            st.button(question, on_click=queue_question, args=(question,), width="stretch")


# ==========================
# 질문 처리
# ==========================
def retry_notice(event: RetryEvent) -> str:
    return f"⏳ {event.name} 응답이 원활하지 않아 다시 시도하는 중이에요... ({event.attempt}/{event.max_retries})"


def answer_question(question: str) -> dict:
    """그래프를 실행하고 화면 기록에 넣을 assistant 메시지를 만든다. 진행 상황은 st.status로 보여 준다."""
    with st.status("☁️ 날씨를 살펴보는 중이에요...", expanded=False) as status:
        def show_retry(event: RetryEvent) -> None:
            # 제목은 재시도 중임을 바로 알리고, 칸 안의 기록은 완료된 뒤에도 남겨 무슨 일이 있었는지 볼 수 있게 한다
            status.update(label=retry_notice(event), state="running", expanded=True)
            status.write(retry_notice(event))

        # 이 세션의 실행 흐름에만 등록된다 (common/retry.py의 ContextVar). 다른 사용자 화면에는 뜨지 않는다
        set_retry_notifier(show_retry)
        try:
            turn = ask_turn(get_graph(), question, thread_id=st.session_state.thread_id)
        except LLMError as e:
            # LLM 쪽 최종 실패. 기상청 오류는 예외가 아니라 tool 결과로 LLM에 전달되어 답변 안에서 안내된다.
            status.update(label="답변하지 못했어요", state="error")
            return {"role": "assistant", "content": str(e), "error": True}
        except GraphRecursionError:
            status.update(label="답변하지 못했어요", state="error")
            return {"role": "assistant", "error": True,
                    "content": "처리 단계가 너무 많아 중단했어요. 질문을 바꿔서 다시 시도해 주세요."}
        finally:
            set_retry_notifier(None)

        status.update(label="✨ 답변 완료", state="complete")
    return {"role": "assistant", "content": turn.answer or "(빈 답변)", "tool_traces": turn.tool_traces}


def main() -> None:
    st.set_page_config(page_title="기상청 날씨 AI Agent", page_icon="🌤️", layout="centered")
    st.markdown(PASTEL_CSS, unsafe_allow_html=True)
    init_session()
    render_sidebar()

    st.title("🌤️ 기상청 날씨 AI Agent")
    chat_tab, developer_tab = st.tabs(["💬 채팅", "🛠️ 개발자 화면"])

    # 입력창은 탭 밖(화면 아래)에 하나만 둔다. 두 탭이 같은 대화를 보여 주기 때문이다.
    question = st.chat_input("예: 전주 날씨 알려줘 🌷") or st.session_state.pop("pending_question", None)

    with chat_tab:
        if not st.session_state.messages and not question:
            render_hero()
        for message in st.session_state.messages:
            render_chat_message(message)

        if question:
            user_message = {"role": "user", "content": question}
            st.session_state.messages.append(user_message)
            render_chat_message(user_message)
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                assistant_message = answer_question(question)
                render_chat_body(assistant_message)
            st.session_state.messages.append(assistant_message)

    # 질문 처리가 끝난 뒤에 그려서, 방금 질문까지 개발자 화면에 나오게 한다
    with developer_tab:
        render_developer_tab()


main()
