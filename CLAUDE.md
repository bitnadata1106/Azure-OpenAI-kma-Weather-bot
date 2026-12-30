# CLAUDE.md — Weather AI Agent 리팩터링 지침

이 파일은 이 레포에서 작업할 때 항상 따르는 기준이다. 아래 내용과 충돌하는 요청이 오면 먼저 확인한다.

## 1. 프로젝트 목표
- AI Agent를 새로 하나 만드는 실습이 아니다. **기존 Azure OpenAI 날씨 챗봇(키워드 if문 + 프롬프트 주입 방식)을 최신 OpenAI SDK와 LangGraph 기반 AI Agent로 바꾸는 리팩터링 프로젝트**다.
- 바뀌기 전과 후를 비교해 설명할 수 있어야 한다. 기존 로직을 없앨 때는 무엇이 무엇으로 바뀌었는지 커밋 메시지나 README에 남긴다.
  - 예: `"날씨" in user_input` + `extract_location()` 분기 → LLM의 Function Calling이 tool 호출 여부와 인자를 결정

## 2. 작업 범위
- 사용자는 교육 보조강사 인터뷰를 준비하고 있다. 기술 원리 설명과 학습은 **Claude 채팅창에서 따로** 한다.
- **Claude Code는 개발에 집중한다.** 긴 이론 설명은 하지 않는다.
- 대신 코드는 설명하고 디버깅하기 쉽게 쓴다.
  - 단계마다 함수를 작게 나누고, 이름만 봐도 역할을 알 수 있게 짓는다.
  - 주석은 "왜 이렇게 했는지"를 한국어로 짧게 쓴다.
  - 실행 흐름을 따라갈 수 있게 로그를 남긴다. 예: 노드 진입, tool 호출 인자, tool 결과. `DEBUG` 환경변수로 켜고 끈다.

## 3. 역할 분리 (핵심 원칙)
| 계층 | 담당 | 위치 |
|---|---|---|
| **OpenAI SDK** | LLM 호출(Responses API), `tools` 스키마 전달, `function_call` 응답 받기 | `services/openai_service.py` |
| **LangGraph** | 전체 실행 흐름: LLM 노드 → tool 필요 여부 판단 → Tool 노드 → 다시 LLM | `graph.py`, `state.py` |
| **Tool** | 실제 외부 작업(기상청 API) 수행. LLM이나 그래프는 모름 | `tools/weather_tool.py` |

- `openai_service.py`는 LangGraph를 import하지 않는다. `graph.py`는 OpenAI 클라이언트를 직접 만들지 않고 service를 통해서만 호출한다.
- Tool 함수는 순수 Python 함수로 두고, 따로 떼어서 테스트할 수 있게 한다.
- LLM 호출은 `langchain_openai` 래퍼 대신 **OpenAI SDK를 직접** 쓴다. 두 기술의 경계를 보여주는 것이 목적이다.

## 4. 목표 디렉터리 구조
```
├── app.py                  # Streamlit UI (💬 채팅 탭 / 🛠️ 개발자 화면 탭)
├── ui/weather_card.py      # 채팅 탭 날씨 카드 (순수 함수)
├── .streamlit/config.toml  # 파스텔톤 테마
├── main.py                 # CLI 진입점: 그래프 실행 루프
├── graph.py                # LangGraph StateGraph 정의 (노드, 엣지, 조건부 라우팅)
├── state.py                # AgentState (Responses API input 항목 리스트 등) 정의
├── tools/
│   ├── __init__.py         # TOOLS 레지스트리(이름→함수), TOOL_SCHEMAS export
│   ├── weather_tool.py     # get_weather tool + 스키마, 기상청 초단기실황 호출
│   └── location_resolver.py # 지역명 → 격자(nx, ny). data/kma_grid.csv 조회
├── data/
│   ├── 기상청41_..._격자_위경도(YYMM).xlsx  # 기상청 공식 격자 원본
│   └── kma_grid.csv        # 실행할 때 쓰는 CSV (scripts/build_grid_csv.py로 생성)
├── scripts/
│   └── build_grid_csv.py   # xlsx → csv 변환 (데이터 갱신할 때만 실행, openpyxl 필요)
├── services/
│   ├── __init__.py
│   └── openai_service.py   # 클라이언트 생성, responses.create 호출 (mock/real)
├── common/
│   └── retry.py            # 공통 재시도 (LLM, 기상청이 같이 씀)
├── config/
│   └── settings.py         # .env 로드, 설정값을 한 곳에서 관리
├── tests/                  # pytest (외부 API는 mock)
├── .env.example            # 키 이름만 담은 템플릿 (커밋함)
├── .env                    # 실제 키 (커밋 금지, .gitignore에 포함)
├── .gitignore
├── requirements.txt
└── README.md
```

### 기존 파일 이관 계획
| 기존 | 이관 후 |
|---|---|
| `generate_chat_response.py` | **대체됨**: `services/openai_service.py`(호출 부분) + `graph.py`(흐름)으로 나눴다. 전역 `messages`는 `state.py`의 State와 checkpointer(`InMemorySaver`, thread_id별)로 바꿨다. 기존 파일은 `notebooks/`로 옮겼다 (git 추적 제외, 로컬 보관) |
| `weather_api.py` | **완료**: `git mv`로 `tools/weather_tool.py`로 옮겼다 |
| `weather_location.py`, 중복된 `LOCATION_COORDS` | **대체됨**: 9개 도시 딕셔너리 대신 기상청 공식 격자 파일로 전국 지역을 조회한다 (`tools/location_resolver.py`). 기존 파일은 `notebooks/`로 옮겼다 (git 추적 제외, 로컬 보관) |
| `main.py` | **완료**: 그래프를 실행하는 CLI로 다시 작성했다 |
| `streamlit_app.py` | **완료**: `git mv`로 `app.py`로 옮기고 다시 작성했다. 기존 음성(STT/TTS) 기능은 모듈이 없고 Azure 구독이 끝나 빼고, 텍스트 채팅만 지원한다 (2026-12-26 사용자 결정) |
| `audio.py`, `notebooks/`, `*.wav`, `*.mp3` | **결정됨**: `.gitignore`로 git 추적에서만 뺐다. 로컬 파일은 그대로 보관한다 |
| `assistant_runner.py` | 빈 파일. 삭제 후보 (삭제 전에 사용자에게 확인) |

- 파일 이동은 `git mv`로 해서 히스토리를 남긴다.
- **사용자 확인 없이 파일을 삭제하지 않는다.**

## 개발 환경
- 가상환경: `.venv/` (Python 3.11). 활성화는 `source .venv/bin/activate`
- 패키지 설치: `.venv/bin/pip install -r requirements.txt`

## 5. 구현 순서
각 단계가 끝나면 실행해서 확인한 뒤 다음 단계로 간다.
**완료 (MVP)**: 구조 정리와 설정 → OpenAI SDK 호출(mock) → Function Calling → LangGraph StateGraph → Tool 실행과 결과 반환 → 최근 6개 메시지 제한 → README

**남은 단계** (2026-12-25에 순서를 다시 정함. Streamlit은 맨 마지막)
1. **pytest 작성과 실행**: 지역 조회, 날씨 Tool, service, 그래프. mock만 쓰고 네트워크는 막는다
2. **제공자 선택과 Gemini 어댑터**: `LLM_PROVIDER=groq|gemini|openai`. 그래프와 tool은 바꾸지 않는다
3. **Groq/Gemini 실제 연결**: service 단독으로 단순 호출
4. **Tool Calling 왕복 검증**: service 단독으로 function_call → 실행 → function_call_output → 최종 답변
5. **LangGraph 통합 테스트**: 실제 LLM으로 그래프 전체 실행 (`pytest -m real`)
6. **오류 분석과 README 업데이트**
   - **재시도 정책 (완료, 2026-12-26 사용자 결정)**: 아래 9절. Streamlit에서는 `set_retry_notifier`로 재시도 안내를 화면에 연결한다.
7. **Streamlit UI** (`app.py`) — 완료
   - 그래프는 `st.cache_resource`로 하나만 만들고, 세션마다 `thread_id`를 다르게 준다. '새 대화'는 새 thread_id.
   - 탭 2개가 같은 대화를 보여 준다 (2026-12-26 사용자 결정). 입력창은 탭 밖에 하나.
     - 💬 채팅: 채팅과 결과(답변 + 날씨 카드)만. tool, Agent 흐름은 보여 주지 않는다.
     - 🛠️ 개발자 화면: LLM 설정, thread_id, State 항목 수 / LLM에 보낼 항목 수, 질문마다 tool 호출(인자, 결과 status) (`graph.ask_turn()` → `ToolTrace`).
   - 디자인: 파스텔톤, 둥근 말풍선 (`.streamlit/config.toml` 테마 + `app.py`의 CSS). 날씨 카드 이모지는 실제 값(강수 형태, 기온)으로만 고르고, 하늘 상태를 뜻하는 ☀️ 등은 쓰지 않는다 (데이터에 없음).
   - 재시도 안내는 `st.status`에 띄운다. 안내 함수는 `ContextVar`라서 세션끼리 섞이지 않는다.
   - 화면 테스트는 `streamlit.testing.v1.AppTest` (`tests/test_app.py`).
8. (선택) **OpenAI로 전환**: 유료 키가 있을 때만

## 6. 규칙
- Python 3.10+. 의존성은 `requirements.txt`에 적고, 핵심 패키지는 버전 하한을 명시한다 (`openai`, `langgraph`, `python-dotenv`, `requests`, `pytest`, `streamlit`).
- 환경변수 이름은 아래와 같다. 이름을 바꿔야 하면 먼저 사용자에게 알린다.
  - LLM: `LLM_MODE`, `LLM_PROVIDER`, `LLM_MODEL`(선택), `OPENAI_API_KEY` / `GROQ_API_KEY` / `GEMINI_API_KEY`, `OPENAI_BASE_URL`(선택)
    (2026-12-26: `OPENAI_MODEL` → `LLM_MODEL`로 변경, 제공자별 키 추가. 사용자 결정)
  - 기상청: `WEATHER_API_KEY`, `GET_KOREA_WEATHER` (기존 이름 유지)
- `.env`와 API 키는 절대 커밋하지 않는다.
  - 커밋 전에 `git diff --cached`로 `.env.example`의 값이 모두 비어 있는지 확인한다. (2026-12-25에 `.env.example`에 들어간 기상청 키가 push돼서, 키를 재발급하고 히스토리를 다시 썼다)

## 7. LLM 연결 방식 (Azure 관련 규칙을 대체)
- **Azure OpenAI는 더 이상 쓰지 않는다** (구독 종료). 일반 `OpenAI` 클라이언트를 쓴다.
- `LLM_MODE=mock|real`로 전환한다. **기본값은 `mock`**이다.
- **Responses API**(`client.responses.create`)를 기준 형식으로 쓴다. 공식 문서가 새 프로젝트에 Responses를 권장한다. Chat Completions는 Gemini 어댑터 안에서만 쓴다 (State와 그래프는 항상 Responses 형식).
  - tool 정의: `{"type": "function", "name", "description", "parameters", "strict"}` (Chat Completions처럼 `function` 아래로 한 번 더 감싸지 않는다)
  - tool 호출 요청: `response.output` 안의 `type: "function_call"` 항목 (`call_id`, `name`, `arguments`(JSON 문자열))
  - tool 결과 반환: `{"type": "function_call_output", "call_id", "output"(문자열)}`
  - 최종 텍스트: `response.output_text`
- **상태는 직접 관리한다 (`store=False`, store를 지원하지 않는 제공자에는 보내지 않음).** `previous_response_id`는 쓰지 않는다.
  - 대화 내역(input 항목 리스트)은 LangGraph State가 가진다. 매번 전체 리스트를 `input`으로 보낸다.
  - 응답을 받으면 `response.output` 항목을 **전부** State에 추가한다. reasoning 모델의 reasoning 항목도 함께 돌려보내야 하기 때문이다.
  - **LLM에는 최근 6개 메시지만 보낸다** (`graph.py`의 `MESSAGES_LIMIT`, 기존 코드의 `messages_limit = 6`). user/assistant 텍스트 메시지만 세고, 항상 user 메시지(턴 시작) 앞에서 잘라 `function_call`과 `function_call_output`의 짝이 깨지지 않게 한다. State는 지우지 않는다. `operator.add` reducer는 이어 붙이기만 하기 때문이다.
- mock 응답은 실제 SDK 응답과 **같은 형식**으로 만든다. `Response.model_validate()`로 검증해서, real로 바꿀 때 그래프와 tool 코드를 고치지 않아도 되게 한다.
- mock/real, 제공자 분기는 **`services/` 안에만** 둔다 (`openai_service.py`에서 분기, 변환은 `chat_completions_adapter.py`). `graph.py`와 tool은 지금이 어느 모드인지 몰라야 한다.
- 기상청 API는 개발 중에도 **실제로 호출**한다. 단, pytest에서는 mock을 쓴다.
- mock의 '날씨' 키워드 규칙은 가짜 LLM의 판단을 흉내 내는 용도다. `openai_service.py`의 mock 안에만 둔다.
- 실제 LLM 호출은 남은 단계 3부터 한다. 그 전에는 `LLM_MODE=real`로 실행하지 않는다.
- **제공자**: `LLM_MODE=real`일 때 `LLM_PROVIDER=openai|groq|gemini`로 고른다. 경로는 `mock → groq / gemini → openai`.
  - **답변 규칙** (2026-12-26 사용자 요청): 기상 정보는 tool 결과에 있는 항목만 말하고 지어내지 않는다 (예: 하늘 상태, 미세먼지, 예보). 날씨에 어울리는 따뜻한 말은 창의적으로 해도 된다. `graph.SYSTEM_PROMPT`에 둘을 나눠 적었다. temperature는 0.3을 유지한다 (답변 전체에 하나만 적용되므로 구분은 프롬프트로 한다).
  - **실제 LLM은 Groq를 쓴다** (2026-12-26 사용자 결정). Gemini는 서버 과부하로 응답이 매우 느려 되도록 쓰지 않는다. 어댑터와 프리셋은 선택지로 남겨 둔다. 실제 호출 검증과 Streamlit 개발도 Groq 기준으로 한다.
  - 제공자별 주소, 기본 모델, API 방식, store 지원 여부는 `services/openai_service.py`의 `PROVIDERS` 표 한 곳에 둔다. 모든 제공자는 같은 `OpenAI` 클라이언트를 쓰고 `base_url`만 다르다.
  - openai: Responses API, `store=False`를 보낸다.
  - groq: Responses API를 그대로 쓴다. `store`, `include`, `previous_response_id`는 미지원이라 보내지 않는다.
  - gemini: OpenAI 호환 엔드포인트가 Chat Completions만 지원한다. `services/chat_completions_adapter.py`(순수 변환 함수)가 보낼 때 Chat 형식으로, 받을 때 Responses 형식으로 바꾸고, `_build_response()`로 검증한다. 그래프는 Gemini 응답도 똑같은 `Response`로 받는다.
  - 기본 모델: 2026-12-26에 `models.list()`로 `openai/gpt-oss-20b`(Groq), `gemini-flash-latest`(Gemini)가 실제로 있는 것을 확인했다.
  - Groq 특성 (남은 단계 3 확인): gpt-oss는 추론 모델이라 응답 output에 `reasoning` 항목이 함께 온다. `temperature`는 허용한다.
  - **Gemini는 보류 중**이다 (2026-12-26). 모델 목록 조회는 되고, 어댑터를 거친 단순 생성 요청 1회도 성공했다(output `['message']`). 하지만 응답까지 949.9초가 걸렸다(당시 SDK 기본 timeout 600초, 재시도 2회 → 1차 시도가 600초에 끊기고 재시도가 성공한 것으로 추정).
    - **원인: Gemini 서버 과부하** (2026-12-26 진단, 재시도 없이 3회 호출). ① 같은 요청: 60초 timeout ② `reasoning_effort="none"`: 0.4초 만에 HTTP 400 ("Thinking level MINIMAL is not supported") → 네트워크·키는 정상, 생성만 느림 ③ `reasoning_effort="low"`: 43.4초 뒤 HTTP 503 "This model is currently experiencing high demand". 요청 형식 문제는 아니다.
    - `gemini-flash-latest`는 생각 단계(thinking level)를 쓰는 모델이고 `none`(MINIMAL)은 거부한다.
    - 지금 설정(15초, 재시도 1회)에서는 같은 상황이면 약 31초 뒤 `LLMError`로 끝난다. 다른 고정 모델(flash-lite 계열) 시험은 아직 안 했다.
    - `usage: None`이었던 것은 어댑터가 usage를 옮기지 않았기 때문이다 → `to_usage()`로 해결 (`cache_write_tokens`는 SDK 필수 항목이라 0으로 채움).
  - 클라이언트 설정: timeout 15초, SDK 재시도 끔(`max_retries=0`). 재시도는 `common/retry.py`로 직접 한다 (9절). SDK 기본값은 600초, 2회다.
  - 무료 한도가 작아서(Groq gpt-oss 10 RPM / 100 RPD) 실제 호출은 최소한으로 하고, 호출 횟수를 기록한다.
  - pytest에서 실제 LLM을 부르는 테스트는 `@pytest.mark.real`로 표시한다. 기본 실행에서는 제외한다.

## 8. 지역 조회 (get_weather)
- 기상청 초단기실황 API는 격자 좌표만 받는다. 지역명은 기상청 공식 격자 파일(`data/kma_grid.csv`)에서 찾아 좌표로 바꾼다.
- tool은 예외를 던지지 않고 항상 dict를 반환한다. `status`는 `ok` / `ambiguous`(candidates) / `not_found`(suggestions) / `error`(message) 중 하나다.
- `ambiguous`면 LLM이 사용자에게 되묻는다. 이 판단은 tool이 아니라 LLM 몫이다.
- 격자 파일을 갱신할 때는 새 xlsx를 `data/`에 넣고 `scripts/build_grid_csv.py`를 실행한다.
- 커밋은 사용자가 요청할 때만 한다. 작업 브랜치는 `aiagent`다.

## 9. 재시도 정책 (2026-12-26 사용자 결정)
- 공통 (`common/retry.py`): 지수형 대기(1초 → 2초), Retry-After 우선(`retry-after-ms`도 읽음), **최대 대기 5초**(Retry-After가 더 길면 재시도하지 않고 바로 실패). 재시도마다 횟수와 오류 유형을 WARNING 로그로 남긴다. 예외 메시지(`str(e)`)는 로그에 넣지 않는다 (키 노출 방지).
- SDK 내장 재시도는 끈다. 재시도가 두 군데서 겹치면 실제 횟수를 알 수 없다.
- LLM (`services/openai_service.py`): timeout 15초, 재시도 1회.
  - 대상: timeout, 연결 오류, HTTP 408/429/500/502/503/504
  - 제외: 400/401/403/404/422 등 (모델명, 요청 스키마, 인증, 권한)
  - 빈 응답(텍스트도 function_call도 없음): `incomplete`(토큰 한도, 필터)는 재시도 안 함, `completed`인데 비었거나 `failed`면 1회 재시도
  - 최종 실패는 `LLMError`(kind + 사용자 안내 문구)로 바꿔 던진다. 진입점(main.py, app.py)은 `LLMError`만 잡는다.
- 기상청 (`tools/weather_tool.py`): timeout (연결 3초, 읽기 7초), 재시도 2회.
  - 대상: Timeout, ConnectionError, HTTP 408/429/500/502/503/504, resultCode 02/04/05
  - 제외: HTTP 400/401/403/404, 비JSON 응답(키 오류), resultCode 03/10/11/20/22/30/31 등
  - 최종 실패도 예외가 아니라 tool 결과 `status: error`로 LLM에 넘긴다. 일시적 오류면 메시지 끝에 "잠시 후 다시 시도해 주세요"를 붙인다.
- 사용자 안내: 재시도 중에는 `set_retry_notifier`로 등록한 함수가 짧게 알린다. 최종 실패 문구는 LLM은 `[LLM 오류]`, 기상청은 `기상청 API ...`로 시작해 구분한다. 잘못된 입력(ambiguous, not_found)은 재시도 없이 LLM이 입력을 고쳐 달라고 안내한다.
- pytest는 `retry_sleeps` fixture(autouse)로 실제로 기다리지 않고 대기 시간만 기록한다.
