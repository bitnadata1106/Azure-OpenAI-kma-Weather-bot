# 🌦️ 기상청 날씨 AI Agent
### From Keyword Chatbot to Tool-Calling Agent
> 사용자가 날씨를 물으면 LLM이 직접 날씨 tool 호출을 요청하고, LangGraph가 tool 실행과 답변 생성을 이어 주는 기상청 날씨 AI Agent입니다.

수업에서 만든 Azure 날씨 챗봇을 혼자 리팩터링한 개인 프로젝트입니다.
LLM 호출(OpenAI SDK), 실행 흐름(LangGraph), 외부 API 호출(Tool)을 나누는 구조를 중심으로 정리했습니다.

<br>

## 1. Project Overview

- **문제:** Azure 날씨 챗봇은 질문에 "날씨"라는 단어와 9개 도시 이름이 함께 있어야만 기상청 API를 호출했습니다.
- **행동:** LLM 호출은 OpenAI SDK, 실행 흐름은 LangGraph, 기상청 API 호출은 Tool로 역할을 나눴습니다.
- **결과:** **LLM의 tool 요청 → 함수 실행 → 결과 반환 → 최종 답변으로 이어지는 Agent 흐름**을 만들었습니다.

```text
user: 전주 날씨 알려줘
      [tool] get_weather({"location":"전주"}) → status: ok, 기온 -4.3, 습도 64
bot:  전주(전북특별자치도 전주시)의 현재 날씨는 다음과 같습니다.
      - 기온: -4.3 °C
      - 습도: 64 %
      - 강수형태: 강수 없음 ...
      현재 관측 시각은 2026년 12월 26일 00:00입니다.
```
실제 LLM(Groq `openai/gpt-oss-20b`)과 실제 기상청 API로 실행한 결과입니다. 답변의 수치는 모두 tool 결과와 같습니다.

| 💬 채팅 탭 | 🛠️ 개발자 화면 탭 |
|---|---|
| ![채팅 탭](./assets/streamlit_chat.png) | ![개발자 화면 탭](./assets/streamlit_developer.png) |

Streamlit 화면은 탭 두 개로 같은 대화를 보여 줍니다. 채팅 탭에는 답변과 날씨 카드만, 개발자 화면 탭에는 LLM이 만든 tool 인자와 tool 결과를 질문마다 보여 줍니다.

### Project Goal
* 키워드 if문 대신 LLM이 날씨 조회 여부와 지역명을 판단하는 Agent 만들기
* LLM 호출, 실행 흐름, 외부 API 호출의 역할을 계층별로 나누기
* 9개 도시 대신 전국 시도·시군구·읍면동 날씨 조회하기
* Responses API의 `function_call` → `function_call_output` 흐름을 LangGraph 노드로 구현하기
* 같은 OpenAI SDK 코드에서 `base_url`만 바꿔 mock, Groq, Gemini, OpenAI를 고를 수 있게 만들기
* tool 실패를 예외 대신 결과로 돌려주고, 실행 흐름을 `DEBUG` 로그와 테스트로 따라갈 수 있게 만들기

<br>

## 2. Before / After

`GPT 단독 챗봇 → Azure 날씨 챗봇 → 날씨 AI Agent`

| 구분 | Before: Azure 날씨 챗봇 | After: 날씨 AI Agent |
|---|---|---|
| LLM 연결 | Azure OpenAI, Chat Completions | OpenAI SDK, Responses API |
| 날씨 조회 판단 | `if "날씨" in user_input` | LLM의 `function_call` 요청 |
| 실행 흐름 | 함수 하나 안의 if/elif/else | LangGraph 노드와 조건부 엣지 |
| 날씨 데이터 전달 | 프롬프트에 문장으로 삽입 | `function_call_output`으로 반환 |
| 대화 기억 | 전역 변수 `messages` | State와 `thread_id`별 checkpointer |
| 지원 지역 | 9개 도시 좌표 직접 입력 | 기상청 공식 격자 파일로 전국 조회 |
| LLM 제공자 | Azure OpenAI 하나 | `LLM_PROVIDER`로 Groq, Gemini, OpenAI 선택 (같은 SDK, `base_url`만 다름) |
| 검증 | 노트북에서 직접 실행 | pytest 170개 + 실제 LLM 통합 테스트 3개 |

Azure 날씨 챗봇은 "비 와?"처럼 "날씨"가 없는 질문에는 API를 부르지 않았고, 조회 결과를 프롬프트 문장에 붙여 넣었습니다.
지금은 "서귀포 성산읍은?"처럼 "날씨"가 없는 후속 질문도 LLM이 앞 대화를 보고 tool을 호출합니다 (5-3 참고).
**판단을 키워드 규칙에서 LLM의 tool 요청으로 옮기고, 흐름을 그래프로 분리하면** tool을 늘리거나 흐름을 바꿀 때 함수 하나를 계속 고치지 않아도 됩니다.
Responses API는 OpenAI가 새 프로젝트에 권장하는 인터페이스라서 이 방식으로 옮겼습니다.

<br>

## 3. Architecture

![날씨 AI Agent 계층별 아키텍처](./assets/weather_aiagent_architecture.png)

```text
사용자 화면 → llm 노드 → 조건부 엣지 → (요청 있음) tools 노드 → get_weather → 기상청 API → llm 노드 → 최종 답변
```

| 계층 | 역할 | 파일 |
|---|---|---|
| **사용자 화면** | 질문을 그래프에 넣고 최종 답변을 보여 줌 | `app.py`, `ui/` (Streamlit), `main.py` (CLI) |
| **LLM 계층** | 판단하고 문장을 만듦: Responses API 호출, tool 목록 전달, `function_call` 응답 받기, mock/제공자 선택, Gemini용 형식 변환 | `services/openai_service.py`, `services/chat_completions_adapter.py` |
| **LangGraph 계층** | 실행 순서를 정함: llm 노드 → 조건부 엣지 → tools 노드 → llm, 대화 State 관리 | `graph.py`, `state.py` |
| **Python Tool 계층** | 실제 데이터를 가져옴: 지역명 → 격자 좌표 변환, 기상청 초단기실황 API 호출 | `tools/weather_tool.py`, `tools/location_resolver.py`, `data/kma_grid.csv` |
| **공통 모듈** | 설정과 재시도를 여러 계층이 함께 사용 | `config/settings.py`, `common/retry.py` (LLM 1회, 기상청 2회 재시도) |

**LangGraph만 LLM 계층과 Python Tool 계층을 호출하고, 두 계층은 서로를 모릅니다.**
`graph.py`는 OpenAI 클라이언트를 직접 만들지 않고 service 함수만 호출합니다. Tool은 LLM과 그래프를 모르는 순수 Python 함수입니다.

**LLM 제공자**는 `services/openai_service.py`의 `PROVIDERS` 표 한 곳에서 고릅니다. 모든 제공자가 같은 `OpenAI` 클라이언트를 쓰고 `base_url`만 다릅니다.

| 제공자 | 연결 방식 | 상태 |
|---|---|---|
| mock | SDK 응답 형식(`Response`)을 그대로 따르는 가짜 응답 | 개발과 pytest에 사용 |
| Groq (`openai/gpt-oss-20b`) | Responses API. `store`를 지원하지 않아 보내지 않음 | **실제 검증 완료** |
| Gemini (`gemini-flash-latest`) | Chat Completions만 지원 → 어댑터가 Responses 형식으로 변환 | 어댑터로 실제 단순 호출 1회 성공(응답까지 약 950초). 원인은 서버 과부하(HTTP 503 high demand)로 확인, tool 왕복은 보류 |
| OpenAI | Responses API, `store=False` | 유료 키가 필요해 아직 검증하지 않음 |

어느 제공자를 쓰든 그래프는 같은 `Response` 객체를 받습니다. 그래서 제공자를 바꿔도 `graph.py`와 `tools/`는 고치지 않습니다.

<br>

## 4. My Role

**My Focus: Tool-Calling Agent Workflow**
`OpenAI SDK (function_call) → LangGraph (route → tools) → Tool (기상청 API) → function_call_output`

| 영역 | 기여 형태 | 담당 내용 |
|---|---|---|
| Agent 흐름 | **개인 핵심 담당** | StateGraph 구성, 조건부 엣지, `call_id` 짝 맞추기, 최근 6개 메시지 제한, checkpointer |
| LLM 호출 계층 | **개인 핵심 담당** | Responses API 호출, 제공자 프리셋(Groq, Gemini, OpenAI), Gemini용 Chat Completions 어댑터, SDK 형식을 그대로 따르는 mock 모드, timeout 15초와 일시적 오류 1회 재시도 |
| 기상청 Tool | **개인 핵심 담당** | tool 스키마, 기준시각 계산, 결과 상태 4종, 인증키가 오류 메시지에 노출되지 않게 처리, timeout(연결 3초·읽기 7초)과 일시적 오류 2회 재시도 |
| 지역 조회 | **개인 핵심 담당** | 기상청 격자 파일 3,839개 지역을 CSV로 변환, 줄임말·시+구 결합형·중복 지역 처리 |
| Streamlit UI | **개인 핵심 담당** | 채팅 탭과 개발자 화면 탭, 날씨 카드(실제 값으로만 이모지 선택), 세션별 `thread_id`, 재시도 안내 |
| 테스트 | **개인 핵심 담당** | pytest 170개(mock 설정 강제, 네트워크 차단), 실제 LLM 통합 테스트 3개(`pytest -m real`) |

<br>

## 5. Agent Workflow ⭐
> Primary Owner

Azure 날씨 챗봇은 함수 하나 안의 if문이 API 호출 여부를 정했습니다.
**LLM이 tool 호출을 요청했는지에 따라 그래프가 다음 노드를 고르도록** 흐름을 바꿨습니다.

### 주요 작업
- `llm` 노드, `tools` 노드, 조건부 엣지 `route_after_llm()`으로 StateGraph 구성
- `operator.add` reducer로 노드가 새 항목만 반환하면 State에 이어 붙도록 설계
- `InMemorySaver` checkpointer로 `thread_id`별 대화 유지
- LLM에 보낼 때만 최근 6개 메시지로 자르고, 질문 하나에 최대 10 step으로 무한 루프 방지

### 5-1. Flow

"전주 날씨 알려줘" 한 건은 State의 `items`에 아래 순서로 쌓입니다.

① **user:** `{"role": "user", "content": "전주 날씨 알려줘"}`가 들어오고 `llm` 노드가 실행됩니다.<br>
② **function_call:** LLM이 `get_weather`와 인자 `{"location": "전주"}`를 요청합니다. `route_after_llm()`은 결과가 없는 요청이 있으므로 `tools`로 보냅니다.<br>
③ **function_call_output:** `tools` 노드가 함수를 실행하고, 같은 `call_id`로 결과 JSON 문자열을 추가합니다. 다시 `llm` 노드로 돌아갑니다.<br>
④ **message:** LLM이 tool 결과를 보고 답변 메시지를 만듭니다. 남은 요청이 없으므로 `END`로 끝납니다.

```text
user → function_call → function_call_output → message
 llm  →    route      →        tools         →   llm → END
```

**최근 6개 메시지 제한은 LLM에 보낼 때만 적용됩니다.** State 자체는 지우지 않습니다. `operator.add` reducer는 이어 붙이기만 하기 때문입니다.
user와 assistant 메시지만 세고 **항상 user 메시지 앞에서 자릅니다.** 중간에서 자르면 `function_call_output`만 남고 짝인 `function_call`이 잘려, 실제 API가 오류를 내기 때문입니다.

### 5-2. Implementation

마지막 항목만 보지 않고 `call_id`로 요청과 결과의 짝을 맞춥니다. LLM이 tool을 한 번에 여러 개 요청해도 빠짐없이 처리하기 위해서입니다.

```python
def route_after_llm(state: AgentState) -> str:
    # ---- 결과가 없는 tool 요청이 있으면 tools, 없으면 종료 ----
    next_node = "tools" if pending_function_calls(state["items"]) else END
    return next_node


def pending_function_calls(items: list[dict]) -> list[dict]:
    # ---- call_id로 요청과 결과의 짝 맞추기 ----
    answered = {i["call_id"] for i in items if i.get("type") == "function_call_output"}
    return [i for i in items if i.get("type") == "function_call" and i["call_id"] not in answered]
```
전체구현: [graph.py](./graph.py)

**검증 결과**

| 검증 항목 | 결과 |
|---|---|
| 7턴 대화, LLM 호출 11회 | 보낸 메시지 항상 6개 이하, 짝 없는 `function_call_output` 0건, 항상 user로 시작 |
| 없는 tool 이름, 깨진 JSON 인자, 틀린 인자 이름 | 그래프가 멈추지 않고 `status: error` 결과를 LLM에 전달 |
| LLM이 tool만 계속 요청하도록 강제 | 10 step에서 `GraphRecursionError`로 중단, CLI와 Streamlit은 안내 문구로 응답 |
| 실제 LLM(Groq) 통합 테스트 3개: 날씨 질문, 되묻기(중구 → 부산 중구), 일반 대화 | 3개 통과, LLM 호출 7회, 토큰 입력 3,149 / 출력 779 |

### 5-3. Mock vs Real
같은 4턴 대화를 mock과 실제 LLM(Groq)으로 각각 실행해 비교했습니다.

| 비교 | mock LLM | 실제 LLM (Groq `openai/gpt-oss-20b`) |
|---|---|---|
| tool 호출 판단 | "날씨" 키워드 규칙 (mock 안에만 있음) | 모델이 대화 맥락으로 판단 |
| "서귀포 성산읍은?" | tool을 부르지 않고 템플릿 문장으로 답함 | 앞 대화를 보고 `get_weather("서귀포 성산읍")` 호출 |
| 응답 output 항목 | `message` 또는 `function_call` | `reasoning` 항목이 함께 옴 → State에 그대로 쌓고 다음 호출에 돌려보냄 |
| 답변 문장 | 고정된 템플릿 | 매번 달라짐 → 실제 LLM 테스트는 문장 대신 구조(항목 순서, tool 인자, status)를 확인 |

**6개 메시지 제한도 실제 API에서 그대로 동작했습니다.** 4번째 질문에서 첫 턴(전주)이 잘려나가자, 모델은 기록 대신 tool을 다시 호출해 답했습니다.

```text
user: 아까 전주는 몇 도였지?
[NODE] llm (state items=16, 보낼 items=10)    ← State는 그대로, LLM에는 최근 대화만
[NODE] tools: get_weather({"location":"전주"})  ← 잘린 정보를 tool로 다시 조회
bot:  전주(전북특별자치도 전주시)의 현재 기온은 -4.3 °C입니다. ...
```

### 5-4. 한계
- 실제 LLM 검증은 Groq 한 곳에서만 했습니다. Gemini는 어댑터를 거친 단순 생성 요청 1회가 성공했지만 응답까지 약 950초가 걸렸습니다. 재시도 없이 다시 호출해 원인이 무료 등급 서버 과부하(HTTP 503 "high demand")임을 확인했고, tool 왕복 검증은 보류했습니다. 또한 OpenAI는 유료 키가 없어 검증하지 않았습니다.
- 대화 기록이 메모리(`InMemorySaver`)에만 있어 프로그램을 끄면 사라집니다.
- 실제 LLM 통합 테스트는 무료 한도(분당 10회) 때문에 기본 pytest에서 빼고, 필요할 때 직접 실행합니다.

<br>

## 6. 기상청 날씨 Tool ⭐
> Primary Owner

기상청 초단기실황 API는 지역명이 아니라 격자 좌표(nx, ny)만 받습니다.
**기상청 공식 격자 파일로 지역명을 좌표로 바꿔, 9개 도시에서 전국 3,839개 지역으로 조회 범위를 넓혔습니다.**

### 주요 작업
- 기상청 격자 엑셀을 실행용 CSV로 변환하는 스크립트 작성 (`scripts/build_grid_csv.py`)
- 시도 줄임말, 시+구 결합형(`전주시완산구`), 같은 이름이 여러 곳인 지역 처리
- 성공과 실패를 모두 `status`가 있는 dict로 돌려주는 `get_weather` tool
- 오류 메시지와 로그에서 기상청 인증키 노출 차단

### 6-1. Flow

① **지역명 → 격자 좌표:** `data/kma_grid.csv`에서 지역명을 찾습니다. (`resolve_location()`, 예: "전주" → nx=63, ny=89)<br>
② **기준시각 계산:** 매시 40분 전이면 한 시간 전 자료를 요청합니다. (`get_base_time_for_ncst()`)<br>
③ **API 호출:** 격자 좌표와 기준시각으로 초단기실황을 요청합니다. timeout은 연결 3초, 읽기 7초이고 일시적 오류는 최대 2회 재시도합니다.<br>
④ **dict 반환:** 기온, 습도, 강수형태, 1시간 강수량, 풍속을 담아 돌려줍니다. 문장은 LLM이 만듭니다.

| status | 언제 | 함께 주는 값 | LLM의 다음 행동 |
|---|---|---|---|
| `ok` | 지역을 찾고 조회에 성공 | 관측값, 기준시각, 격자 좌표 | 날씨를 답변 |
| `ambiguous` | 같은 이름이 여러 곳 | `candidates` | 어느 지역인지 되묻기 |
| `not_found` | 이름을 찾지 못함 | `suggestions` | 비슷한 지역을 제안 |
| `error` | 설정 누락, 네트워크 오류, API 오류 | `message` | 조회 실패를 안내 |

```text
user: 중구 날씨 어때?
bot:  [mock] '중구'은(는) 여러 지역에 있어요: 대구광역시 중구, 대전광역시 중구,
      부산광역시 중구, 서울특별시 중구, 울산광역시 중구. 어느 지역인가요?
user: 부산 중구
bot:  [mock] 부산광역시 중구의 현재 날씨예요. 기온 1.4℃, 습도 33%, 눈, ...
```
위 예시는 mock 답변입니다. 같은 되묻기 흐름을 실제 LLM(Groq)으로도 확인했습니다 ([tests/test_real_llm.py](./tests/test_real_llm.py)).

### 6-2. Implementation

tool은 예외를 던지지 않고 항상 dict를 돌려줍니다. 그래야 tools 노드가 결과를 그대로 `function_call_output`으로 넘기고, 되묻기나 안내는 LLM이 판단합니다.

```python
def get_weather(location: str) -> dict:
    # ---- 지역명 → 격자 좌표 ----
    resolved = resolve_location(location)
    if resolved.status == "ambiguous":
        return {"status": "ambiguous", "query": location, "candidates": resolved.candidates}
    if resolved.status == "not_found":
        return {"status": "not_found", "query": location, "suggestions": resolved.candidates}

    # ---- 기상청 초단기실황 조회 ----
    base_date, base_time = get_base_time_for_ncst()
    try:
        obs = fetch_ultra_srt_ncst(resolved.region.nx, resolved.region.ny, base_date, base_time)
    except WeatherAPIError as e:
        return {"status": "error", "query": location, "message": str(e)}

    return {"status": "ok", "location": resolved.name, "temperature_c": obs.get("T1H"), ...}
```
전체구현: [tools/weather_tool.py](./tools/weather_tool.py), [tools/location_resolver.py](./tools/location_resolver.py)

### 6-3. Troubleshooting
오류 메시지에 기상청 인증키가 노출되는 문제

#### ① Problem
잘못된 인증키로 요청하자 봇 답변에 `serviceKey=<인증키>`가 들어간 요청 URL이 그대로 나왔습니다.

#### ② Investigation
- `requests`의 HTTP 예외 메시지에는 쿼리 문자열을 포함한 요청 URL 전체가 들어 있습니다.
- 이 메시지를 `기상청 API 요청 실패: {e}`로 tool 결과에 넣었고, 결과가 `function_call_output`으로 LLM에 전달되어 답변에 옮겨졌습니다.
- `requests` 2.27부터 JSON 파싱 오류가 `RequestException`의 하위 클래스라서, "JSON이 아닙니다" 분기가 실행되지 않고 같은 메시지로 처리되고 있었습니다.

#### ③ Solution
- LLM에 넘기는 메시지에서 예외 원문을 빼고 상태 코드(`HTTP 403`)나 예외 종류(`ConnectionError`)만 남겼습니다.
- 자세한 내용은 `DEBUG` 로그에만 남기고, `_redact()`로 인증키를 `***`로 가렸습니다.
- 요청, 상태 코드 확인, JSON 파싱을 단계별로 나눠 각 오류가 자기 분기에서 처리되게 했습니다.

#### ④ Result
- **No Key in Answer:** 실제 기상청 API에 잘못된 키로 요청(HTTP 403), 연결 실패, JSON이 아닌 응답 3가지 경우 모두 봇 답변과 DEBUG 로그에 인증키가 0번 나왔습니다.
- **Debuggable Error:** 상태 코드와 예외 종류는 남겨, 키 오류인지 네트워크 오류인지 구분할 수 있습니다.

### 6-4. 한계
- 현재 날씨(초단기실황)만 조회하며, "내일 비 와?" 같은 예보 질문에는 답하지 않습니다.
- 기상청 요청은 일시적 오류(timeout, 연결 실패, 408/429/5xx, resultCode 02/04/05)만 최대 2회 재시도합니다. 일일 한도 초과(resultCode 22)는 재시도하지 않고 오류로 안내합니다.
- 재시도 중 안내는 CLI와 Streamlit 화면에 연결했습니다. 화면 표시는 가짜 503 오류로 테스트했고, 실제 제공자의 429·5xx 상황에서는 확인하지 않았습니다.
- 행정구역이 바뀌면 격자 파일을 직접 다시 받아 변환 스크립트를 실행해야 합니다.

<br>

## 7. Tech Stack

### Language
![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat&logo=python&logoColor=white)

### AI
![OpenAI SDK](https://img.shields.io/badge/OpenAI_SDK-Responses_API-412991?style=flat&logo=openai&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-gpt--oss--20b-F55036?style=flat)

### UI
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

### Data
![KMA API](https://img.shields.io/badge/기상청_초단기실황_API-005BAC?style=flat)

### Tools
![Requests](https://img.shields.io/badge/requests-2CA5E0?style=flat)
![dotenv](https://img.shields.io/badge/python--dotenv-ECD53F?style=flat)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat&logo=pytest&logoColor=white)

<br>

## 8. Repository Structure

```text
Azure-OpenAI-kma-Weather-bot/
├─ app.py                   # Streamlit UI: 💬 채팅 탭(답변 + 날씨 카드), 🛠️ 개발자 화면 탭(tool 호출 흐름, State 크기)
├─ ui/
│  └─ weather_card.py       # 날씨 카드: 실제 값(강수·기온)으로 이모지 선택, HTML escape
├─ .streamlit/config.toml   # 파스텔톤 테마
├─ assets/                  # README 이미지 (아키텍처, 화면 캡처)
├─ main.py                  # CLI 진입점: 질문을 그래프에 넣고 답변 출력
├─ graph.py                 # LangGraph StateGraph: llm/tools 노드, 조건부 엣지, 메시지 제한
├─ state.py                 # AgentState: Responses API input 항목 리스트
├─ services/
│  ├─ openai_service.py     # Responses API 호출, mock/real·제공자 분기
│  └─ chat_completions_adapter.py  # Gemini용 Responses ↔ Chat Completions 형식 변환
├─ tools/
│  ├─ __init__.py           # tool 스키마 목록, 이름 → 함수 레지스트리
│  ├─ weather_tool.py       # get_weather tool, 기상청 초단기실황 호출
│  └─ location_resolver.py  # 지역명 → 격자 좌표
├─ common/
│  └─ retry.py              # 공통 재시도: 지수형 대기, Retry-After 우선, 최대 대기 5초
├─ config/
│  └─ settings.py           # 환경변수 로드와 검증, 로그 설정
├─ data/
│  ├─ 기상청41_단기예보 조회서비스_오픈API활용가이드_격자_위경도(2610).xlsx  # 기상청 격자 원본
│  └─ kma_grid.csv          # 실행용 격자 CSV
├─ scripts/
│  └─ build_grid_csv.py     # 격자 xlsx → csv 변환
├─ tests/
│  ├─ conftest.py           # 공통 안전장치: mock 설정 강제, 네트워크 차단, 재시도 대기 생략
│  ├─ test_retry.py         # 공통 재시도 규칙
│  ├─ test_app.py / test_weather_card.py  # Streamlit 화면 (AppTest), 날씨 카드
│  ├─ test_location_resolver.py / test_weather_tool.py   # Tool 계층
│  ├─ test_openai_service.py / test_chat_completions_adapter.py / test_settings.py  # SDK 계층과 설정
│  ├─ test_graph.py         # LangGraph 계층 (mock LLM)
│  └─ test_real_llm.py      # 실제 LLM 통합 테스트 (-m real)
├─ pytest.ini               # real 마커는 기본 실행에서 제외
├─ assistant_runner.py      # 비어 있음
├─ CLAUDE.md                # 개발 지침
├─ .env.example             # 환경변수 템플릿
└─ requirements.txt
```

### Getting Started

```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # 값을 채운다. .env는 .gitignore에 포함되어 있습니다.

streamlit run app.py             # 웹 화면 (기본: LLM_MODE=mock)
python main.py                   # CLI (기본: LLM_MODE=mock)
DEBUG=1 python main.py           # 노드·엣지·tool 흐름 로그와 함께 실행
python graph.py                  # 그래프 구조(mermaid) 출력

pytest                           # 기본 170개 (mock, 네트워크 차단)
```

실제 LLM으로 실행하려면 `.env`에 제공자와 그 키를 넣습니다. 예: `LLM_PROVIDER=groq`, `GROQ_API_KEY=<발급받은 키>`

```bash
LLM_MODE=real streamlit run app.py        # 실제 LLM으로 웹 화면 실행
LLM_MODE=real python main.py              # 실제 LLM으로 CLI 대화
LLM_MODE=real pytest -m real -s           # 실제 LLM 통합 테스트 (LLM 호출 약 7회)
```

| 변수 | 용도 |
|---|---|
| `LLM_MODE` | `mock`(기본값, 개발용 가짜 응답) 또는 `real`(실제 API) |
| `LLM_PROVIDER` | `real`일 때 필수: `openai`, `groq`, `gemini` 중 하나 (권장: `groq`. Gemini는 서버 과부하로 응답이 매우 느림) |
| `LLM_MODEL` | 선택: 비워 두면 제공자 기본 모델 |
| `OPENAI_API_KEY` / `GROQ_API_KEY` / `GEMINI_API_KEY` | 고른 제공자의 API 키 |
| `OPENAI_BASE_URL` | 선택: 제공자 기본 주소 대신 다른 OpenAI 호환 주소를 쓸 때만 지정 |
| `WEATHER_API_KEY` | 기상청 API 인증키 (공공데이터포털) |
| `GET_KOREA_WEATHER` | 기상청 초단기실황 조회 URL |
| `DEBUG` | 선택: `1`이면 실행 흐름 로그 출력 |

<br>

## 9. Key Results

**키워드 if문으로 움직이던 챗봇을, LLM의 tool 요청에 따라 그래프가 흐름을 정하는 Agent로 바꿨습니다.**

- **LLM 호출, 실행 흐름, 외부 API 호출을 OpenAI SDK, LangGraph, Tool 계층으로 분리**
- **실제 LLM(Groq)으로 tool 요청 → 실행 → 결과 반환 → 최종 답변 왕복 확인, 답변 수치가 tool 결과와 일치**
- **지원 지역 9개 도시 → 기상청 공식 격자 기준 전국 3,839개 지역**
- pytest 170개 통과, 실제 LLM 통합 테스트 3개 통과 (날씨 질문, 되묻기, 일반 대화)
- 6개 메시지 제한이 실제 API에서도 짝 깨짐 없이 동작, 잘린 정보는 모델이 tool을 다시 호출해 보완
- Streamlit 개발자 화면에서 LLM이 만든 tool 인자와 tool 결과를 질문마다 확인
- 오류 3가지 경우에서 봇 답변과 로그의 인증키 노출 0건

<br>

## 10. Next Steps

현재 구현은 실제 LLM(Groq)과 실제 기상청 API로 동작하는 CLI·Streamlit MVP 수준으로, 실제 운영 환경으로 확장하려면 다음 작업이 필요합니다.

* **Gemini 연결**: 과부하가 덜한 고정 모델(flash-lite 계열)이나 한가한 시간대에 다시 시도하고, 어댑터로 tool 왕복을 검증
* **OpenAI 전환**: 유료 키로 `LLM_PROVIDER=openai` 통합 테스트를 다시 실행하고, reasoning 모델을 `store=False`로 쓸 때 필요한 설정 점검
* **대화 기록 저장**: Streamlit 세션별 대화를 메모리(`InMemorySaver`) 대신 SQLite 등 저장소에 보관해 재시작 후에도 유지
* **단기예보 tool**: "내일 비 와?" 같은 예보 질문에 답하는 tool 추가
* **음성 입출력**: 기존 챗봇에 있던 음성 질문·답변(STT/TTS)을 새 제공자로 다시 연결

**최종적으로는 tool을 추가하는 것만으로 기능이 늘어나는 날씨 Agent로 확장하는 것이 목표입니다.**

<br>

**Key Takeaway:** LLM이 tool을 요청하고 그래프가 실행 흐름을 관리하는 구조로 바꿔, 키워드 규칙 없이도 외부 데이터를 근거로 답하는 Agent를 설계하고 구현했습니다.
