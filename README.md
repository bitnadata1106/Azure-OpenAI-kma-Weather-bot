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
user: 오늘 전주의 날씨 알려줘
bot:  [mock] 전북특별자치도 전주시의 현재 날씨예요. 기온 -2℃, 습도 72%, 강수 없음,
      1시간 강수량 0mm, 풍속 5.6m/s (기상청 초단기실황 20261225 2000 기준).
```
위 답변 문장은 개발용 mock LLM이 만들었고, 날씨 값은 기상청 API를 실제로 호출해 받은 값입니다.

### Project Goal
* 키워드 if문 대신 LLM이 날씨 조회 여부와 지역명을 판단하는 Agent 만들기
* LLM 호출, 실행 흐름, 외부 API 호출의 역할을 계층별로 나누기
* 9개 도시 대신 전국 시도·시군구·읍면동 날씨 조회하기
* Responses API의 `function_call` → `function_call_output` 흐름을 LangGraph 노드로 구현하기
* tool 실패를 예외 대신 결과로 돌려줘, LLM이 상황에 맞게 답하도록 만들기
* 실행 흐름을 `DEBUG` 로그로 따라가며 설명하고 디버깅할 수 있는 코드 만들기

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

Azure 날씨 챗봇은 "비 와?"처럼 "날씨"가 없는 질문에는 API를 부르지 않았고, 조회 결과를 프롬프트 문장에 붙여 넣었습니다.
**판단을 키워드 규칙에서 LLM의 tool 요청으로 옮기고, 흐름을 그래프로 분리하면** tool을 늘리거나 흐름을 바꿀 때 함수 하나를 계속 고치지 않아도 됩니다.
Responses API는 OpenAI가 새 프로젝트에 권장하는 인터페이스라서 이 방식으로 옮겼습니다.

<br>

## 3. Architecture

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	llm(llm)
	tools(tools)
	__end__([<p>__end__</p>]):::last
	__start__ --> llm;
	llm -.-> __end__;
	llm -.-> tools;
	tools --> llm;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

```text
질문 → llm → (tool 요청이 있으면) tools → llm → 답변
```

| 계층 | 역할 | 파일 |
|---|---|---|
| **OpenAI SDK** | Responses API 호출, tool 목록 전달, `function_call` 응답 받기 | `services/openai_service.py` |
| **LangGraph** | llm 노드 → 조건부 엣지 → tools 노드 → llm으로 이어지는 실행 흐름, 대화 State 관리 | `graph.py`, `state.py` |
| **Tool** | 지역명 → 격자 좌표 변환, 기상청 초단기실황 API 호출 | `tools/weather_tool.py`, `tools/location_resolver.py` |

`graph.py`는 OpenAI 클라이언트를 직접 만들지 않고 service 함수만 호출합니다. Tool은 LLM과 그래프를 모르는 순수 Python 함수입니다.

<br>

## 4. My Role

**My Focus: Tool-Calling Agent Workflow**
`OpenAI SDK (function_call) → LangGraph (route → tools) → Tool (기상청 API) → function_call_output`

| 영역 | 기여 형태 | 담당 내용 |
|---|---|---|
| Agent 흐름 | **개인 핵심 담당** | StateGraph 구성, 조건부 엣지, `call_id` 짝 맞추기, 최근 6개 메시지 제한, checkpointer |
| LLM 호출 계층 | **개인 핵심 담당** | Responses API 호출(`store=False`), SDK 형식을 그대로 따르는 mock 모드 |
| 기상청 Tool | **개인 핵심 담당** | tool 스키마, 기준시각 계산, 결과 상태 4종, 인증키가 오류 메시지에 노출되지 않게 처리 |
| 지역 조회 | **개인 핵심 담당** | 기상청 격자 파일 3,839개 지역을 CSV로 변환, 줄임말·시+구 결합형·중복 지역 처리 |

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
| LLM이 tool만 계속 요청하도록 강제 | 10 step에서 `GraphRecursionError`로 중단, CLI는 안내 문구로 응답 |

### 5-3. 한계
- 현재는 mock 응답으로 개발하고 있으며, 실제 OpenAI API 호출은 마지막 단계에서 점검할 예정입니다.
- 대화 기록이 메모리(`InMemorySaver`)에만 있어 프로그램을 끄면 사라집니다.
- 검증은 스크립트로 직접 실행해 확인했고, 자동화된 테스트(pytest)는 아직 없습니다.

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
③ **API 호출:** 격자 좌표와 기준시각으로 초단기실황을 요청합니다. timeout은 10초입니다.<br>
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
- 요청 실패 시 재시도 처리가 없습니다.
- 행정구역이 바뀌면 격자 파일을 직접 다시 받아 변환 스크립트를 실행해야 합니다.

<br>

## 7. Tech Stack

### Language
![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=flat&logo=python&logoColor=white)

### AI
![OpenAI SDK](https://img.shields.io/badge/OpenAI_SDK-Responses_API-412991?style=flat&logo=openai&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?style=flat&logo=langchain&logoColor=white)

### Data
![KMA API](https://img.shields.io/badge/기상청_초단기실황_API-005BAC?style=flat)

### Tools
![Requests](https://img.shields.io/badge/requests-2CA5E0?style=flat)
![dotenv](https://img.shields.io/badge/python--dotenv-ECD53F?style=flat)

<br>

## 8. Repository Structure

```text
Azure-OpenAI-kma-Weather-bot/
├─ main.py                  # CLI 진입점: 질문을 그래프에 넣고 답변 출력
├─ graph.py                 # LangGraph StateGraph: llm/tools 노드, 조건부 엣지, 메시지 제한
├─ state.py                 # AgentState: Responses API input 항목 리스트
├─ services/
│  └─ openai_service.py     # Responses API 호출, mock/real 분기
├─ tools/
│  ├─ __init__.py           # tool 스키마 목록, 이름 → 함수 레지스트리
│  ├─ weather_tool.py       # get_weather tool, 기상청 초단기실황 호출
│  └─ location_resolver.py  # 지역명 → 격자 좌표
├─ config/
│  └─ settings.py           # 환경변수 로드와 검증, 로그 설정
├─ data/
│  ├─ 기상청41_단기예보 조회서비스_오픈API활용가이드_격자_위경도(2610).xlsx  # 기상청 격자 원본
│  └─ kma_grid.csv          # 실행용 격자 CSV
├─ scripts/
│  └─ build_grid_csv.py     # 격자 xlsx → csv 변환
├─ tests/                   # pytest 예정
├─ streamlit_app.py         # 이전 웹 화면 초안 (Streamlit UI 단계에서 교체 예정)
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

python main.py                   # 기본: LLM_MODE=mock
DEBUG=1 python main.py           # 노드·엣지·tool 흐름 로그와 함께 실행
python graph.py                  # 그래프 구조(mermaid) 출력
```

| 변수 | 용도 |
|---|---|
| `LLM_MODE` | `mock`(기본값, 개발용 가짜 응답) 또는 `real`(실제 API) |
| `LLM_PROVIDER` | `real`일 때 필수: `openai`, `groq`, `gemini` 중 하나 |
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
- **지원 지역 9개 도시 → 기상청 공식 격자 기준 전국 3,839개 지역**
- 같은 이름이 여러 곳인 지역은 후보를 보여주고 되묻는 흐름 동작 확인
- 7턴 대화에서 LLM에 보낸 메시지 항상 6개 이하, tool 요청과 결과의 짝 깨짐 0건
- 오류 3가지 경우에서 봇 답변과 로그의 인증키 노출 0건
- 기상청 API 실제 호출로 전주, 서귀포 성산읍, 서울 종로구 관측값 조회 확인

<br>

## 10. Next Steps

현재 구현은 mock LLM과 실제 기상청 API로 동작하는 MVP 수준으로, 실제 운영 환경으로 확장하려면 다음 작업이 필요합니다.

* **실제 OpenAI API 점검**: `LLM_MODE=real`로 전체 흐름을 확인하고, reasoning 모델을 `store=False`로 쓸 때 필요한 설정 점검
* **pytest**: 격자 변환, 지역 조회, 라우팅, mock LLM 흐름을 자동화된 테스트로 검증
* **Streamlit UI**: 웹 화면에서 세션별 `thread_id`로 대화하고, 대화 기록을 메모리 대신 저장소에 보관
* **단기예보 tool**: "내일 비 와?" 같은 예보 질문에 답하는 tool 추가
* **API 안정성**: 기상청 요청 실패 시 재시도 처리 추가

**최종적으로는 tool을 추가하는 것만으로 기능이 늘어나는 날씨 Agent로 확장하는 것이 목표입니다.**

<br>

**Key Takeaway:** LLM이 tool을 요청하고 그래프가 실행 흐름을 관리하는 구조로 바꿔, 키워드 규칙 없이도 외부 데이터를 근거로 답하는 Agent를 설계하고 구현했습니다.
