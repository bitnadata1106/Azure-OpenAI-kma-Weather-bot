# 🌦️ Azure OpenAI 기상청 날씨 챗봇
### KMA Ultra-Short-Term Observation API × Azure OpenAI Chatbot
> 사용자가 지역 날씨를 물으면 기상청 초단기실황 API에서 실제 관측값을 가져와, Azure OpenAI가 자연스러운 문장으로 답변하는 터미널 챗봇입니다.

Azure OpenAI 수업 실습을 바탕으로 진행한 개인 프로젝트입니다.
기상청 API 연동과 질문에 따른 응답 분기 흐름을 중심으로 정리했습니다.

<br>

## 1. Project Overview

- **문제:** GPT만으로 만든 1버전 챗봇은 "서울 날씨 알려줘"라는 질문에 "실시간 날씨 정보를 제공할 수는 없습니다"라고 답했습니다.
- **행동:** 질문에서 지역을 찾아 기상청 초단기실황 API를 직접 호출하고, 조회 결과를 프롬프트에 넣어 GPT에 전달하도록 바꿨습니다.
- **결과:** **챗봇이 실제 관측값(기온, 습도, 강수, 풍속)을 근거로 답변**하게 되었습니다.

```text
user: 세종 날씨 알려줘
bot:  세종의 현재 날씨를 알려드릴게요. 현재 기온은 13.4℃이고, 습도는 84%로 다소 습한 편입니다.
      강수는 없고, 1시간 강수량도 0mm입니다. ...
```

### Project Goal
* 사용자 질문에 실제 기상 관측 데이터로 답하는 챗봇 만들기
* 터미널에서 이어서 대화할 수 있는 챗봇 만들기
* 음성 입력(STT)과 음성 출력(TTS)으로 확장할 기반 마련하기
* 위경도를 기상청 격자 좌표로 바꾸는 변환 함수 직접 구현하기
* 기상청 API 호출 시각 규칙과 응답 오류를 코드에서 처리하기
* 질문 종류에 따라 API 호출 여부를 나누는 응답 흐름 설계하기

<br>

## 2. Architecture

![Architecture](./assets/architecture.png)

```text
사용자 입력 → extract_location() → 위경도 → convert_lat_lon_to_grid() → 기상청 초단기실황 API → GPT (Chat Completions) → 답변
```

<br>

## 3. My Role

| 영역 | 기여 형태 | 담당 내용 |
|---|---|---|
| 기상청 API 연동 | **개인 핵심 담당** | 위경도→격자 변환, 기준시각 계산, 응답 검증과 관측값 추출 |
| 응답 분기·대화 기억 | **개인 핵심 담당** | 질문 키워드에 따른 3가지 분기, 최근 6개 메시지 유지 |
| 음성 입출력 | 개인 담당 | Whisper STT, gpt-4o-mini-tts TTS 함수 구현과 노트북 테스트 |
| 실험·검증 | 개인 담당 | 노트북에서 1버전/2버전 챗봇 비교, Assistant function calling 실험 |

<br>

## 4. 기상청 초단기실황 API 연동 ⭐
> Primary Owner

기상청 API는 위경도가 아니라 자체 격자 좌표(nx, ny)와 정해진 기준시각을 요구합니다.
**좌표 변환과 기준시각 계산을 함수로 만들어, 도시 이름만으로 현재 관측값을 조회**할 수 있게 했습니다.

### 주요 작업
- 위경도를 기상청 격자 좌표로 바꾸는 Lambert Conformal Conic 투영 변환 구현
- 자료 생성 시각을 고려한 기준시각 자동 계산
- `resultCode` 확인으로 API 오류를 메시지로 반환
- 관측 카테고리 코드를 사람이 읽을 수 있는 문장으로 변환

### 4-1. Flow

![KMA Flow](./assets/kma_flow.png)

① **지역 추출:** 질문에서 지원 도시명을 찾습니다. (`extract_location()`)<br>
② **격자 변환:** 도시의 위경도를 기상청 격자 좌표로 바꿉니다. (`convert_lat_lon_to_grid()`, 예: 부산 → nx=98, ny=76)<br>
③ **기준시각 계산:** 매시 40분 전이면 이전 정시를 기준시각으로 씁니다. (`get_base_time_for_ncst()`)<br>
④ **API 요청:** 인증키, 기준일자·시각, 격자 좌표로 GET 요청을 보냅니다.<br>
⑤ **응답 검증:** `resultCode`가 `"00"`이 아니면 오류 코드와 메시지를 반환합니다.<br>
⑥ **관측값 추출:** 기온(T1H), 습도(REH), 강수형태(PTY), 1시간 강수량(RN1), 풍속(WSD)을 꺼내고, 강수형태 코드는 "비", "눈" 같은 말로 바꿉니다.

### 4-2. Implementation

초단기실황은 정시 자료가 바로 나오지 않기 때문에, 이른 시각에는 한 시간 전 자료를 요청합니다.

```python
def get_base_time_for_ncst():
    now = datetime.now()

    # ---- 자료 생성 전이면 이전 정시 사용 ----
    if now.minute < 40:
        now = now - timedelta(hours=1)

    return now.strftime("%Y%m%d"), now.strftime("%H00")
```
전체구현: [weather_api.py](./weather_api.py)

### 4-3. Troubleshooting
GPT가 실시간 날씨를 모른다고 답함

#### ① Problem
1버전 챗봇에 "오늘의 서울 날씨 알려줘"라고 물으면 "실시간 날씨 정보를 제공할 수는 없습니다. 기상청 웹사이트나 날씨 앱을 확인하세요"라고 답했습니다.

#### ② Investigation
- 1버전은 system 프롬프트와 사용자 질문만 GPT에 보내고 있었습니다.
- GPT 모델은 외부 데이터를 스스로 조회하지 않기 때문에, 날씨 데이터가 대화에 들어가지 않으면 답할 근거가 없습니다.
- 기상청 API 함수 `get_korea_weather()`는 노트북에서 단독으로 정상 동작(status_code 200)하는 것을 확인했습니다.

#### ③ Solution
질문에 "날씨"와 지원 도시명이 있으면 코드가 먼저 `get_korea_weather()`를 호출하고, 그 결과를 사용자 메시지에 붙여 GPT에 보내도록 바꿨습니다.

#### ④ Result
- **Grounded Answer:** 세종, 대전 질문에 기상청 관측값(기온, 습도, 강수량)을 넣은 답변을 받았습니다.
- **Natural Response:** 관측값을 그대로 나열하지 않고 "다소 습한 편입니다"처럼 해석을 붙여 답합니다.

### 4-4. 한계
- 지원 지역은 위경도를 직접 적어 둔 9개 도시뿐입니다.
- API 요청에 timeout과 재시도 처리가 없습니다.
- 현재 관측값(초단기실황)만 조회하며, 예보는 제공하지 않습니다.

<br>

## 5. 응답 분기와 대화 기억 ⭐
> Primary Owner

모든 질문에 API를 부르면 불필요한 호출이 생기고, 지원하지 않는 지역은 조회할 수 없습니다.
**질문 내용에 따라 API 호출, 안내, 일반 대화로 나누고, 최근 대화만 기억하도록** 설계했습니다.

### 주요 작업
- "날씨" 키워드와 도시명으로 3가지 응답 분기 설계
- 지원하지 않는 지역일 때 지원 지역 목록을 안내하도록 GPT에 지시
- system 메시지를 유지하면서 최근 메시지 6개만 남기는 대화 기록 관리

### 5-1. 판단 기준

| 함수 | 역할 | 반환값 |
|---|---|---|
| `extract_location(user_input)` | 질문에서 지원 도시명 찾기 | 도시명 또는 `None` |
| `get_korea_weather(location, latitude, longitude)` | 기상청 초단기실황 조회 | 날씨 요약 문장 또는 오류 메시지 |
| `generate_chat_response(user_input)` | 분기 처리, 대화 기록 관리, GPT 호출 | GPT 답변 문자열 |

**기본값**
- 대화 기억: `messages_limit = 6` (system 메시지 + 최근 6개 메시지)
- GPT 파라미터: `temperature=0.7`, `top_p=0.95`
- 종료어: `그만`, `그만해`, `종료`, `끝`, `stop`

```text
user_input
   │
   ├─ "날씨" 포함 + 지원 도시 있음 ──→ get_korea_weather() 결과를 붙여 GPT 호출
   │
   ├─ "날씨" 포함 + 지원 도시 없음 ──→ 지원 지역 목록 안내를 GPT에 요청
   │
   └─ 그 외 ────────────────────────→ 질문을 그대로 GPT에 전달
```
전체구현: [generate_chat_response.py](./generate_chat_response.py)

### 5-2. 한계
- 키워드 일치 방식이라 "비 와?"처럼 "날씨"가 없는 질문은 API를 호출하지 않습니다.
- 대화 기록이 모듈 전역 변수라 여러 사용자가 동시에 쓰면 기록이 섞입니다.
- GPT가 직접 함수를 고르는 function calling은 `notebooks/agent.ipynb`에서 실험만 했고 앱에는 적용하지 않았습니다.

<br>

## 6. 음성 입출력 (STT / TTS)

음성으로 묻고 음성으로 듣는 챗봇을 목표로, 음성 변환 함수를 먼저 구현했습니다.

### 주요 작업
- `transcribe_audio()`: Azure OpenAI `whisper` 모델로 음성 파일을 텍스트로 변환
- `synthesize_speech()`: `gpt-4o-mini-tts` 모델(voice: `echo`)로 답변 텍스트를 mp3 파일로 변환
- `notebooks/audio_test.ipynb`에서 녹음 파일 변환과 음성 생성 테스트

전체구현: [audio.py](./audio.py)

### 한계
- 음성 함수는 아직 `main.py` 챗봇 흐름과 연결하지 않았습니다.
- `streamlit_app.py`는 현재 없는 모듈(`audio_stt`, `chatbot`, `audio_tts`)을 불러오고 있어 실행되지 않습니다.

<br>

## 7. Tech Stack

### Language
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)

### AI
![Azure OpenAI](https://img.shields.io/badge/Azure_OpenAI-0078D4?style=flat&logo=microsoftazure&logoColor=white)
![Whisper](https://img.shields.io/badge/Whisper-STT-412991?style=flat)
![gpt--4o--mini--tts](https://img.shields.io/badge/gpt--4o--mini--tts-TTS-412991?style=flat)

### Data
![KMA API](https://img.shields.io/badge/기상청_초단기실황_API-005BAC?style=flat)

### Tools
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Requests](https://img.shields.io/badge/requests-2CA5E0?style=flat)
![dotenv](https://img.shields.io/badge/python--dotenv-ECD53F?style=flat)

<br>

## 8. Repository Structure

```text
Azure-OpenAI-kma-Weather-bot/
├─ main.py                     # 터미널 챗봇 실행
├─ generate_chat_response.py   # 응답 분기, 대화 기록, GPT 호출
├─ weather_api.py              # 기상청 초단기실황 조회, 격자 변환, 기준시각 계산
├─ weather_location.py         # 지원 도시 위경도와 지역 추출
├─ audio.py                    # STT(whisper), TTS(gpt-4o-mini-tts)
├─ streamlit_app.py            # 음성 챗봇 웹 화면 (개발 중)
├─ assistant_runner.py         # function calling 전환용 (비어 있음)
├─ requirements.txt
├─ recording-20260602-120809.wav   # STT 테스트용 녹음 파일
└─ notebooks/
   ├─ chatbot_test.ipynb       # 1버전/2버전 챗봇 비교
   ├─ weather_api_test.ipynb   # 기상청 API 단독 테스트
   ├─ audio_test.ipynb         # STT/TTS 테스트
   ├─ agent.ipynb              # Assistant function calling 실험
   ├─ weather.json             # API 응답 예시 메모
   └─ output.mp3               # TTS 테스트 결과
```

### Getting Started

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

프로젝트 루트에 `.env` 파일을 만들고 아래 값을 채웁니다. `.env`는 `.gitignore`에 포함되어 있습니다.

| 변수 | 용도 |
|---|---|
| `ENDPOINT_URL` | Azure OpenAI 엔드포인트 |
| `DEPLOYMENT_NAME` | GPT 배포 이름 |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI 키 |
| `OPEN_API_VERSION` | Azure OpenAI API 버전 |
| `WEATHER_API_KEY` | 기상청 API 인증키 (공공데이터포털) |
| `GET_KOREA_WEATHER` | 기상청 초단기실황 조회 URL |
| `IMAGE_VOICE_ENDPOINT_URL` | 음성(STT) 엔드포인트 |
| `IMAGE_VOICE_API_KEY` | 음성(STT/TTS) 키 |
| `WISPER_API_VERSION` | Whisper API 버전 |
| `TTS_ENDPOINT_URL` | TTS 요청 URL |

지원 지역: 서울, 부산, 대구, 인천, 광주, 대전, 울산, 세종, 제주

<br>

## 9. Key Results

**GPT만으로는 답할 수 없던 실시간 날씨 질문에, 기상청 실제 관측값으로 답하는 챗봇을 만들었습니다.**

- **기상청 관측값을 근거로 한 답변** (기온, 습도, 강수형태, 1시간 강수량, 풍속)
- **위경도→격자 좌표 변환과 기준시각 계산 직접 구현**
- 질문 종류에 따른 3가지 응답 분기
- 전국 주요 9개 도시 지원
- system 메시지 + 최근 6개 메시지를 기억하는 연속 대화
- STT/TTS 함수 구현으로 음성 챗봇 확장 기반 마련

<br>

## 10. Next Steps

현재 구현은 터미널에서 동작하는 MVP 수준으로, 실제 서비스로 확장하려면 다음 작업이 필요합니다.

* **Geocoding**: 도시 9곳 하드코딩 대신 지역명을 위경도로 바꾸는 API로 전국 지역 지원
* **Function Calling**: 키워드 일치 대신 GPT가 날씨 함수 호출을 판단하도록 `assistant_runner.py`로 전환
* **단기예보 추가**: 현재 관측값뿐 아니라 "내일 비 와?" 같은 예보 질문에 답변
* **API 안정성**: 기상청 요청에 timeout, 재시도, 오류 안내 추가
* **음성 챗봇 완성**: STT/TTS를 챗봇 흐름에 연결하고 `streamlit_app.py` 수정

**최종적으로는 음성으로 묻고 답하는 웹 기반 날씨 비서로 확장하는 것이 목표입니다.**

<br>

**Key Takeaway:** 외부 데이터를 조회해 프롬프트에 넣는 방식으로, LLM이 모르는 실시간 정보를 답하게 만드는 흐름을 직접 설계하고 구현했습니다.
