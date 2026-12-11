# AML Streamlit Dashboard

FraudGT가 탐지한 이상거래를 **기간 요약 → 탐지 목록 → 거래 관계망 → STR 보고서 초안** 순서로 살펴보는 Streamlit 대시보드입니다.

- 탐지 결과(위험 점수, 탐지 유형, XAI 설명)는 [FraudGT Results API](https://fraudgt-results-api.onrender.com/docs)에서 조회합니다.
- 거래 상세(계좌, 금액, 통화, 시각)는 함께 들어 있는 SAML-D SQLite 원장에서 읽습니다.
- 선택한 경보는 LangGraph 기반 STR(의심거래보고서) 초안 HTML로 내보낼 수 있습니다.

![대시보드 전체 화면](docs/images/dashboard_overview.png)

> 스크린샷은 기본 데이터(`data/saml_0708.sqlite3`)와 운영 중인 Results API로 로컬에서 실행한 화면입니다. 분석 기간은 2023-08-01 ~ 2023-08-23입니다.

## 목차

- [주요 기능](#주요-기능)
  - [1. 분석 기간 선택과 KPI 카드](#1-분석-기간-선택과-kpi-카드)
  - [2. 일별 거래 추이](#2-일별-거래-추이)
  - [3. 탐지 유형별 경보](#3-탐지-유형별-경보)
  - [4. 이상거래 탐지 내역](#4-이상거래-탐지-내역)
  - [5. 선택 거래 관계망 (XAI)](#5-선택-거래-관계망-xai)
  - [6. STR 보고서 초안 내보내기](#6-str-보고서-초안-내보내기)
- [데이터 흐름](#데이터-흐름)
- [디렉토리 구조](#디렉토리-구조)
- [실행 방법](#실행-방법)
- [환경 변수](#환경-변수)

## 주요 기능

### 1. 분석 기간 선택과 KPI 카드

![KPI 카드](docs/images/kpi_cards.png)

- **기간 선택**: `7D` · `30D` · `All` 단축 버튼과 날짜 범위 입력을 제공합니다. 모든 날짜는 UTC 기준이며, 단축 기간은 원장의 마지막 거래일을 기준으로 계산합니다. 처음 열면 마지막 거래가 있는 달의 1일부터 마지막 거래일까지 선택됩니다.
- **KPI 카드 4종**

  | 카드 | 의미 | 출처 |
  | --- | --- | --- |
  | 총 계좌 수 | 원장 전체의 고유 계좌 수(송신·수신 합집합) | SQLite 원장 |
  | 활성 계좌 수 | 선택 기간에 송금 또는 수취한 계좌 수 | SQLite 원장 |
  | 거래 수 | 선택 기간의 전체 거래 수와 일별 미니 막대 그래프 | SQLite 원장 |
  | 이상 탐지 건수 | 선택 기간에 `is_alert=true`로 판정된 경보 수와 일별 미니 막대 그래프 | Results API |

### 2. 일별 거래 추이

| 건수 | 비율 |
| --- | --- |
| ![일별 거래 추이 - 건수](docs/images/daily_trend.png) | ![일별 거래 추이 - 비율](docs/images/daily_trend_ratio.png) |

- 하루 전체 거래를 **기타 원장 거래 / 중위험 경보 / 고위험 경보**로 나눈 누적 영역 차트입니다(Altair).
- 경보는 원장의 거래 시각으로 날짜를 배정하므로 세 영역의 합은 그날 원장의 전체 거래 수와 같습니다.
- `건수` / `비율` 토글로 절대 건수와 일별 구성비를 바꿔 볼 수 있고, 마우스를 올리면 날짜별 합계와 구간별 값이 툴팁으로 표시됩니다.
- 위험 등급은 모델 점수 기준입니다: `0.90` 이상 **고위험**, 그 미만의 경보는 **중위험**.
- 경보 조회에 실패하거나 원장과 대조할 수 없으면 안내 문구와 함께 원장 전체 거래만 표시합니다.

### 3. 탐지 유형별 경보

| 도넛 차트 | 기타 탐지 유형 팝오버 |
| --- | --- |
| ![탐지 유형별 경보](docs/images/typology_donut.png) | ![기타 탐지 유형](docs/images/other_types_popover.png) |

- 선택 기간 경보를 모델이 예측한 **탐지 유형(`predicted_typology`)**별로 집계한 도넛 차트입니다. 가운데에 총 경보 수를 표시합니다.
- 건수가 많은 상위 유형만 색으로 구분하고 나머지는 `기타 유형`으로 묶습니다. `기타 탐지 유형` 버튼을 누르면 묶인 유형별 건수와 비율 막대를 볼 수 있습니다.
- 유형 값이 없으면 추정하지 않고 `미제공`으로 따로 표시합니다.

### 4. 이상거래 탐지 내역

![이상거래 탐지 내역](docs/images/alert_list.png)

- 경보 목록을 한 페이지에 7건씩 보여 주고, 페이지 번호는 5개 단위로 묶어 이동합니다.
- 각 행에는 **탐지 계좌(송신·수취), 거래 ID, 거래 일시, 거래 금액·통화, 탐지 유형, 위험 점수 막대**가 표시됩니다. 계좌 번호는 `123-456-7890` 형태로 끊어 읽기 쉽게 보여 줍니다.
- 탐지 유형마다 의미에 맞는 아이콘과 색 계열(구조화·분산형, 다단계 계층형, 행동 변화형, 네트워크형, 대액·송장형)을 붙입니다.
- 행을 클릭하면 오른쪽 **선택 거래 관계망**이 그 거래로 바뀝니다. 기간을 바꾸면 현재 정렬 기준의 첫 번째 경보가 자동으로 선택됩니다.

![정렬 메뉴](docs/images/alert_sort_menu.png)

- `거래 일시` · `거래 금액` · `위험 점수` 헤더를 누르면 오름차순/내림차순을 고를 수 있습니다(기본: 위험 점수 높은 순).
- 금액은 통화가 다르면 비교할 수 없으므로 **같은 통화 안에서만** 금액순으로 정렬합니다.

### 5. 선택 거래 관계망 (XAI)

| 관계망 | 거래선 클릭 시 상세 |
| --- | --- |
| ![선택 거래 관계망](docs/images/network_graph.png) | ![거래선 상세](docs/images/network_graph_info.png) |

- 선택한 경보의 XAI 설명(`graph_snapshot`)에 포함된 주변 거래를 Cytoscape.js 그래프로 그립니다.
- **노드(계좌)** 색은 그 계좌가 관련된 경보 중 가장 높은 점수의 위험 등급입니다(고위험 · 중위험 · 정상).
- **거래선** 색과 굵기는 XAI 중요도입니다: 최고 중요도 / 0.5 이상 / 0 초과 ~ 0.5 미만 / 0 또는 미제공. 선택한 경보 거래는 굵은 빨간 점선으로 강조합니다.
- 거래선을 클릭하면 거래 ID, 송신 → 수신 계좌, 금액·통화, XAI 중요도가, 노드를 클릭하면 계좌 ID와 위험 등급이 표시됩니다.
- 하단에 연결 계좌 수와 송금 거래 수를 요약합니다.
- XAI 설명이 아직 없으면 Results API에 설명 작업을 요청하고 잠시 상태를 확인합니다. 원장에서 송금 방향을 확인할 수 없는 거래는 추측해서 연결하지 않습니다.

### 6. STR 보고서 초안 내보내기

탐지 내역 오른쪽 위의 `Export` 버튼은 선택한 경보와 관계망으로 **의심거래보고서(STR) 초안 HTML**(`STR_<거래ID>.html`)을 만들어 내려받습니다.

1. 경보·관계망·XAI 중요도를 팀 공통 입력 형식으로 변환합니다(`reporting.py`).
2. LangGraph 파이프라인(`str_report.py`)이 **사실 계산 → LLM 소견 작성 → 검증**을 수행하고, 검증에 실패하면 최대 2회 다시 작성합니다.
3. 금액·계좌·거래 ID와 근거 거래 연결이 검증을 통과한 초안만 HTML로 내보냅니다.

생성된 보고서 예시는 [`str_report/str_report_example.png`](../str_report/str_report_example.png)에서 볼 수 있습니다.

> `OPENAI_API_KEY` 환경 변수나 `str_api_config.py`가 없으면 `Export` 버튼이 비활성화되고 "보고서 다운로드에는 서버의 OpenAI API 키가 필요합니다." 안내가 표시됩니다. 위 스크린샷은 키 없이 실행한 화면입니다.

## 데이터 흐름

```mermaid
flowchart LR
    DB[("SAML-D SQLite 원장<br/>data/saml_0708.sqlite3")]
    API["FraudGT Results API<br/>/api/alerts · /explanation"]
    L["ledger.py<br/>기간 통계 · 거래 상세"]
    A["api.py<br/>경보 조회 · XAI 설명 대기"]
    S["subgraph.py<br/>스냅샷 → 관계망"]
    APP["app.py<br/>Streamlit UI"]
    R["reporting.py + str_report.py<br/>STR 초안 (LangGraph)"]

    DB --> L --> APP
    API --> A --> APP
    L --> A
    A --> S --> APP
    APP -- Export --> R
```

| 화면 | 사용하는 데이터 |
| --- | --- |
| KPI · 일별 추이 | `ledger.overview()`, `ledger.period_stats()` + `api.get_alerts()` |
| 탐지 유형 · 탐지 내역 | `api.get_alerts()`: `GET /api/alerts`를 페이지 단위(최대 4개 동시)로 읽고 `is_alert=true`만 사용 |
| 관계망 | `api.get_graph()`: 경보 상세 → XAI 설명(`GET/POST /api/alerts/{id}/explanation`) → 원장 거래 상세 → `subgraph.build_subgraph()` |
| STR 보고서 | `reporting.create_report_formats()` → `str_report.generate_str_report()` |

반복 조회는 `st.cache_data`로 캐시합니다(원장 개요 1시간, 기간 통계·경보 5분, 관계망 10분). API 오류는 0건으로 캐시하지 않고 화면에 오류를 표시합니다.

## 디렉토리 구조

```text
aml-streamlit-dashboard/
├── app.py                  # Streamlit 화면: KPI, 추이, 유형 도넛, 탐지 내역, 관계망, Export
├── api.py                  # Results API 클라이언트: 경보 페이지 조회, XAI 설명 요청·대기, 관계망 조립
├── ledger.py               # 읽기 전용 SQLite 원장 조회 (SAML_DB_PATH로 교체 가능)
├── subgraph.py             # XAI graph_snapshot + 원장 거래 → nodes/edges 변환
├── reporting.py            # 대시보드 데이터 → STR 입력 변환, 보고서 생성, PDF 변환 유틸
├── str_report.py           # LangGraph STR 초안 생성·검증 모듈
├── dashboard.css           # 대시보드 스타일 (레이아웃, 카드, 표, 애니메이션)
├── alert_table/index.html  # 이전 버전의 경보 표 컴포넌트 (현재 app.py에서는 사용하지 않음)
├── data/
│   ├── saml_0708.sqlite3              # 기본 원장 (9,016건, 2023-06-28 ~ 2023-08-23)
│   └── saml_current_results.sqlite3   # 확장 원장 (12,273건, 2022-10-07 ~ 2023-08-23)
├── docs/images/            # README 스크린샷
└── requirements.txt
```

## 실행 방법

Python 3.12를 권장합니다.

```bash
cd aml-streamlit-dashboard
python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

브라우저에서 `http://localhost:8501`이 열립니다.

- Results API는 Render 무료 인스턴스에서 실행되므로, 한동안 호출이 없었다면 첫 조회에 수십 초가 걸릴 수 있습니다(`탐지 내역 조회 중…` 표시).
- 관계망 그래프는 CDN(cdnjs)에서 Cytoscape.js를 불러오므로 인터넷 연결이 필요합니다.

## 환경 변수

| 변수 | 기본값 | 설명 |
| --- | --- | --- |
| `FRAUDGT_RESULTS_URL` | `https://fraudgt-results-api.onrender.com` | 경보·XAI 설명을 조회할 Results API 주소 |
| `SAML_DB_PATH` | `data/saml_0708.sqlite3` | 사용할 SAML-D SQLite 원장 경로. 예: `data/saml_current_results.sqlite3` |
| `OPENAI_API_KEY` | (없음) | STR 보고서 생성에 필요. 같은 폴더의 `str_api_config.py`로도 설정할 수 있습니다(저장소에 올리지 않음). |

```bash
# 예: 확장 원장으로 실행
SAML_DB_PATH=data/saml_current_results.sqlite3 streamlit run app.py
```

```powershell
# Windows PowerShell
$env:SAML_DB_PATH = "data/saml_current_results.sqlite3"; streamlit run app.py
```

## 관련 문서

- [Results API 명세](../RESULTS_API.md)
- [SAML-D 원본 DB 사용법](../aml_database/SAML_README.md)
- [STR 보고서 모듈](../str_report/)
