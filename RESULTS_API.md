# FraudGT Results API

- [API 명세와 호출 예제](#fraudgt-results-api-명세)
- [데이터베이스와 SQL](#results-api-데이터베이스와-sql)
- [빌드, 배포와 운영](#results-api-빌드-배포와-운영)

## FraudGT Results API 명세

기준일 2026-12-08 KST. 운영 OpenAPI와 서비스 구현을 대조했습니다. [Swagger UI](https://fraudgt-results-api.onrender.com/docs) · [OpenAPI JSON](https://fraudgt-results-api.onrender.com/openapi.json) · [API 소스 저장소](https://github.com/wnddnr0914/fraudgt-results-api)

### 연동 정보

- 기본 주소는 `https://fraudgt-results-api.onrender.com`입니다. 이 주소 하나에서 목록, 상세, 유형 분석, Explanation을 제공합니다.
- 운영 데이터는 strict 테스트 평가에서 Head 2 결과가 저장된 거래 1,698건입니다. 이 중 유형 신뢰도 0.5 미만은 621건입니다. 검증 세트(val)는 현재 공개 데이터에 포함되지 않습니다.
- 거래 ID는 SAML-D 원본 SQLite의 `transactions.transaction_id`입니다. 목록에서 받은 값을 상세·유형 분석·설명 요청에 그대로 전달합니다.
- 경로 변수 `transaction_id`는 1~160자의 영문·숫자·밑줄·하이픈을 허용합니다. 각 요청 객체의 명세에 없는 필드는 허용되지 않습니다.
- 응답은 JSON입니다. 주소에 호출하는 프런트엔드의 Origin을 배포 환경의 `CORS_ORIGINS`에 등록합니다. 기본값은 `http://localhost:3000,http://localhost:5173`입니다. CORS는 GET, POST 및 `Content-Type`을 허용하며 자격 증명 전송은 꺼져 있습니다. 현재 호출 계약에는 API 키나 인증 헤더가 없습니다.
- 설명의 `graph_snapshot`은 기존 설명 입력 그래프의 스냅샷입니다. 별도 그래프 조회 API나 실시간 모델 추론은 이 Results 서비스 범위에 포함되지 않습니다.

### 경로

| 메서드와 경로 | 성공 응답 | 기능 |
| --- | --- | --- |
| `GET /api/alerts` | 200 | 기간과 점수에 맞는 거래 목록 |
| `GET /api/alerts/{transaction_id}` | 200 | 단건 거래 상세 |
| `GET /api/alerts/{transaction_id}/analysis` | 200 | 이진 점수와 Head 2 유형 예측 |
| `POST /api/alerts/{transaction_id}/explanation` | 202 | 저장된 설명에 대한 요청 생성 또는 기존 요청 반환 |
| `GET /api/alerts/{transaction_id}/explanation` | 200 | 요청 상태 또는 완료된 중요도 결과 조회 |
| `GET /health` | 200 | 배포 SQLite의 조회 가능 여부. 실패 시 503 |
| `GET /openapi.json`, `GET /docs` | 200 | 기계 판독 명세와 Swagger UI |

### 목록과 상세

#### 목록 쿼리

| 이름 | 타입 | 규칙 |
| --- | --- | --- |
| `start` | 날짜·시간 | 필수. UTC 또는 오프셋을 포함한 ISO 8601. 경계 포함 |
| `end` | 날짜·시간 | 필수. UTC 또는 오프셋을 포함한 ISO 8601. 경계 제외 |
| `page` | 정수 | 1 이상. 기본 1 |
| `page_size` | 정수 | 1~100. 기본 20 |
| `min_score` | 숫자 | 0~1. 생략하면 저장된 유형 후보 전체에 기간 조건을 적용 |

서버는 날짜·시간의 UTC 값으로 `start <= timestamp < end`를 적용합니다. `start >= end`면 400입니다. `min_score`는 이진 이상 점수 `fraud_score`의 추가 하한입니다. 유형 신뢰도에 대한 하한은 없습니다. 결과는 `timestamp DESC, transaction_id DESC` 순서로 반환합니다.

목록 응답은 `{total, page, page_size, alerts}`입니다. `total`은 필터 적용 후 페이지 분할 전 건수입니다. 빈 결과나 범위를 벗어난 페이지도 200이며 `alerts`는 빈 배열입니다. 상세는 목록의 단일 항목과 같은 필드를 반환합니다.

#### 거래 응답 필드

| 필드 | 타입 | 의미 |
| --- | --- | --- |
| `transaction_id` | 문자열 | SAML-D 원본 거래 PK |
| `timestamp` | 날짜·시간 문자열 | UTC |
| `sender_account`, `receiver_account` | 문자열 | 송금·수취 계좌 식별자 |
| `amount` | 숫자 | 송금 통화 기준 금액. 0 이상 |
| `currency` | 문자열 | 원본 `payment_currency` 표기. ISO 통화 코드로 변환하지 않음 |
| `fraud_score` | 숫자 | Head 1 이진 이상 점수. 0~1 |
| `is_alert` | 불리언 | 저장된 평가의 경보 여부 |
| `model_version` | 문자열 | 이진 평가 실행의 모델 버전 |
| `predicted_typology` | 문자열 또는 null | Head 2에서 확률이 가장 높은 유형 |
| `typology_confidence` | 숫자 또는 null | 해당 유형의 신뢰도. 0~1 |
| `typology_model_version` | 문자열 또는 null | 현재 적재 규칙은 이진 모델 버전에 `-head2`를 붙임 |
| `status` | 문자열 | 현재 `unreviewed` |

유형 필드는 호환 명세에서 null을 허용합니다. 현재 공개 거래는 유형과 신뢰도가 둘 다 저장된 행이므로 값이 들어 있습니다. `is_alert`의 기준은 원본 평가 실행의 이진 임계값입니다.

### 유형 분석

응답 필드는 `transaction_id`, `fraud_score`, `model_version`, `typology`, `evidence`입니다. `typology` 안에는 `predicted_type`, `confidence`, `verification_status`, `model_version`이 있습니다. `confidence`는 0~1이며 현재 결과의 `verification_status`는 `unverified`입니다. 명세는 `typology: null`과 `verified`·`rejected` 상태도 허용합니다.

`evidence`는 현재 `null`입니다. 호환 명세에서 객체가 들어가는 경우의 필드는 `related_transaction_ids: string[]`, `account_path: string[]`, `description: string`입니다. Explanation의 거래별 중요도는 별도 경로에서 조회합니다.

### Explanation 요청과 조회

POST의 선택 JSON 본문은 `model_version` 필드 하나를 허용합니다. 필드를 생략하거나 null로 두면 거래에 저장된 버전을 사용합니다. GET에서는 `model_version`을 선택 쿼리로 보냅니다. 두 요청에 명시하는 모델 문자열은 1~100자이며, `strict` 또는 거래 상세의 전체 `model_version`을 받습니다. 거래에 저장된 버전과 일치하지 않으면 409입니다.

- 설명을 요청하기 전의 GET은 `not_requested`와 null 설명 ID·스냅샷, 빈 중요도 배열을 반환합니다.
- 첫 POST는 202와 `pending`을 반환합니다. 응답 필드는 `transaction_id`, `explanation_id`, `status`, `model_version`입니다.
- 후속 GET은 저장된 JSON을 반환하고 첫 완료 시각을 기록합니다. 새 설명 작업을 계산하는 대신 적재된 결과를 사용합니다.
- 같은 `(transaction_id, model_version)`의 POST는 202와 같은 설명 ID를 반환합니다. 이전 조회에서 완료됐다면 POST 응답의 상태도 `completed`입니다. ID는 거래 ID와 모델 버전을 NUL 문자로 이어 SHA-256을 계산한 값에 `EXP-`를 붙입니다.
- 명세의 POST 상태는 `pending`, `completed`, `failed`입니다. GET은 여기에 `not_requested`를 포함합니다. 현재 운영 CSV는 완료된 설명만 적재합니다.

#### GET 응답 필드

| 필드 | 타입 | 의미 |
| --- | --- | --- |
| `transaction_id` | 문자열 | 설명 대상 거래 |
| `explanation_id` | 문자열 또는 null | 해당 거래·공개 모델 버전의 API 요청 ID |
| `status` | 문자열 | 요청 상태 |
| `method` | 문자열 | 허용 값은 `GNNExplainer`, `GRAD`. 현재 완료된 결과는 `GRAD` |
| `model_version` | 문자열 | 거래 상세와 같은 공개 strict 모델 버전 |
| `graph_snapshot` | 객체 또는 null | 원본 설명의 입력 그래프 정보 |
| `edge_importance` | 객체 배열 | 항목은 `{transaction_id, importance}`. 중요도는 0~1 |
| `error` | 오류 객체 또는 null | 오류 객체 필드는 `code`, `message`, `details` |

`graph_snapshot`은 `graph_id`, `transaction_id`, `model_version`, `preprocessing_version`, `sampler`, `seed`, `hops`, `lookback_days`, `edge_transaction_ids`, `node_account_ids`를 포함합니다. `seed`, `hops`, `lookback_days`는 정수입니다. 홉은 1~3, 탐색 기간은 1~30일입니다. 마지막 두 필드는 문자열 배열입니다. 나머지 스냅샷 필드는 문자열입니다.

`graph_snapshot.model_version`의 현재 값은 원본 설명의 `fraudgt-two-head-v1`입니다. 공개 strict 버전과 원본 설명 버전은 별도 필드이며 동일 체크포인트에서 생성됐는지 검증되지 않았습니다. 요청 전의 빈 응답에서 `method` 기본값은 `GNNExplainer`입니다. 화면은 상태가 `completed`일 때 중요도를 해석하고 `GRAD`를 허용합니다.

### 오류 처리

| HTTP | 코드 | 상황 |
| --- | --- | --- |
| 400 | `INVALID_PERIOD` | 시작 시각이 종료 시각 이상 |
| 404 | `ALERT_NOT_FOUND` | 거래가 공개 데이터에 없거나, Explanation 대상 거래의 `is_alert`가 false |
| 404 | `EXPLANATION_NOT_FOUND` | 거래·모델 버전에 공개된 설명 행이 없음 |
| 409 | `MODEL_VERSION_MISMATCH` | Explanation에서 저장된 버전과 다른 명시적 버전을 요청 |
| 422 | `VALIDATION_ERROR` | 누락·형식 오류·범위 위반 등 요청 검증 실패 |
| 500 | `INTERNAL_ERROR` | 내부 처리 또는 설명 DB 연결 실패 |
| 503 | 해당 없음 | `/health`의 로컬 SQLite 조회 실패 또는 빈 결과 DB |

일반 오류는 `{"error":{"code":"…","message":"…","details":[]}}`입니다. 422의 `details` 항목에는 `loc`, `type`, `message`가 있습니다. 프레임워크 HTTP 예외는 `HTTP_ERROR`로 감쌉니다. `/health`는 별도 응답인 `{"status":"ok"}` 또는 `{"status":"unavailable"}`를 사용합니다. 이 확인 경로는 SQLite를 검사합니다.

### 호출 순서 예시

아래 POSIX 셸 예제는 `jq`로 목록에서 받은 거래 ID를 추출합니다. PowerShell에서는 `curl` 대신 `curl.exe` 또는 `Invoke-RestMethod`를 사용합니다. Explanation POST는 운영 DB에 요청 상태를 기록하며, 뒤이은 첫 GET도 완료 시각을 기록할 수 있습니다.

```bash
base='https://fraudgt-results-api.onrender.com'
curl -fsS "$base/health"
listing="$base/api/alerts?start=2023-07-05T00:00:00Z&end=2023-08-24T00:00:00Z&page=1&page_size=1"
tx=$(curl -fsS "$listing" | jq -er '.alerts[0].transaction_id')
curl -fsS "$base/api/alerts/$tx"
curl -fsS "$base/api/alerts/$tx/analysis"
curl -fsS -i -X POST "$base/api/alerts/$tx/explanation" \
  -H 'Content-Type: application/json' -d '{"model_version":"strict"}'
curl -fsS "$base/api/alerts/$tx/explanation?model_version=strict"
```

운영 검증에서 POST 202, GET 200·`completed`·`GRAD`, 같은 거래 ID와 설명 ID를 확인했습니다.

## Results API 데이터베이스와 SQL

### 데이터 흐름

```mermaid
flowchart LR
    A["SAML-D 원본 SQLite"] --> B["build_data.py"]
    C["strict 평가 ZIP · test Parquet"] --> B
    B --> D["배포 SQLite · results"]
    D --> E["FastAPI · Render"]
    D --> F["publish_explanations.py"]
    G["Explanation CSV"] --> F
    F --> H["Supabase · aml.test_explanation_results"]
    H --> E
    E --> I["Supabase · aml.test_explanation_requests"]
    I --> E
```

목록·상세·유형 분석은 배포용 SQLite를 읽습니다. 설명은 SQLite에서 거래·경보·공개 모델 버전을 먼저 확인한 뒤 Supabase에서 같은 키의 설명과 요청 상태를 처리합니다. SQLite와 PostgreSQL은 애플리케이션에서 동일한 거래 ID로 연결합니다.

#### 데이터 기준

| 항목 | 현재 배포 |
| --- | --- |
| 데이터셋 | SAML-D `SAML_D_V1` |
| 공개 범위 | strict 평가의 테스트 세트에서 Head 2 유형과 신뢰도가 저장된 1,698건 |
| 공개된 거래 시각 | UTC `2023-07-05T16:42:45Z`~`2023-08-23T10:53:52Z` |
| 저신뢰 유형 | 621건이 Head 2 신뢰도 0.5 미만 |
| 이진 경보 기준 | 평가 ZIP의 이진 임계값 0.5. 공개된 1,698건은 모두 `is_alert = true` |
| 공개 이진 모델 버전 | `44d2807db0dcd5b12684fd9390f385e25324804ff49144627122dad21d25672a` |
| 유형 버전 | 공개 이진 버전 뒤에 `-head2` |
| 설명 데이터 | 같은 테스트 거래의 `GRAD` 결과 1,698건. CSV 원본 버전은 `fraudgt-two-head-v1` |

`fraud_score`는 이상 탐지 점수, `typology_confidence`는 최고 확률 유형의 신뢰도, `edge_importance[].importance`는 특정 설명 그래프에서의 거래 중요도입니다.

### SAML-D 원본 SQLite

팀에서 공유하는 `saml.sqlite3`의 정의는 이 저장소의 [SAML-D DDL](aml_database/saml_schema.sql)과 [사용법](aml_database/SAML_README.md)에 있습니다.

| 테이블 | 키와 관계 | Results API 생성에 사용하는 데이터 |
| --- | --- | --- |
| `saml_datasets` | PK `dataset_id`. `csv_sha256` 고유 | 평가 manifest와 해시, 바이트 수, 행 수를 대조 |
| `transactions` | PK `transaction_id`. `dataset_id`는 데이터셋 FK. `(dataset_id, source_row)` 고유 | 원본 거래 ID, 시각, 송금·수취 계좌, 금액, 송금 통화 |
| `transaction_labels` | PK 및 FK `transaction_id` | 평가 정답 보관. 배포 결과 적재나 API 필드에는 사용하지 않음 |

평가 Parquet의 내부 ID 대신, 평가의 `source_row`와 일치하는 원본 거래 PK를 선택합니다. `source_row`는 원본 CSV의 헤더를 제외한 1부터 시작하는 행 번호입니다. 예시로 원본 행 `123`의 키가 `TX_SAML_D_V1_0000000123`이면, 같은 ID가 API 거래 키가 됩니다.

```sql
-- 원본 SQLite의 데이터셋 식별
SELECT dataset_id, csv_size_bytes, row_count
FROM saml_datasets
WHERE csv_sha256 = ?;

-- 확인한 데이터셋과 평가 Parquet의 source_row 사용
SELECT transaction_id, timestamp, sender_account, receiver_account, amount, payment_currency
FROM transactions
WHERE dataset_id = ? AND source_row = ?;
```

`build_data.py`는 ZIP의 `data/dataset_manifest.json`, `evaluation/test_manifest.json`과 테스트 Parquet 청크를 사용합니다. 원본 CSV 식별 정보, 평가 범위와 행 수, 청크의 바이트 수·SHA-256 및 연속 구간을 검사합니다. 유형명과 신뢰도가 같이 저장된 행에서 모델 버전, 유형 이름, 이진 점수와 경보 판정의 일관성을 검사합니다. 이 빌드는 Parquet의 최고 확률 유형과 신뢰도를 그대로 보존하며, 유형 확률을 다시 계산하거나 0.5 미만을 걸러내지 않습니다. 원본 시각은 평가 manifest의 시간대를 적용해 UTC로 변환하고 Parquet 시각과 비교합니다. 원본 금액은 유한한 음이 아닌 숫자로 변환합니다. 출력은 임시 SQLite를 작성한 뒤 최종 경로로 교체합니다.

### 배포용 SQLite `data/results.sqlite3`

```sql
CREATE TABLE results (
    transaction_id TEXT PRIMARY KEY NOT NULL,
    source_row INTEGER NOT NULL UNIQUE CHECK (source_row > 0),
    split TEXT NOT NULL CHECK (split = 'test'),
    timestamp TEXT NOT NULL,
    sender_account TEXT NOT NULL,
    receiver_account TEXT NOT NULL,
    amount REAL NOT NULL CHECK (amount >= 0),
    currency TEXT NOT NULL,
    fraud_score REAL NOT NULL CHECK (fraud_score BETWEEN 0 AND 1),
    is_alert INTEGER NOT NULL CHECK (is_alert IN (0, 1)),
    model_version TEXT NOT NULL,
    predicted_typology TEXT NOT NULL,
    typology_confidence REAL NOT NULL CHECK (typology_confidence BETWEEN 0 AND 1),
    typology_model_version TEXT NOT NULL
);

CREATE INDEX results_period_idx
ON results (timestamp DESC, transaction_id DESC, fraud_score);
```

`timestamp`는 UTC를 고정 소수점 여섯 자리와 `+00:00`으로 기록하는 ISO 8601 텍스트입니다. 따라서 날짜 문자열 순서가 시간 순서와 맞습니다. `currency`는 원본 `payment_currency`입니다. `source_row`와 `split`은 적재 확인용 내부 컬럼입니다. 앱은 SQLite를 `mode=ro`로 엽니다. `results_period_idx`의 선두 두 컬럼은 목록 정렬과 같고, `fraud_score`가 인덱스에 포함되어 건수 조회의 점수 조건에 사용됩니다.

빌더는 아래 INSERT에 검증된 행을 순서대로 바인딩합니다.

```sql
INSERT INTO results (
    transaction_id, source_row, split, timestamp, sender_account, receiver_account,
    amount, currency, fraud_score, is_alert, model_version,
    predicted_typology, typology_confidence, typology_model_version
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
```

#### 목록·상세·유형 분석 SQL

목록의 count와 page를 하나의 읽기 트랜잭션에서 실행합니다. 바인딩 순서는 UTC 시작, UTC 종료, 최소 이진 점수, 페이지 크기, 오프셋입니다. 최소 점수를 생략하면 0, 오프셋은 `(page - 1) * page_size`입니다. 오프셋이 `total` 이상이면 페이지 쿼리를 생략합니다.

```sql
BEGIN;

SELECT COUNT(*)
FROM results
WHERE timestamp >= ? AND timestamp < ? AND fraud_score >= ?;

SELECT transaction_id, timestamp, sender_account, receiver_account, amount, currency,
       fraud_score, is_alert, model_version, predicted_typology, typology_confidence,
       typology_model_version
FROM results
WHERE timestamp >= ? AND timestamp < ? AND fraud_score >= ?
ORDER BY timestamp DESC, transaction_id DESC
LIMIT ? OFFSET ?;

COMMIT;
```

상세와 유형 분석은 아래 단건 조회를 공유합니다. 분석 응답에서는 유형명과 신뢰도, 유형 버전을 `typology` 안에 배치합니다. 거래 상태는 API 스키마의 기본값 `unreviewed`이고, 유형 검증 상태는 `unverified`입니다.

```sql
SELECT transaction_id, timestamp, sender_account, receiver_account, amount, currency,
       fraud_score, is_alert, model_version, predicted_typology, typology_confidence,
       typology_model_version
FROM results
WHERE transaction_id = ?;
```

`/health`는 SQLite를 열고 상세가 사용하는 거래 SELECT에서 행이 하나라도 조회되는지 확인합니다.

```sql
SELECT 1 FROM (
    SELECT transaction_id, timestamp, sender_account, receiver_account, amount, currency,
           fraud_score, is_alert, model_version, predicted_typology, typology_confidence,
           typology_model_version
    FROM results
) LIMIT 1;
```

### Supabase PostgreSQL `aml` 스키마

#### 테이블과 관계

| 테이블 | 주요 컬럼 | 제약 |
| --- | --- | --- |
| `aml.test_explanation_results` | `transaction_id text`, `model_version text`, `source_model_version text`, `result_json jsonb`. 모두 NOT NULL | PK `(transaction_id, model_version)` |
| `aml.test_explanation_requests` | 위 거래·모델 키, `requested_at timestamptz NOT NULL DEFAULT statement_timestamp()`, `completed_at timestamptz` | 복합 PK가 결과의 같은 키를 참조. 삭제 제한. 완료 시각은 null 또는 요청 시각 이상 |

`model_version`은 API가 공개하는 strict 버전, `source_model_version`은 적재 원본의 버전입니다. `result_json`은 원본 JSON을 JSONB로 보존합니다. 응답으로 만들 때만 최상위 `model_version`과 `explanation_id`를 API 값으로 매핑합니다. 내부 스냅샷 모델 버전은 유지합니다. 과거 CSV와 거래 ID·원본 버전은 같지만 내용이 다른 설명이 1,059건 있었으므로 이번 공개 결과는 strict 복합 키를 가진 테이블에 적재합니다.

두 테이블에는 행 수준 보안(RLS)이 켜져 있습니다. `aml_results_explanation_runtime` 그룹은 `aml` 스키마 USAGE와 두 테이블 SELECT 권한을 갖습니다. 요청 테이블에만 거래 ID·모델 버전 INSERT, 완료 시각 UPDATE를 허용합니다. DDL은 이 그룹에 대한 SELECT, 요청 INSERT·UPDATE 정책을 선언합니다. Render 전용 로그인은 그 그룹을 상속받습니다. 적재용 계정은 테이블, 역할, RLS 정책을 관리할 수 있는 별도 계정입니다.

```sql
CREATE SCHEMA IF NOT EXISTS aml;

-- This release can carry different results under the same legacy source key.
-- Key the publication by its Results API model version and retain provenance.
CREATE TABLE IF NOT EXISTS aml.test_explanation_results (
    transaction_id text NOT NULL,
    model_version text NOT NULL,
    source_model_version text NOT NULL,
    result_json jsonb NOT NULL,
    PRIMARY KEY (transaction_id, model_version)
);

CREATE TABLE IF NOT EXISTS aml.test_explanation_requests (
    transaction_id text NOT NULL,
    model_version text NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    completed_at timestamptz,
    PRIMARY KEY (transaction_id, model_version),
    FOREIGN KEY (transaction_id, model_version)
        REFERENCES aml.test_explanation_results (transaction_id, model_version) ON DELETE RESTRICT,
    CHECK (completed_at IS NULL OR completed_at >= requested_at)
);

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'aml_results_explanation_runtime') THEN
        CREATE ROLE aml_results_explanation_runtime NOLOGIN;
    END IF;
END
$$;

ALTER TABLE aml.test_explanation_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE aml.test_explanation_requests ENABLE ROW LEVEL SECURITY;
GRANT USAGE ON SCHEMA aml TO aml_results_explanation_runtime;
GRANT SELECT ON aml.test_explanation_results, aml.test_explanation_requests
    TO aml_results_explanation_runtime;
GRANT INSERT (transaction_id, model_version), UPDATE (completed_at) ON aml.test_explanation_requests
    TO aml_results_explanation_runtime;

DROP POLICY IF EXISTS test_explanation_results_read ON aml.test_explanation_results;
CREATE POLICY test_explanation_results_read ON aml.test_explanation_results
    FOR SELECT TO aml_results_explanation_runtime USING (true);

DROP POLICY IF EXISTS test_explanation_requests_read ON aml.test_explanation_requests;
CREATE POLICY test_explanation_requests_read ON aml.test_explanation_requests
    FOR SELECT TO aml_results_explanation_runtime USING (true);

DROP POLICY IF EXISTS test_explanation_requests_insert ON aml.test_explanation_requests;
CREATE POLICY test_explanation_requests_insert ON aml.test_explanation_requests
    FOR INSERT TO aml_results_explanation_runtime WITH CHECK (true);

DROP POLICY IF EXISTS test_explanation_requests_update ON aml.test_explanation_requests;
CREATE POLICY test_explanation_requests_update ON aml.test_explanation_requests
    FOR UPDATE TO aml_results_explanation_runtime USING (true) WITH CHECK (true);
```

위 DDL은 API 소스의 `sql/explanations.sql`에 있으며 `publish_explanations.py --apply`가 실행합니다.

#### 설명 요청과 조회 SQL

아래 `%s`는 Psycopg 매개변수입니다. 모든 경로는 먼저 SQLite 거래와 모델 버전을 확인한 다음 `(transaction_id, model_version)`을 바인딩합니다. POST는 공개된 설명에 대해서만 요청 행을 추가합니다.

```sql
INSERT INTO aml.test_explanation_requests (transaction_id, model_version)
SELECT transaction_id, model_version
FROM aml.test_explanation_results
WHERE transaction_id = %s AND model_version = %s
ON CONFLICT (transaction_id, model_version) DO NOTHING
RETURNING completed_at;

-- 삽입 결과가 비어 있으면 기존 요청의 상태를 조회한다.
SELECT completed_at
FROM aml.test_explanation_requests
WHERE transaction_id = %s AND model_version = %s;
```

GET은 요청이 생성된 경우에만 JSON을 반환 조회합니다. 결과를 응답 스키마로 검증한 뒤 미완료 요청에 완료 시각을 한 번 기록합니다. 해당 거래·모델의 설명 행이 없으면 `EXPLANATION_NOT_FOUND`입니다.

```sql
SELECT r.requested_at, r.completed_at,
       CASE WHEN r.requested_at IS NOT NULL THEN e.result_json END AS result_json
FROM aml.test_explanation_results AS e
LEFT JOIN aml.test_explanation_requests AS r USING (transaction_id, model_version)
WHERE e.transaction_id = %s AND e.model_version = %s;

UPDATE aml.test_explanation_requests
SET completed_at = statement_timestamp()
WHERE transaction_id = %s AND model_version = %s
  AND completed_at IS NULL;
```

#### Explanation CSV 적재 SQL

CSV 헤더는 `transaction_id,model_version,result_json`입니다. 적재 스크립트는 `SELECT transaction_id, model_version, split, is_alert FROM results`로 테스트 DB의 경보 키를 읽고 CSV를 전수 대조해 누락·추가·중복을 검사합니다. 완료된 `GRAD` JSON의 거래·원본 버전이 CSV와 스냅샷에서 일치해야 합니다. 중요도 거래 ID는 중복 없이 스냅샷의 거래 ID에 포함돼야 하며 타깃 거래는 중요도 목록에서 제외됩니다.

DDL을 별도 트랜잭션으로 적용한 후 적재 트랜잭션을 시작합니다. 임시 테이블에 검증한 행을 16건씩 JSONB 매개변수로 전송합니다. PostgreSQL이 동일 공개 키에 다른 원본 버전 또는 JSONB 내용을 가지고 있으면 적재 스크립트는 적재 트랜잭션을 롤백합니다. 동일 데이터 재적재는 행과 요청 상태를 보존합니다.

```sql
CREATE TEMP TABLE staged_explanations (
    transaction_id text NOT NULL,
    model_version text NOT NULL,
    source_model_version text NOT NULL,
    result_json jsonb NOT NULL,
    PRIMARY KEY (transaction_id, model_version)
) ON COMMIT DROP;

INSERT INTO staged_explanations
SELECT transaction_id, model_version, source_model_version, result_json
FROM jsonb_to_recordset(%s) AS records (
    transaction_id text, model_version text, source_model_version text, result_json jsonb
);

INSERT INTO aml.test_explanation_results
    (transaction_id, model_version, source_model_version, result_json)
SELECT transaction_id, model_version, source_model_version, result_json
FROM staged_explanations
ON CONFLICT (transaction_id, model_version) DO NOTHING;

SELECT 1
FROM staged_explanations AS s
JOIN aml.test_explanation_results AS e USING (transaction_id, model_version)
WHERE e.source_model_version IS DISTINCT FROM s.source_model_version
   OR e.result_json IS DISTINCT FROM s.result_json
LIMIT 1;
```

### 읽기 전용 점검 SQL

배포 SQLite에서 데이터 범위와 유형 신뢰도를 확인합니다.

```sql
PRAGMA integrity_check;
SELECT split, COUNT(*) AS row_count, SUM(is_alert) AS alert_count,
       SUM(typology_confidence < 0.5) AS confidence_under_half,
       MIN(timestamp) AS first_utc, MAX(timestamp) AS last_utc
FROM results
GROUP BY split;
```

Supabase SQL Editor에서 모델·원본 버전별 적재 건수와 요청 상태를 확인합니다. 현재 모델에 해당하는 결과는 1,698건이며, 요청 건수는 운영 조회에 따라 달라집니다.

```sql
SELECT model_version, source_model_version, result_json ->> 'method' AS method,
       COUNT(*) AS published_count
FROM aml.test_explanation_results
GROUP BY model_version, source_model_version, result_json ->> 'method'
ORDER BY model_version, source_model_version, method;

SELECT model_version,
       COUNT(*) FILTER (WHERE completed_at IS NULL) AS pending,
       COUNT(*) FILTER (WHERE completed_at IS NOT NULL) AS completed
FROM aml.test_explanation_requests
GROUP BY model_version;
```

## Results API 빌드, 배포와 운영


### 파일 위치와 용도

아래 명령은 백엔드 저장소에서 `app/`과 `requirements.txt`가 있는 폴더를 기준으로 실행합니다. 이 팀 저장소에서는 [README](README.md)에서 API 문서를 찾을 수 있습니다.

| 파일 | 위치와 용도 |
| --- | --- |
| strict 평가 ZIP | 빌드 입력. ZIP의 평가 메타데이터와 test Parquet가 결과 SQLite 생성에 사용됩니다. |
| `saml.sqlite3` | 빌드 입력. 거래 기본 키와 거래 기본 정보를 조회합니다. [원본 DB 사용법](aml_database/SAML_README.md) |
| `explanations.csv` | 설명 적재 입력. 헤더는 `transaction_id,model_version,result_json`이며 테스트 경보와 일대일로 대응해야 합니다. |
| `build_data.py` | 평가 ZIP과 원본 DB에서 API 전용 SQLite를 생성합니다. |
| `data/results.sqlite3` | 목록·상세·유형 분석이 읽는 배포 산출물입니다. 백엔드 배포에 함께 포함합니다. |
| `publish_explanations.py`, `sql/explanations.sql` | 설명 CSV 검증·일괄 적재 스크립트와 Supabase 스키마입니다. |
| `app/entrypoints/results.py` | 웹 서비스 진입점 `create_app`과 상태 확인 경로를 정의합니다. |
| `tests/test_contract.py`, `tests/test_build_data.py` | API 호환성과 테스트 전용 데이터 빌드 검증 코드입니다. |

원본 ZIP·SQLite·CSV와 비밀번호가 포함된 접속 URI는 문서 저장소에 추가하지 않습니다. 운영 웹 서비스에는 생성된 테스트 전용 `data/results.sqlite3`와 애플리케이션 파일을 배포하고, 설명 데이터는 Supabase에 적재합니다.

### 1. SQLite 빌드와 CSV 검증

현재 백엔드의 Python 버전은 `3.13.7`입니다. 런타임 요구 사항은 FastAPI `0.141.1`, Pydantic `2.13.4`, Uvicorn `0.52.3`, Psycopg `3.3.9`로 고정됩니다. 빌드에는 PyArrow `23.0.1`을 사용하고 Windows에서는 시간대 데이터 `tzdata==2025.3`도 설치됩니다.

PowerShell에서 아래 세 경로만 실제 파일 위치로 바꿉니다. 같은 배포용 SQLite를 재사용할 때는 빌드 명령을 생략할 수 있습니다.

```powershell
python -m venv .venv
$apiPython = '.\.venv\Scripts\python.exe'
& $apiPython -m pip install -r requirements.txt -r requirements-build.txt

$resultsZip = '.\inputs\strict-evaluation.zip'
$sourceDb = '.\inputs\saml.sqlite3'
$explanationsCsv = '.\inputs\explanations.csv'
& $apiPython build_data.py --zip $resultsZip --source-db $sourceDb --output data/results.sqlite3
& $apiPython publish_explanations.py --csv $explanationsCsv --results-db data/results.sqlite3
```

현재 배포 기준으로 `Validated 1,698 test explanations`를 확인합니다. 검증은 SQLite와 CSV를 읽어 테스트 경보 ID, 중복, 설명 구조, 그래프 ID, 버전 일치와 전체 커버리지를 확인합니다. `--apply` 없이 실행하면 PostgreSQL에 연결하지 않습니다.

### 2. Supabase에 설명 적재

Supabase 프로젝트의 **Connect**에서 PostgreSQL 관리자 URI를 준비합니다. 직접 연결에 필요한 IPv6를 사용할 수 없는 환경에서는 **Session pooler → URI**를 선택합니다. 화면에서 받은 호스트와 사용자 형식을 사용하고, 비밀번호 자리에는 해당 DB 계정의 비밀번호를 URI 인코딩해서 넣습니다. TLS 인증서 검증 설정은 Supabase 안내를 따릅니다. [Supabase PostgreSQL 연결](https://supabase.com/docs/guides/database/connecting-to-postgres)

비밀번호가 들어간 완성된 URI는 프롬프트가 뜬 다음 붙여넣습니다. 입력값은 화면에 가려집니다. 관리용 접속 권한은 아래 적재 단계에 사용합니다.

```powershell
$explanationImportSecret = Read-Host 'Supabase 관리자 PostgreSQL URI' -AsSecureString
$env:EXPLANATION_IMPORT_DATABASE_URL = [Net.NetworkCredential]::new('', $explanationImportSecret).Password
try {
    & $apiPython publish_explanations.py --csv $explanationsCsv --results-db data/results.sqlite3 --apply
    if ($LASTEXITCODE -ne 0) { throw 'Explanation 적재 실패' }
} finally {
    Remove-Item Env:EXPLANATION_IMPORT_DATABASE_URL
    Remove-Variable explanationImportSecret
}
```

`Published 1,698 test explanations`를 확인합니다. 동일한 거래·모델 버전으로 같은 내용의 CSV를 다시 적재해도 기존 요청 상태가 유지됩니다. 같은 키에 다른 내용이 있으면 결과 적재를 롤백합니다. [적재 SQL과 검증 쿼리](#explanation-csv-적재-sql)

배포용 로그인에는 스키마 초기화가 만든 `aml_results_explanation_runtime` 그룹을 부여합니다. 새 로그인이 필요한 경우 관리자 `psql`에서 아래를 실행합니다. `results_api_login`은 예시 계정 이름입니다. 전용 로그인이 이미 있으면 그 이름으로 `GRANT`만 실행합니다. 비밀번호는 `\password` 프롬프트에서 설정합니다.

```sql
CREATE ROLE results_api_login LOGIN;
\password results_api_login
GRANT aml_results_explanation_runtime TO results_api_login;
```

Session pooler를 사용할 때 위 전용 로그인의 URI 사용자 부분은 `results_api_login.<project-ref>` 형식입니다. 여기에는 전용 로그인에 설정한 비밀번호를 사용합니다. 이 URI는 Render의 `EXPLANATION_DATABASE_URL`에 저장합니다.

### 3. 로컬 실행

```powershell
& $apiPython -m uvicorn app.entrypoints.results:create_app --factory --host 127.0.0.1 --port 8000
```

Swagger는 `http://127.0.0.1:8000/docs`입니다. Explanation을 로컬에서 호출할 때는 실행 전에 검증 환경의 런타임 URI를 `EXPLANATION_DATABASE_URL`로 설정합니다. POST와 요청 상태를 변경하는 후속 GET은 해당 PostgreSQL에 상태를 기록할 수 있으므로 통합 테스트에서는 검증 환경을 사용합니다.

### 4. 기존 Render 서비스에 반영

기존 `fraudgt-results-api` 서비스는 같은 주소에서 새 커밋을 배포할 수 있습니다. Render에 연결된 백엔드 저장소의 추적 브랜치에 앱·SQL·의존성과 생성된 `data/results.sqlite3`를 포함합니다. Git 무시 규칙에 걸리는 경우 백엔드 폴더에서 이 산출물만 `git add -f -- data/results.sqlite3`로 추가합니다.

| Render 설정 | 값 |
| --- | --- |
| Runtime | Python 3 |
| Root Directory | 소스가 하위 폴더에 있으면 `fraudgt_results_api`, 루트에 있으면 공란 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `python -m uvicorn app.entrypoints.results:create_app --factory --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/health` |
| Python 버전 | 백엔드의 `.python-version` 또는 환경변수 `PYTHON_VERSION=3.13.7` |

| 환경변수 | 용도 |
| --- | --- |
| `EXPLANATION_DATABASE_URL` | Render **Environment**의 비밀값. 설명 조회와 요청 상태 기록에 쓰는 런타임 로그인 URI |
| `EXPLANATION_IMPORT_DATABASE_URL` | 관리자 적재 스크립트가 실행되는 쉘에만 임시 설정하는 URI |
| `RESULTS_DB_PATH` | SQLite 경로 재정의가 필요할 때 설정. 기본값은 백엔드의 `data/results.sqlite3` |
| `CORS_ORIGINS` | 프런트엔드 출처를 쉼표로 구분. 스킴·도메인·필요한 포트까지 포함하고 경로와 끝 슬래시는 생략. 미설정 시 `http://localhost:3000`, `http://localhost:5173` |
| `PORT` | Render가 웹 서비스에 제공하는 포트. 시작 명령에서 참조 |

**Environment → Edit**에서 런타임 값을 갱신합니다. 코드와 환경변수를 함께 바꿀 때는 **Save only**로 저장한 다음 해당 커밋을 배포합니다. 환경변수만 바꿀 때는 **Save and deploy**로 적용할 수 있습니다. 자동 배포가 꺼져 있으면 **Manual Deploy → Deploy latest commit**을 선택합니다. [Render 환경변수](https://render.com/docs/configure-environment-variables) · [Render 배포](https://render.com/docs/deploys#manual-deploys)

### 5. 운영 확인

서비스가 **Live**가 되면 먼저 읽기 요청으로 확인합니다. `/health`는 SQLite 상태만 검사합니다.

```powershell
$apiBase = 'https://fraudgt-results-api.onrender.com'
$period = 'start=2023-07-05T00%3A00%3A00Z&end=2023-08-24T00%3A00%3A00Z'

Invoke-RestMethod "$apiBase/health"
$listing = Invoke-RestMethod "$apiBase/api/alerts?${period}&page=1&page_size=1"
$listing | Select-Object total, page, page_size
$tx = $listing.alerts[0].transaction_id
Invoke-RestMethod "$apiBase/api/alerts/$tx"
Invoke-RestMethod "$apiBase/api/alerts/$tx/analysis"
```

현재 데이터에서 `/health`는 HTTP 200과 `{"status":"ok"}`를 반환합니다. 위 기간 조회의 `total`은 1,698이며 예시 거래 상세와 분석은 동일한 원본 `transaction_id`를 반환합니다. `/openapi.json`에서 네 경로에 정의된 다섯 API 동작을 확인할 수 있습니다.

Explanation은 요청 상태 기록을 확인할 수 있는 거래로 실행합니다. 아직 요청한 적이 없는 거래의 최초 POST에서 HTTP 202와 `pending`을 확인합니다. 첫 후속 GET에서는 HTTP 200과 `completed`, `GRAD`, 같은 `explanation_id`가 반환됩니다. 이미 완료한 거래는 다시 POST해도 HTTP 202와 기존 `completed` 상태 및 설명 ID를 반환합니다.

```powershell
$url = "$apiBase/api/alerts/$tx/explanation"
$submission = Invoke-WebRequest -UseBasicParsing -Method Post -Uri $url `
    -ContentType 'application/json' -Body '{"model_version":"strict"}'
$submission.StatusCode
$submission.Content | ConvertFrom-Json
Invoke-RestMethod "${url}?model_version=strict" |
    Select-Object transaction_id, status, method, model_version, explanation_id
```

### 장애 확인

| 증상 | 확인할 곳 |
| --- | --- |
| `/health`가 503 | Render 빌드·시작 로그와 Root Directory, 배포된 SQLite 위치, `RESULTS_DB_PATH`를 확인합니다. |
| 목록·상세는 200이고 Explanation만 500 | `EXPLANATION_DATABASE_URL`, 대상 Supabase 프로젝트, DB 로그인, 런타임 그룹 권한을 확인합니다. `password authentication failed`가 있으면 pooler 사용자 형식과 해당 **DB 로그인** 비밀번호, URI 인코딩을 확인합니다. |
| Explanation에 `not_requested` | 해당 거래·모델 버전으로 먼저 POST합니다. 저장된 결과가 없는 거래라면 SQLite와 설명 CSV 커버리지를 대조합니다. |
| 거래가 404 | 원본 `transaction_id`와 현재 strict 테스트 데이터에 포함되는 거래인지 확인합니다. |
| 요청이 409 | `model_version`을 생략하거나 `strict`, 또는 같은 거래 상세가 반환한 전체 버전으로 다시 조회합니다. |
| 브라우저만 호출 실패 | 프런트엔드의 실제 Origin과 Render의 `CORS_ORIGINS`를 대조합니다. 완료 응답의 `GRAD`가 프런트 타입과 검사에서 허용되는지도 확인합니다. |

웹 서비스 코드는 Render의 기존 성공 배포로 되돌릴 수 있습니다. Supabase 데이터는 별도이므로 롤백하려는 앱과 DB의 모델 버전 및 스키마 호환성도 확인합니다. [Render 롤백](https://render.com/docs/rollbacks)
