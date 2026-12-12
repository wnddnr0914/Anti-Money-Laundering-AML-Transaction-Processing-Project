# Multi-FraudGT on SAML-D

Part 1·2는 탐지 피처 5종을 비교합니다. 선택 사항인 [Part 3](RUNBOOK.md#part3)은 완료된 B5를 동결하고 자금세탁 유형 17종을 분류하는 헤드만 학습합니다.

## Part 1·2 탐지 실험

IBM AML `HI-Small` 데이터로 실험한 Multi-FraudGT Part 1(M, B5, V)과 Part 2(T, MVT) 코드를
[SAML-D](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml) 데이터셋에서도 돌릴 수 있게 한 버전입니다.

**바뀐 것은 데이터 읽기뿐입니다.** 모델, 피처 정의, 분할 방식(시간순 70/15/15), 배치 크기, 학습 설정, 설정 파일(`configs/*.yaml`)은 원본 그대로입니다.
CSV 헤더를 보고 형식을 자동으로 판별하므로 HI-Small CSV도 예전과 똑같이 읽힙니다.

## 폴더 구성

```
part1-code/     Part 1 패키지 (fraudgt)       ← 원래 노트북에 base64로 들어 있던 코드
part2-code/     Part 2 패키지 (fraudgt_part2)
part3-code/     B5 유형 분류 학습과 평가 (Part 1 필요)
notebooks/
  Multi_FraudGT_SAML_D_Part1.ipynb
  FraudGT_SAML_D_Part2.ipynb
  FraudGT_SAML_D_Part3.ipynb
```

## 컬럼 매핑

| 코드 내부 필드 | HI-Small | SAML-D |
|---|---|---|
| timestamp (UTC 초) | `Timestamp` (분 단위) | `Date` + `Time` (초 단위 그대로) |
| 송신 계좌 | (`From Bank`, `Account`) | `Sender_account` |
| 수신 계좌 | (`To Bank`, `Account`) | `Receiver_account` |
| amount_received | `Amount Received` | `Amount` |
| amount_paid | `Amount Paid` | `Amount` |
| receiving_currency | `Receiving Currency` | `Received_currency` |
| payment_currency | `Payment Currency` | `Payment_currency` |
| payment_format | `Payment Format` | `Payment_type` |
| label | `Is Laundering` | `Is_laundering` |

- SAML-D에는 은행 ID가 없고 계좌 번호가 전역 고유값이므로 계좌 키의 은행 부분은 빈 문자열입니다.
- SAML-D는 금액 컬럼이 하나라서 `Amount`를 받은 금액과 보낸 금액 양쪽에 씁니다.
- Part 1·2는 `Sender_bank_location`, `Receiver_bank_location`, `Laundering_type`을 읽지 않습니다. Part 3은 `Laundering_type`을 정답으로만 사용합니다.

수정된 파일: `part1-code/fraudgt/data.py`, `part1-code/fraudgt/cli.py`(메타데이터 문구 2곳), `part2-code/fraudgt_part2/data.py`.

## 실행 순서 (Colab)

1. Drive의 `MyDrive/FraudGT/`에 `SAML-D.csv`, `part1-code/`, `part2-code/`를 올립니다.
2. `Multi_FraudGT_SAML_D_Part1.ipynb`를 실행해 M, B5, V를 학습합니다. 로그에 `data_id`와 `Plan <plan_id>`가 출력됩니다.
3. `FraudGT_SAML_D_Part2.ipynb`에서 `SHARED_DIR = DRIVE_ROOT / 'datasets/<data_id>'`, `B5_RUN_DIR = DRIVE_ROOT / 'runs/<plan_id>-B5'`로 바꾼 뒤 실행합니다.

결과는 데이터 해시 기반 ID로 저장되므로 같은 `DRIVE_ROOT`의 HI-Small 결과와 섞이지 않습니다.
