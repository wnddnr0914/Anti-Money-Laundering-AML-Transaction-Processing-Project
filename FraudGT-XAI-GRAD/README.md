# FraudGT XAI — GRAD

FraudGT가 이상거래로 탐지한 거래를 대상으로, 주변 거래별 중요도를 계산하는 XAI 모듈임. 학습된 모델과 저장된 Test 예측을 사용하며 모델을 다시 학습하지 않음.

GNNExplainer 저자 코드의 GRAD 원리를 참고하여, FraudGT의 거래 연결 마스크에 대한 예측 클래스 손실 gradient를 계산하도록 구현함. 공식 GRAD 구현을 그대로 실행하는 방식은 아님.

## 파일 구성

| 경로 | 역할 |
|---|---|
| `strict_grad.py` | 메인 실행 파일. 입력 준비·동작 검사·거래별 GRAD 계산 및 결과 저장 |
| `vendor/explain_message.py` | 모델의 attention 합산에 거래 마스크를 연결하는 어댑터 |
| `source/src/multi_fraudgt/` | 설명 대상 모델과 전처리·샘플러 소스 |
| `prepare_bundle.py` | 모델 ZIP의 가중치·설정·Test 예측 파일 검증 및 준비 |
| `export_api_compat.py` | 기존 API용 결과 내보내기 |
| `requirements.txt` | 실행 의존성 |

## 설치

코드 폴더에서 실행함.

```bash
conda create -n fraudgt-grad python=3.11 -y
conda activate fraudgt-grad
python -m pip install -r requirements.txt
```

## 실행

모델 ZIP과 원본 CSV는 별도로 준비함. 아래 경로를 실제 파일 경로로 변경함. 모델 ZIP은 이 코드와 대응하는 strict 모델의 가중치·메타데이터·전체 Test 예측을 포함해야 함. 가중치 파일 하나만으로는 실행되지 않음.

```bash
python prepare_bundle.py --zip "모델 ZIP 경로"
python strict_grad.py run --csv "원본 CSV 경로" --output-name explanations-my-run
```

첫 번째 명령은 자료 준비 시 실행함. 두 번째 명령은 전처리 → 모델과 저장된 예측 대조·gradient 검사 → 저장된 Test 경보 거래별 중요도 계산 → JSON·CSV 저장 순서로 진행함. 기본 장치는 CUDA이며 CPU 실행은 두 번째 명령에 `--device cpu`를 추가함.

## 계산 결과의 의미

거래별 마스크를 모두 1로 둔 상태에서 예측 클래스 손실의 gradient를 계산함. 같은 원본 거래의 마스크는 양방향 관계와 여러 층에서 공유함.

```text
원시 중요도 = |예측 클래스 손실을 거래 마스크로 미분한 값|
최종 중요도 = 원시 중요도 / 해당 설명의 주변 거래 중 최대 원시 중요도
```

모든 원시 중요도가 0이면 최종 중요도도 0으로 저장함. 대상 거래 자체는 중요도 목록에서 제외함.

- 점수는 설명 한 건 안에서 주변 거래를 비교하는 상대적 민감도임.
- `0.8`은 그 설명의 최대 원시 중요도의 80%이며, 기여율이나 이상거래 확률이 아님.
- `0`은 현재 입력에서 계산된 gradient가 0이라는 뜻이며, 해당 거래를 제거해도 영향이 없다는 보장은 아님.
- 서로 다른 대상 거래의 중요도를 절대값처럼 직접 비교하지 않음.

## 출력

```text
explanations-my-run/
├─ individual_json/     # 대상 거래별 설명 JSON
├─ diagnostics/         # 원시 중요도와 진단 정보
├─ explanations.csv    # 결과 CSV
└─ complete.json       # 완료 기록
```
