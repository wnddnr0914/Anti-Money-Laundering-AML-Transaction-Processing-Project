# FraudGT 기반 이상거래 탐지 및 유형 예측

SAML-D 거래 데이터를 그래프로 구성하여 이상거래 점수와 자금세탁 유형을 예측하는 모델임. FraudGT 기반 GNN으로 거래 및 계좌의 연결 정보를 처리하며, 유형 예측에는 주변 거래 정보를 모으는 attention을 사용함.

전처리, 모델 학습, 평가 코드와 학습된 가중치를 포함함.

## 모델 구성

```text
SAML-D 거래 데이터
    ↓ 전처리·시간순 분할
대상 거래와 과거 주변 거래망 구성
    ↓
FraudGT 기반 GNN
    ├─ 이상거래 탐지 → 이상거래 점수
    └─ 대상 거래 특징 + 주변 거래 attention → 유형별 점수
```

- 데이터를 시간순으로 약 70:15:15의 Train·Val·Test로 분할함.
- 주변 거래망은 대상 거래보다 시각이 이른 거래를 사용하여 2홉으로 구성함. 샘플링 fanout은 `[50, 50]`임.
- 이상거래 탐지와 유형 분류를 단계별로 학습함. Attention 유형 분류 단계에서는 GNN과 탐지기를 동결함.
- 유형 분류는 17개 클래스를 사용함. 학습 정답은 실제 이상거래의 유형 라벨을 사용하며, 주변 거래망에는 정상·이상 거래가 함께 포함될 수 있음.

## 파일 구성

| 경로 | 내용 |
|---|---|
| `source/src/multi_fraudgt/data.py` | 데이터 전처리 및 분할 |
| `source/src/multi_fraudgt/sampling.py` | 과거 주변 거래망 구성 |
| `source/src/multi_fraudgt/model.py` | GNN, 이상거래 탐지기, 기본 유형 분류기 |
| `source/src/multi_fraudgt/training.py` | 기본 모델 학습 |
| `source/src/multi_fraudgt/evaluation.py` | 예측 및 평가 |
| `source/src/multi_fraudgt/cli.py` | 기본 모델 실행 진입점 |
| `source/configs/reference.yaml` | 학습 설정 |
| `frozen_type_attention.py` | Attention 유형 분류, 동결 검사 및 학습·평가 |
| `bundle/model/` | 학습된 GNN·탐지기·기본 유형 분류기 가중치와 설정 |
| `bundle/data/` | 전처리·분할 메타데이터 |
| `type_attention_runs/type-attention-v1/` | Attention 유형 분류 가중치와 평가 결과 |

## 설치

프로젝트 폴더에서 실행함.

```bash
conda create -n fraudgt-type python=3.11 -y
conda activate fraudgt-type
python -m pip install -r requirements.txt
python -m pip install -e source
```

원본 CSV는 별도로 준비함. 아래 명령의 `SAML-D.csv 경로`를 실제 경로로 변경함.

## 학습 및 평가

### 1. 기본 모델 학습

```bash
python -m multi_fraudgt --mode new --run-id samld-v1 --csv "SAML-D.csv 경로" --config source/configs/reference.yaml --drive-root model_runs --cache-dir .cache/model --device cuda --workers 4
```

전처리 → GNN·이상거래 탐지 학습 → 기본 MLP 유형 분류 학습 → 가중치 저장 → Val·Test 평가 순서로 진행함.

기본 설정은 탐지 단계 최대 500에폭·에폭당 256개 배치임. 매 에폭 Train 전체를 한 번 순회하는 일정은 아님. 기본 유형 분류는 최대 30에폭·patience 5로 학습함.

결과는 `model_runs/runs/samld-v1/`에 저장함.

```text
model_runs/runs/samld-v1/
├─ checkpoints/
├─ model/inference.pt
├─ model/inference_manifest.json
├─ data/
└─ evaluation/
```

중단 후에는 동일한 실행 ID와 경로로 이어서 실행함.

```bash
python -m multi_fraudgt --mode resume --run-id samld-v1 --csv "SAML-D.csv 경로" --drive-root model_runs --cache-dir .cache/model --device cuda --workers 4
```

새 실험은 다른 `--run-id`를 사용함.

### 2. Attention 유형 분류 학습

```bash
python frozen_type_attention.py check --csv "SAML-D.csv 경로"
python frozen_type_attention.py run --csv "SAML-D.csv 경로" --run-dir new_type_runs/type-attention-v1
```

`check`는 GNN·탐지기의 출력과 동결 상태를 검사함. `run`은 특징 추출 → 유형 분류 방식 비교 학습 → Val 기준 선택 → Test 평가를 수행함. 최대 30에폭·patience 5이며, GNN과 탐지기 가중치는 갱신하지 않음.

**현재 이 명령은 `bundle/`에 포함된 모델을 사용함. 1단계에서 새로 학습한 모델을 자동으로 불러오는 구조는 아님. 새 모델을 사용하는 경우 해당 모델 가중치와 전처리 메타데이터를 연결하는 작업이 필요함.**

유형 분류 결과와 가중치는 `new_type_runs/type-attention-v1/`에 저장함. 기본 실행 장치는 CUDA이며 CPU 실행은 `--device cpu`를 사용함.

## 저장된 평가 결과

포함된 가중치로 평가한 결과임. 새 학습 실행의 결과를 의미하지 않음.

이상거래 탐지는 SAML-D Test 1,425,728건 중 실제 이상거래 1,697건을 대상으로 평가함.

| 정밀도 | 재현율 | F1 | AP |
|---:|---:|---:|---:|
| 99.94% | 100.00% | 99.97% | 100.00% |

Attention 유형 분류는 Test의 실제 이상거래 1,697건을 대상으로 평가함. 위 이상거래 탐지 점수와 다른 평가임.

| 정확도 | Macro-F1 |
|---:|---:|
| 73.25% | 60.02% |

## 데이터 및 결과 저장

- 원본 CSV와 큰 전처리·특징 캐시는 포함하지 않음. 첫 실행 시 필요한 캐시를 생성함.
- 저장된 전체 Test 예측 parquet는 포함하지 않음. 유형 평가를 다시 실행할 때 실제 이상거래 전체를 평가하지만, 보관된 오탐 거래를 추가하는 부분은 실행되지 않음.
- 실행 결과는 로컬 파일로 저장함. API·DB 연동과 거래 중요도 설명 모듈은 이 패키지에 포함하지 않음.
- 원본 소스의 배포 조건과 저작권은 해당 원본을 따름.
