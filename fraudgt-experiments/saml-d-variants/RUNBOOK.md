# SAML-D 피처 조합 실험 실행 안내

이 폴더에서는 자금세탁 여부를 예측하는 B5, M, V, T, MVT를 비교합니다. 유형 분류까지 수행하는 [기존 SAML-D 실험](../saml-d/)과 [Small-HI 실험](../small-hi/)은 각각 별도 폴더에 있습니다. 데이터 컬럼 매핑은 [원본 안내](README.md)를 참고하세요.

## 1. Part 1에서 M, B5, V 학습

1. Google Drive의 `MyDrive/FraudGT/`에 `SAML-D.csv`, [part1-code](part1-code/), [part2-code](part2-code/)를 둡니다. 기존 코드가 있으면 별도 폴더를 사용하고 두 노트북의 데이터 경로와 코드 경로, 결과 저장 경로를 함께 맞춥니다.
2. [Part 1 노트북](notebooks/Multi_FraudGT_SAML_D_Part1.ipynb)을 Colab에서 엽니다.
3. **실행 셀의 `VARIANT = "V"`를 확인하세요.** 이 줄이 첫 설정 셀의 값을 덮어씁니다. 세 조합을 모두 학습하려면 Colab에서 실행 셀의 값을 `"all"`로 바꿉니다. 원본 그대로 실행하면 V만 학습합니다.
4. 결과에서 M, B5, V의 완료 상태를 확인하고 로그의 `data_id`와 `Plan` 뒤의 `plan_id`를 기록합니다.

## 2. Part 2에서 T, MVT 학습

[Part 2 노트북](notebooks/FraudGT_SAML_D_Part2.ipynb)의 다음 경로에 같은 데이터로 완료한 Part 1의 ID를 넣습니다.

| 설정 | DRIVE_ROOT 아래 상대 경로 |
|---|---|
| `SHARED_DIR` | `datasets/<data_id>` |
| `B5_RUN_DIR` | `runs/<plan_id>-B5` |

꺾쇠를 포함한 자리표시자를 실제 ID로 교체합니다. T와 MVT의 결과는 같은 SAML-D 실행의 B5와 비교합니다. 이 폴더에는 데이터셋과 학습 결과가 포함되어 있지 않습니다.

<a id="part3"></a>
## 3. B5에 자금세탁 유형 분류 추가

Part 1에서 `VARIANT = "B5"` 또는 `"all"`로 학습을 끝냈다면 Part 2 없이 진행할 수 있습니다. Drive의 같은 위치에 [part3-code](part3-code/)를 추가하고 [Part 3 노트북](notebooks/FraudGT_SAML_D_Part3.ipynb)에서 `B5_RUN`을 실제 폴더 이름으로 바꿉니다. 원본 CSV, 학습 당시와 동일한 part1-code, B5 실행 폴더 전체가 필요합니다. 소스 해시는 줄바꿈에도 영향을 받습니다.

로컬에서는 이 폴더에서 다음과 같이 실행합니다. `PLAN_ID`를 실제 값으로 교체하세요.

```bash
python -m pip install -e ./part1-code
python part3-code/part3.py train --data-path SAML-D.csv --b5-run runs/PLAN_ID-B5 --output part3-results
```

- `train`은 유형 헤드를 새로 학습하고 같은 실행의 Part 3 결과를 갱신합니다. 재평가만 할 때는 `evaluate`로 바꿉니다. GPU 메모리가 부족하면 `--microbatch 16` 등으로 임베딩 추출 단위를 줄입니다.
- Part 1의 best 가중치와 데이터·분할 해시를 확인한 뒤 원본 CSV의 첫 데이터 행부터 1로 시작하는 `edge_id`로 유형 정답을 연결합니다. B5를 평가 모드로 고정하고 송신·수신·거래 임베딩 192차원을 한 번 추출합니다. 기존 saml-d의 헤드 가중치는 사용하지 않습니다.
- 학습·검증은 각각 실제 양성 거래만 사용합니다. 학습에 없는 유형을 마스킹하고 빈도의 역제곱근으로 가중한 교차 엔트로피를 적용합니다. AdamW, 배치 2,048, 최대 30회, 검증 17종 고정 Macro F1이 5회 연속 개선되지 않으면 종료합니다.
- `part3-results/PLAN_ID-B5/`에 `typology_best.pt`, `run_manifest.json`, `test_metrics.json`, `test_predictions.parquet`이 생성됩니다. 원본 B5 예측의 해시와 거래 순서를 검증하고 확률이 0.5를 초과한 거래만 유형을 출력합니다. 나머지는 ID와 신뢰도에 -1, 이름에 null을 저장합니다.
- `typology`는 탐지 여부에 관계없이 실제 양성 전체를 대상으로 한 진단 지표입니다. `detected_positive_typology`는 탐지된 실제 양성만, `end_to_end`는 미탐과 오탐까지 반영합니다. 미탐의 진단용 유형은 출력 파일에서 제외합니다.
- 새 거래에는 [B5TwoHead.predict](part3-code/typology.py)를 사용합니다. 동일 B5와 유형 헤드를 복원한 뒤 Part 1 GraphBatch를 전달하면 탐지 확률, 유형 ID, 유형 신뢰도를 반환합니다.

CPU 합성 데이터 검증은 `python part3-code/test_part3.py`로 실행합니다.
