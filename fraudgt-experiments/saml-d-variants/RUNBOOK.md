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
