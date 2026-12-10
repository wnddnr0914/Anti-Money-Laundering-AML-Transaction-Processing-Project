# FraudGT 모델 실험

Small-HI의 이진 탐지 변형 5종과 SAML-D의 이진 탐지·17종 유형 분류 실험을 정리했습니다. 각 실험 폴더에서 Colab 노트북, Python 소스, 저장된 평가 결과를 확인할 수 있습니다.

| 실험 | 구성 | 소스 | 저장된 결과 |
| --- | --- | --- | --- |
| [Small-HI Part 1](small-hi/part1/README.md) | B5, M, V | [Python·YAML](small-hi/part1/source/) | [본 실험](small-hi/part1/results/full/) · [smoke](small-hi/part1/results/smoke/) |
| [Small-HI Part 2](small-hi/part2/README.md) | T, MVT | [Python·YAML](small-hi/part2/source/) | [본 실험](small-hi/part2/results/full/) · [smoke](small-hi/part2/results/smoke/) |
| [SAML-D](saml-d/README.md) | 이진 탐지와 유형 분류 | [Python·YAML](saml-d/source/) | [strict-001 결과](saml-d/results/samld-multi-fraudgt-strict-001/) |

## Small-HI 테스트 비교

다섯 실행 모두 시드 42, 같은 시간순 테스트 분할(761,639건, 양성 1,561건), 양성 판정 임계값 0.5를 사용했습니다. 두 파트의 실행 기록에서 분할 지문과 검증 거래 ID 지문이 일치합니다. AP는 Average Precision입니다. Δ F1은 B5 대비 퍼센트포인트입니다.

| 변형 | 입력 피처 | 정밀도 | 재현율 | F1 | AP | Δ F1 (pp) | 원본 지표 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| B5 | 기준 구성 | 0.7805 | **0.7245** | 0.7515 | **0.7408** | 0.00 | [JSON](small-hi/part1/results/full/runs/ab315c99b57c2b42fa8a9e6a-B5/evaluation/test_metrics.json) |
| M | 모티프 23열 | 0.7957 | 0.7188 | **0.7553** | 0.7387 | +0.38 | [JSON](small-hi/part1/results/full/runs/ab315c99b57c2b42fa8a9e6a-M/evaluation/test_metrics.json) |
| V | 계좌 통계 56열 | 0.7491 | 0.6848 | 0.7155 | 0.7151 | −3.60 | [JSON](small-hi/part1/results/full/runs/586dc094da7a2242f74174f7-V/evaluation/test_metrics.json) |
| T | TGAT 상대 시간 | **0.8077** | 0.7079 | 0.7545 | 0.7376 | +0.30 | [JSON](small-hi/part2/results/full/runs/f367a5557bf67d336f9f-T-42/evaluation/test_metrics.json) |
| MVT | 모티프 + 계좌 통계 + 상대 시간 | 0.7045 | 0.7072 | 0.7059 | 0.7172 | −4.56 | [JSON](small-hi/part2/results/full/runs/f367a5557bf67d336f9f-MVT-42/evaluation/test_metrics.json) |

M의 F1이 가장 높았고, AP와 재현율은 B5가 가장 높았습니다. T는 오탐 263건으로 다섯 변형 중 가장 적었고, MVT는 오탐 463건으로 T와 비슷한 재현율에서 더 낮은 정밀도를 기록했습니다. V와 M·B5는 서로 다른 Part 1 실행 계획의 완료 결과입니다. 순위는 저장된 단일 시드 실행을 기준으로 합니다.

## SAML-D 검증·테스트 비교

두 단계 모델은 거래 이상 여부를 판정하고 이상거래를 17개 유형으로 분류합니다. 시간순 70/15/15 분할을 사용했습니다. 검증과 테스트에서 각각 예정된 거래 전체를 중복·누락 없이 평가했습니다.

| 분할 | 평가 거래 | 실제 양성 | 이진 F1 | 이진 AP | 유형 정확도 | 유형 Macro F1 | 전체 파이프라인 Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [검증](saml-d/results/samld-multi-fraudgt-strict-001/evaluation/val_metrics.json) | 1,425,730 | 1,412 | 1.000000 | 1.000000 | 0.6225 | 0.5243 | 0.5243 |
| [테스트](saml-d/results/samld-multi-fraudgt-strict-001/evaluation/test_metrics.json) | 1,425,728 | 1,697 | 0.999705 | 1.000000 | 0.6889 | 0.5401 | 0.5399 |

테스트에서 이진 탐지는 실제 양성 1,697건을 모두 찾았고 오탐은 1건이었습니다. 유형은 실제 양성 중 1,169건을 맞췄습니다. Small-HI와 SAML-D는 데이터셋과 과제가 다르므로 각각의 평가표에서 해석합니다.

## 소스와 결과의 출처

Part 1과 SAML-D의 `source/`는 첨부 노트북에 내장된 ZIP에서 복원했습니다. Part 1의 실행별 변경 파일은 [소스 스냅샷](small-hi/part1/README.md#실행별-소스)에서 확인할 수 있습니다. Part 2의 `source/`는 첨부한 FraudGT 아카이브에서 복사했으며, 본 실험과 smoke의 내장 소스 스냅샷과 Python 파일이 일치합니다.

`results/`는 요약 CSV, 평가 지표, 혼동 행렬, 실행 설정과 매니페스트 등 텍스트 산출물을 담고 있습니다. 원본 거래 CSV, 캐시, 체크포인트와 행별 Parquet 예측은 제출한 아카이브에서 보관하도록 했습니다. 매니페스트의 파일 경로와 해시는 원본 실행 디렉터리를 가리킵니다.
