# Multi-FraudGT SAML-D

거래 이상 탐지와 17개 자금세탁 유형 분류를 두 단계로 실행합니다. strict 실험은 대상 거래 시점보다 앞서 이용 가능했던 거래를 맥락으로 사용합니다.

## 코드와 실행

[Colab 노트북](Multi_FraudGT_SAML_D_Colab_v3.ipynb) · [Python 패키지](source/src/multi_fraudgt/) · [기준 설정](source/configs/reference.yaml)

`codex/fraudgt-experiments` 브랜치를 Colab의 `/content`에 복제하거나 `source/`를 Drive에 복사한 뒤, `SOURCE_ROOT`에 해당 `source/` 경로를 지정합니다. 본 실험은 `CSV_PATH`에 SAML-D CSV를 지정합니다. 노트북은 `DOWNLOAD_KAGGLE`을 통한 데이터 다운로드와 `SMOKE_TEST`를 통한 합성 데이터 실행도 지원합니다.

`source/`의 `requirements-colab.lock`은 PyTorch가 설치된 Colab 환경을 기준으로 합니다. 노트북의 `MODE`로 새 실행, 재개, 평가, 저장 모델 추론을 선택할 수 있습니다.

## 저장된 결과

| 파일 | 내용 |
| --- | --- |
| [검증 지표](results/samld-multi-fraudgt-strict-001/evaluation/val_metrics.json) · [테스트 지표](results/samld-multi-fraudgt-strict-001/evaluation/test_metrics.json) | 이진 탐지, 유형별 정밀도·재현율·F1 및 혼동 행렬, 전체 파이프라인 결과 |
| [평가 매니페스트](results/samld-multi-fraudgt-strict-001/evaluation/evaluation_manifest.json) | 검증·테스트 평가 범위와 모델 버전 |
| [데이터 분할](results/samld-multi-fraudgt-strict-001/data/split_manifest.json) | 시간순 분할의 크기, 양성 건수와 지문 |
| [실행 설정](results/samld-multi-fraudgt-strict-001/config_resolved.yaml) · [학습 로그](results/samld-multi-fraudgt-strict-001/logs/train_metrics.jsonl) | 실제 런타임 설정과 학습 경과 |

유형 지표는 실제 양성의 유형 분류를 집계합니다. 전체 파이프라인 지표는 이진 탐지에서 놓친 거래와 유형이 부여된 이진 오탐의 영향까지 반영합니다.
