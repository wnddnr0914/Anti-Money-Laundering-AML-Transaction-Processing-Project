# Multi-FraudGT Small-HI Part 1

B5는 기준 구성입니다. M은 과거 거래의 모티프 23열, V는 계좌 통계 56열을 추가합니다. 실험은 시간순 분할과 대상 거래 시점 이전의 그래프 맥락을 사용합니다.

## 코드와 실행

[Colab 노트북](Multi_FraudGT_Small_HI_Part1_v2.ipynb) · [Python 패키지](source/fraudgt/) · [설정](source/configs/part1.yaml)

`codex/fraudgt-experiments` 브랜치를 Colab의 `/content`에 복제하거나 `source/`를 Drive에 복사한 뒤, 노트북의 `SOURCE_ROOT`를 해당 `source/` 경로로 지정합니다. 거래 CSV와 출력 경로는 `DATA_PATH`, `DRIVE_ROOT`에서 지정합니다. 실행할 변형은 첫 설정 셀의 `VARIANT`에서 선택합니다.

`source/`에서 다음 명령을 실행하면 합성 데이터로 세 변형을 점검합니다.

```bash
python -m pip install -e .
python -m fraudgt train --mode smoke --variant all --device cpu --root /tmp/fraudgt-part1-output
```

본 실험은 `--mode full --data-path /path/to/HI-Small_Trans.csv`를 사용합니다. 노트북에는 기존 M 체크포인트를 이어 학습했던 셀이 남아 있습니다. 기존 체크포인트 없이 M을 새로 학습할 때는 해당 복원 셀을 건너뛰거나 위 CLI 방식을 사용합니다.

## 저장된 결과

| 계획 | 실행 결과 |
| --- | --- |
| [ab315c99b57c2b42fa8a9e6a](results/full/experiments/ab315c99b57c2b42fa8a9e6a/summary.csv) | [B5](results/full/runs/ab315c99b57c2b42fa8a9e6a-B5/)와 [M](results/full/runs/ab315c99b57c2b42fa8a9e6a-M/) 완료 |
| [586dc094da7a2242f74174f7](results/full/experiments/586dc094da7a2242f74174f7/summary.csv) | [V](results/full/runs/586dc094da7a2242f74174f7-V/) 완료 |
| [합성 데이터 smoke](results/smoke/experiments/92a13d4a2cf6f19af578bf4a/summary.csv) | M, B5, V 점검 |

본 실험 폴더에는 두 완료 계획과 별도로 대기 상태로 기록된 이전 계획 두 개도 있습니다. 각 실행 폴더에는 `evaluation/test_metrics.json`, `evaluation/confusion_matrix.json`, `run_metrics.csv`, `run_manifest.json`이 있습니다.

## 실행별 소스

`source/`는 첨부 노트북의 내장 패키지입니다. 실행 당시 소스를 복원하려면 이 폴더의 복사본에 아래 경로의 변경 파일을 같은 상대 위치로 덮어씁니다. 원본 `source.json`의 파일별 SHA-256과 대조했습니다.

| 계획 | 원본 패키지의 변경 파일 |
| --- | --- |
| 15cfcb7090c5010d47ec6cd7 | `source/`와 동일 |
| a0f14eb55c348162d6a42d1d · smoke 92a13d4a2cf6f19af578bf4a | [CLI·런타임·학습 변경본](source-snapshots/a0f14eb55c348162d6a42d1d/) |
| ab315c99b57c2b42fa8a9e6a · B5/M | [CLI 변경본](source-snapshots/ab315c99b57c2b42fa8a9e6a/) |
| 586dc094da7a2242f74174f7 · V | [CLI·학습 변경본](source-snapshots/586dc094da7a2242f74174f7/) |
