# Multi-FraudGT Small-HI Part 2

T는 TGAT 상대 시간 인코딩을 사용합니다. MVT는 상대 시간과 Part 1의 모티프 23열, 계좌 통계 56열을 결합합니다. 대상 거래보다 엄격히 이른 거래를 그래프 맥락으로 샘플링합니다.

## 코드와 실행

[Colab 노트북](FraudGT_Small_HI_Part2.ipynb) · [Python 패키지](source/fraudgt_part2/) · [설정](source/configs/part2.yaml)

`codex/fraudgt-experiments` 브랜치를 Colab의 `/content`에 복제하거나 `source/`를 Drive에 복사한 뒤, `PROJECT_ROOT`에 해당 `source/` 경로를 지정합니다. Colab에서 원본 데이터 없이 점검하려면 `SMOKE = True`로 설정합니다. 로컬 CPU에서는 `source/`에서 다음 명령을 실행합니다.

```bash
python -m pip install -e .
python -m fraudgt_part2 --smoke --device cpu --drive-root /tmp/fraudgt-part2-output
```

본 실험에는 `HI-Small_Trans.csv`, Part 1에서 만든 공유 분할·피처 폴더, 기준 비교에 사용할 완료된 B5 실행이 필요합니다. 각각 `--data-path`, `--shared-dir`, `--b5-dir`에 지정합니다. 검증 ID 파일을 따로 두었다면 `--validation-ids`를 사용합니다. 저장된 `best` 체크포인트를 평가할 때는 `--mode inference`를 사용합니다.

## 저장된 결과

- [T/MVT 본 실험 요약](results/full/experiments/f367a5557bf67d336f9f/summary.csv)
- [T 실행 결과](results/full/runs/f367a5557bf67d336f9f-T-42/) · [MVT 실행 결과](results/full/runs/f367a5557bf67d336f9f-MVT-42/)
- [합성 데이터 smoke 요약](results/smoke/experiments/8c088e157b90fd3de5dc/smoke_summary.csv)

본 실험의 B5 비교는 동일한 테스트 거래 ID, 시각, 정답과 임계값을 확인한 뒤 계산했습니다. 실행 폴더의 테스트 지표에 추론 시간과 처리량이 기록되어 있습니다.
