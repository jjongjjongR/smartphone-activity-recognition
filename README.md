# Smartphone Activity Recognition

스마트폰 센서 데이터로 사람의 행동(`Activity`)을 분류하는 프로젝트입니다.

## 데이터 위치

- `data/raw/data01_train.csv`
- `data/raw/data01_test.csv`
- `data/raw/features.csv`

## 실행

Baseline 모델링:

```bash
python scripts/train.py --mode baseline --out-dir verify_artifacts --epochs 5 --batch-size 32
```

단계별 모델링:

```bash
python scripts/train.py --mode staged --out-dir verify_artifacts_stage
```

## 이번 검증 결과

- 검증 일시: 2026-03-11
- 실제 데이터 사용

Baseline:
- 실행 성공
- 결과:
  - `Baseline best model = Model2_Deep (Standard)`
  - `Validation Accuracy = 0.9813`

Staged:
- 실행 성공
- 결과:
  - `Staged pipeline accuracy = 0.9728`

## 산출물

- `verify_artifacts/baseline/baseline_results.json`
- `verify_artifacts_stage/staged/staged_results.json`

## 구현 요약

- `scripts/train.py`
  - `baseline`, `staged`, `all` 모드 지원
- `src/activity_recognition/notebook_workflows.py`
  - 노트북의 baseline 딥러닝 비교 흐름 구현
  - 노트북의 2단계 분류 파이프라인 구현

## 참고

- TensorFlow 실행 중 `MessageFactory` 관련 경고가 출력되지만 실제 학습과 평가 완료에는 영향이 없었습니다.
