# 스마트폰 센서 데이터 기반 사용자 모션(행동) 분류

스마트폰 센서(가속도계/자이로스코프) 데이터를 이용해 **걷기/달리기/앉기/서기/점프 등 모션(`Activity`)**을 분류하는 Classification 프로젝트입니다.  
원본 실험/시각화는 `notebooks/`에, 재현 가능한 베이스라인 실행은 `scripts/`에 정리했습니다.

## 내 역할

- **조장**: 팀 관리/회의 진행/의견 조율, 최종 코드 정리 및 통합

## 폴더 구조

```
.
├─ notebooks/     # 원본 노트북(EDA/기본모델/단계별모델)
├─ assets/        # 결과 이미지
├─ reports/       # 발표자료/제출물(선택)
├─ src/           # 재사용 코드
└─ scripts/       # 학습/평가 실행
```

## 데이터 준비

노트북에서 사용한 파일명을 기준으로 아래 3개 파일을 `data/raw/`에 둡니다.

- `data/raw/data01_train.csv`
- `data/raw/data01_test.csv`
- `data/raw/features.csv` (선택: 메타/설명용)

각 CSV에는 최소한 타깃 컬럼 `Activity`가 포함되어 있어야 합니다.

## 사용 기술

- Python, pandas, numpy
- scikit-learn
- (노트북) TensorFlow/Keras 기반 딥러닝 실험 포함

## 결과/성과 (요약)

- 분류 정확도 **95% 이상**(팀 보고서/발표 기준)
- 전통적 ML 모델과 딥러닝 모델 비교 실험
- 윈도잉(Windowing)/스케일링/EarlyStopping 등 실무형 설정이 성능 안정성에 미치는 영향 학습

![결과](assets/행동%20인식%20분류%20결과.png)

## 트러블슈팅 (요약)

- 라벨 인코딩 방식: LabelEncoding vs 명시적 Mapping 비교(클래스 의미/순서 통제)
- 학습률 과대 설정으로 Loss 발산: 0.1 → 0.01/0.001로 조정
- 과적합: Epoch 100 기준 EarlyStopping으로 완화
- 스케일링: MinMaxScaler vs StandardScaler 반복 실험

## 실행 방법

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt

python scripts/train.py --model rf
```

출력:
- `artifacts/model.joblib` (모델 + LabelEncoder)
- `artifacts/metrics.json`
- `artifacts/classification_report.txt`

## 참고

- 본 리포의 `scripts/train.py`는 포폴/재현용 **베이스라인(sklearn)** 입니다.
- 노트북에는 Keras 기반 실험(다단계 모델링 등)도 포함되어 있습니다.

## 보고서

- Notion: `https://www.notion.so/290c8182fdea8079ac5deeab1a40b1bf?pvs=21`
