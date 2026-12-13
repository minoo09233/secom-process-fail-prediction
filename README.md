# SECOM 반도체 공정 데이터 불량 예측·검증

실제 반도체 생산라인의 센서 590개, 생산 기록 1,567건으로 최종 테스트 불량을 미리 골라낼 수 있는지, 그 결과를 실제 라인에서도 믿을 수 있는지 확인한 개인 프로젝트.

- 기간: 2026.11 ~
- 도구: Python (pandas, scikit-learn, matplotlib)
- 작업 기록: [LOG.md](LOG.md)

## 핵심 결과

1. **정확도는 쓸 수 없는 지표였다.** 불량이 6.6%(104건)뿐이라 전부 양품이라고 찍어도 정확도 93.4%가 나온다. 대신 PR-AUC와 실제로 잡은 불량 수로 평가했다. 교차검증에서 랜덤포레스트가 ROC-AUC 0.755, PR-AUC 0.185(무작위 기준 0.066의 약 2.8배)로 가장 좋았다.
2. **판정선은 품질 비용으로 정해야 했다.** 기본 판정선 0.5로는 불량 104건 중 0건을 잡았다. 놓친 불량 하나의 비용을 과검의 10배로 두고(가정값) 판정선을 0.12로 정하자 불량의 55%(57건)를 잡았고, 대신 전체의 21%를 재검사로 보내야 했다.
3. **무작위 교차검증은 성능을 부풀리고 있었다.** 앞 70% 기간으로 학습하고 뒤 30% 기간으로 평가하자 ROC-AUC가 0.56~0.63으로 떨어졌다. 원인을 추적해 2008년 8월 20일 무렵 라인 전체에 걸친 공정 변화를 찾았다. 변화 전후 불량률은 14.4% → 4.5%, 같은 시점에 센서 452개 중 83개의 산포가 2배 넘게 변했다.

![S059 시간 순 값과 공정 변화](figures/spc_shift.png)

## 데이터

| 항목 | 내용 |
|---|---|
| 데이터셋 | SECOM, UCI Machine Learning Repository (ID 179) |
| 인용 | McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305 |
| 라이선스 | CC BY 4.0 |
| 구성 | 생산 기록 1,567건 × 센서 590개, 합격/불합격 라벨과 측정 시각 |
| 기간 | 2008-07-19 ~ 2008-10-17 |
| 참고 | 센서 이름은 익명이라 순서대로 S000~S589로 부름 |

원본 파일은 올리지 않았다. 받는 법은 [data/README.md](data/README.md).

## 진행 방식

| 단계 | 한 일 | 노트북 |
|---|---|---|
| 1. 데이터 파악 | 불량률, 결측, 값이 안 변하는 센서, 월별 불량률 확인 | [01_eda](notebooks/01_eda.ipynb) |
| 2. 전처리 | 결측 50% 초과·무변동 센서 제거(590→446), 상관 0.95 이상 중복 제거(→272), 중앙값 대체. 기준은 학습 데이터에서만 계산 | [02_preprocess](notebooks/02_preprocess.ipynb) |
| 3. 모델·판정선 | 모델 3종 5겹 층화 교차검증 비교, 비용 기준 판정선 | [03_model_threshold](notebooks/03_model_threshold.ipynb) |
| 4. 검증·원인 추적 | 시간 순 평가, 변화 시점 추적, 중요 센서 안정성, 단일 센서 관리도 | [04_time_validation](notebooks/04_time_validation.ipynb) |

## 숫자

| 항목 | 값 |
|---|---|
| 불량률 / 전부 양품으로 찍었을 때 정확도 | 6.6% / 93.4% |
| 값이 안 변하는 센서 / 절반 넘게 빈 센서 | 116개 / 28개 (전체 셀 결측 4.5%) |
| 센서 정리 | 590 → 446 → 272 |
| 교차검증 ROC-AUC / PR-AUC | 랜덤포레스트 0.755 ± 0.015 / 0.185 ± 0.014 · 로지스틱 회귀 0.672 / 0.159 · 그래디언트 부스팅 0.701 / 0.182 |
| 기본 판정선 0.5 | 불량 0 / 104건 검출 |
| 비용 기준 판정선 0.12 (놓침 : 과검 = 10 : 1) | 불량 57건(55%) 검출, 전체의 21% 재검사 |
| 불량 80% 목표 | 84건 검출, 전체의 44% 재검사 |
| 시간 순 평가 ROC-AUC | 로지스틱 회귀 0.625 · 랜덤포레스트 0.559 · 그래디언트 부스팅 0.575 |
| 공정 변화 | 2008-08-20 무렵, 불량률 14.4% → 4.5%, S059 표준편차 12.8 → 6.7 |
| 다섯 번 모두 상위 10위에 든 센서 | S033·S059·S103·S247 (한 번이라도 든 센서 21개) |
| S059 단일 관리도 (개별값 ±3σ) | 한계 밖 3점(8/18 양품, 8/27 양품, 9/1 불량) |

전체 결과: [results/results.json](results/results.json), [results/shift_result.json](results/shift_result.json)

## 한계

- 센서와 공정 단계가 익명이라 불량의 물리적 원인은 알 수 없다. 공정 변화도 시점과 규모까지만 말할 수 있다.
- 2008년 한 라인의 약 3개월치 데이터다.
- 비용 비율 10 : 1은 가정값이다.
- 시간 순 평가는 70 / 30 한 번의 분할이다.
- 관리도는 개별값 ±3σ이고, I-MR 방식은 아직 하지 않았다.

## 다음에 할 것

- 결측 기준 20·40·60% 비교
- I-MR 관리도, Isolation Forest와 비교
- 공정 변화 이후 구간만으로 다시 학습
- 여러 센서를 함께 보는 다변량 관리도(Hotelling T²)

## 다시 돌리는 법

```bash
pip install -r requirements.txt
# data/ 폴더에 secom.data, secom_labels.data를 넣는다
cd notebooks && jupyter notebook          # 01 → 04 순서로 실행
# 또는 스크립트로 한 번에
python src/secom_analysis.py data/secom.data data/secom_labels.data results/
python src/shift_check.py data/secom.data data/secom_labels.data
```

`random_state = 42` 고정. 라이브러리 버전에 따라 소수점 셋째 자리 정도는 달라질 수 있다.

## 폴더

```
├── README.md              결과 요약 (이 파일)
├── LOG.md                 단계별 작업 기록
├── notebooks/             단계별 노트북 (실행 결과 포함)
├── src/                   secom_utils.py(공통 함수), secom_analysis.py(전 과정), shift_check.py(공정 변화), make_figures.py(그래프)
├── figures/               그래프
├── results/               결과 수치 (JSON)
├── data/                  원본 데이터 넣는 곳 (저장소에는 안내 파일만)
└── requirements.txt
```

---

### Summary (English)

Personal project on the UCI SECOM semiconductor manufacturing dataset (1,567 production records, 590 anonymized sensors, 6.6% fail rate). After filtering sensors on training folds only (590 → 272), three classifiers were compared with stratified 5-fold CV (best: random forest, ROC-AUC 0.755, PR-AUC 0.185 vs. 0.066 random). A cost-based threshold (miss : false alarm = 10 : 1, assumed) caught 55% of fails while sending 21% of lots to re-inspection. Re-validating in time order dropped ROC-AUC to 0.56–0.63; the drop was traced to a line-wide process shift around Aug 20, 2008 (fail rate 14.4% → 4.5%; 83 of 452 sensors changed spread by more than 2×).
