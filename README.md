# 서울 따릉이 대여 수요 예측기

데이터과학과인공지능 개인 과제. 서울 따릉이 시간당 대여량을 날씨·시간으로 예측하는 회귀 모델과 CLI 프로그램.

- 데이터: UCI Seoul Bike Sharing Demand (ID 560) https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- 모델: HistGradientBoostingRegressor (GridSearchCV 튜닝), 평가 데이터 R² 0.934, MAE 84.6대

## 실행
```
pip install -r requirements.txt
python bike_demand_model.py   # 모델 생성 → models/bike_demand_model.joblib
python bike_demand_app.py     # CLI 프로그램 실행
python experiments.py         # (선택) 시행착오 실험 재현
```

## 기능
1. 특정 시간 대여 수요 예측 (수요 수준 4단계 표시)
2. 하루 24시간 예측과 혼잡/여유 시간 추천
3. 날씨 변화(기온 ±5°C, 비 3mm, 강풍)에 따른 수요 비교

## 참고
- 강의 예제 코드 구조 참고: https://github.com/cgsong0730/ds_and_ai (assignment/ex_auto_logistic_model.py, ex_auto_logistic_app.py)
