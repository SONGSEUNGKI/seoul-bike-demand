"""시행착오 기록용 실험 스크립트 (보고서의 '시행착오' 내용을 재현).

최종 모델은 bike_demand_model.py에서 만든다. 이 파일은 그 과정에서 시도했다가
바꾸거나 버린 방법들을 다시 실행해 볼 수 있게 모아 둔 것이다.
실행: python experiments.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

import bike_demand_model as m

cv = KFold(n_splits=5, shuffle=True, random_state=42)

print("[시행착오 1] 인코딩 지정 없이 읽기")
for enc in ["utf-8", "cp949"]:
    try:
        cols = pd.read_csv(m.DATASET_PATH, encoding=enc).columns
        print(f"  {enc}: 읽힘, 기온 열 이름 = {cols[3]!r}")
    except UnicodeDecodeError as e:
        print(f"  {enc}: 실패 ({e.reason})")

print("\n[시행착오 2] 날짜 형식 지정 없이 변환")
raw = pd.read_csv(m.DATASET_PATH, encoding="latin1")
auto = pd.to_datetime(raw["Date"], errors="coerce")
print(f"  '01/12/2017' → {auto.iloc[0].date()} (원래는 2017-12-01)")
print(f"  변환 실패(NaT) {auto.isna().sum()}행 / 전체 {len(raw)}행")

print("\n[시행착오 3] 미운영일 확인")
df0 = m.load_data()
off = df0[df0["functioning"] == "No"]
print(f"  미운영 {len(off)}행, 해당 날짜 {off['date'].nunique()}일, 대여량 값 = {off['count'].unique().tolist()}")

df = m.preprocess(df0)
X, y = df[m.FEATURES], df[m.TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n[시행착오 4] 선형 회귀 개선 시도")
lr = cross_val_score(LinearRegression(), X_train, y_train, cv=cv, scoring="r2").mean()
oh = pd.get_dummies(X_train, columns=["hour", "month", "weekday"])
lr_oh = cross_val_score(LinearRegression(), oh, y_train, cv=cv, scoring="r2").mean()
print(f"  그대로 R² {lr:.3f} → 시각·월·요일 원-핫 인코딩 후 R² {lr_oh:.3f}")

print("\n[시행착오 5] 특성 12개(전부) vs 9개(사용자 입력 가능)")
date = pd.to_datetime(df["date"], format="%d/%m/%Y")
all_feats = m.FEATURES + ["visibility", "dew_point", "solar"]
for name, feats in [("12개", all_feats), ("9개", m.FEATURES)]:
    Xa_train, _, ya_train, _ = train_test_split(df[feats], y, test_size=0.2, random_state=42)
    s = cross_val_score(HistGradientBoostingRegressor(random_state=42), Xa_train, ya_train, cv=cv, scoring="r2").mean()
    print(f"  {name}: R² {s:.3f}")

print("\n[시행착오 6] 타깃 로그 변환")
log_model = TransformedTargetRegressor(
    HistGradientBoostingRegressor(random_state=42), func=np.log1p, inverse_func=np.expm1
)
s = cross_val_score(log_model, X_train, y_train, cv=cv, scoring="r2").mean()
print(f"  log1p 변환 R² {s:.3f} (변환 안 한 기본 모델은 0.940)")

print("\n[시행착오 7] 음수 예측")
best = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=500, max_leaf_nodes=31, random_state=42)
best.fit(X_train, y_train)
pred = best.predict(X)
print(f"  전체 {len(X)}행 중 음수 예측 {(pred < 0).sum()}행, 최솟값 {pred.min():.1f}")

print("\n[시행착오 8] 무작위 분할 대신 매월 24일 이후를 평가용으로")
late = date.dt.day >= 24
best.fit(X[~late], y[~late])
print(f"  평가 {late.sum()}행, R² {r2_score(y[late], best.predict(X[late])):.3f}")
