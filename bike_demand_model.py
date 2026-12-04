"""서울 따릉이 시간대별 대여 수요 예측 모델 생성 스크립트.

데이터: UCI Machine Learning Repository - Seoul Bike Sharing Demand (ID 560)
        https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
실행:   python bike_demand_model.py
결과:   models/bike_demand_model.joblib, figures/*.png
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "SeoulBikeData.csv"
MODEL_PATH = BASE_DIR / "models" / "bike_demand_model.joblib"
FIGURE_DIR = BASE_DIR / "figures"
RANDOM_STATE = 42

COLUMNS = [
    "date", "count", "hour", "temp", "humidity", "wind", "visibility",
    "dew_point", "solar", "rain", "snow", "season", "holiday", "functioning",
]
# 응용 SW 사용자가 직접 입력할 수 있는 항목만 특성으로 사용한다.
FEATURES = ["hour", "temp", "humidity", "wind", "rain", "snow", "month", "weekday", "holiday"]
TARGET = "count"


def load_data():
    # 원본 CSV는 '°' 기호 때문에 UTF-8로 읽히지 않으므로 latin1로 읽는다.
    df = pd.read_csv(DATASET_PATH, encoding="latin1")
    df.columns = COLUMNS
    return df


def preprocess(df):
    print(f"원본 데이터: {df.shape[0]}행 {df.shape[1]}열, 결측치 {int(df.isna().sum().sum())}개, "
          f"중복 행 {int(df.duplicated().sum())}개")

    # 1) 대여소 미운영일(Functioning Day = No)은 대여량이 항상 0이므로 제거
    not_working = (df["functioning"] == "No").sum()
    df = df[df["functioning"] == "Yes"].copy()
    print(f"미운영 시간 {not_working}행 제거 → {len(df)}행")

    # 2) 날짜(일/월/년) → 월, 요일(0=월 ~ 6=일) 파생 변수
    date = pd.to_datetime(df["date"], format="%d/%m/%Y")
    df["month"] = date.dt.month
    df["weekday"] = date.dt.dayofweek

    # 3) 범주형 공휴일 여부 → 0/1
    df["holiday"] = (df["holiday"] == "Holiday").astype(int)

    # 4) season은 month로 완전히 결정되므로(12~2월=Winter 등) 제외,
    #    dew_point는 temp와 상관계수 0.91로 중복 정보이므로 제외,
    #    visibility, solar는 일반 사용자가 입력하기 어려워 제외
    return df


def save_eda_figures(df):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    df.groupby(["hour", df["weekday"] >= 5])["count"].mean().unstack().plot(ax=ax, marker="o")
    ax.set(title="Mean rentals by hour", xlabel="Hour", ylabel="Rented bikes")
    ax.legend(["Weekday", "Weekend"])
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "hourly_mean.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(df["temp"], df["count"], s=3, alpha=0.3)
    ax.set(title="Temperature vs rentals", xlabel="Temperature (C)", ylabel="Rented bikes")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "temp_scatter.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    rain_group = pd.cut(df["rain"], [-0.1, 0, 1, 5, 100], labels=["0", "0-1", "1-5", ">5"])
    df.groupby(rain_group, observed=True)["count"].mean().plot.bar(ax=ax)
    ax.set(title="Mean rentals by rainfall (mm/h)", xlabel="Rainfall", ylabel="Rented bikes")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "rain_bar.png", dpi=150); plt.close(fig)

    corr = df[["count", "hour", "temp", "humidity", "wind", "visibility",
               "dew_point", "solar", "rain", "snow"]].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("Correlation matrix")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "correlation.png", dpi=150); plt.close(fig)

    print("\n[탐색적 분석]")
    print("시간대별 평균 대여량 상위 3:", df.groupby("hour")["count"].mean().nlargest(3).round(0).to_dict())
    print("월별 평균 대여량:", df.groupby("month")["count"].mean().round(0).to_dict())
    print("대여량과의 상관계수:", corr["count"].drop("count").round(2).to_dict())


def main():
    df = preprocess(load_data())
    save_eda_figures(df)

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"\n학습 데이터 {len(X_train)}행, 평가 데이터 {len(X_test)}행")

    # 1단계: 여러 알고리즘을 5-겹 교차검증 R²로 비교
    candidates = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    print("\n[알고리즘 비교: 5-겹 교차검증 R²]")
    cv_scores = {}
    for name, model in candidates.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
        cv_scores[name] = scores.mean()
        print(f"{name:22s} 평균 {scores.mean():.3f} (표준편차 {scores.std():.3f})")

    # 2단계: 가장 좋은 HistGradientBoosting의 하이퍼파라미터 튜닝
    param_grid = {
        "learning_rate": [0.05, 0.1, 0.2],
        "max_iter": [200, 500],
        "max_leaf_nodes": [15, 31, 63],
    }
    search = GridSearchCV(
        HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        param_grid, cv=cv, scoring="r2", n_jobs=-1,
    )
    search.fit(X_train, y_train)
    print("\n[GridSearchCV] 최적 파라미터:", search.best_params_)
    print(f"[GridSearchCV] 최적 교차검증 R²: {search.best_score_:.3f}")

    # 3단계: 한 번도 보지 않은 평가 데이터로 최종 평가
    model = search.best_estimator_
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = mean_absolute_error(y_test, pred)
    print("\n[최종 평가 (평가 데이터)]")
    print(f"R²  : {r2:.3f}")
    print(f"RMSE: {rmse:.1f}대")
    print(f"MAE : {mae:.1f}대")

    # 응용 SW에서 입력 범위 검사와 수요 수준 판정에 쓸 정보도 함께 저장
    bundle = {
        "model": model,
        "features": FEATURES,
        "ranges": {c: (float(df[c].min()), float(df[c].max())) for c in FEATURES},
        "count_quantiles": {q: float(df[TARGET].quantile(q)) for q in (0.25, 0.5, 0.75)},
        "metrics": {"r2": r2, "rmse": rmse, "mae": mae},
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"\n모델 저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
