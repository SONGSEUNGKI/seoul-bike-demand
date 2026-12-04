"""서울 따릉이 대여 수요 예측 CLI 프로그램.

먼저 bike_demand_model.py를 실행해 models/bike_demand_model.joblib을 만든 뒤 실행한다.
실행: python bike_demand_app.py
"""
import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "models" / "bike_demand_model.joblib"
WEEKDAY_NAMES = ["월", "화", "수", "목", "금", "토", "일"]


# ---------- 공통 입력 함수 ----------
def read_number(prompt, minimum, maximum, integer=False):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue
        if not math.isfinite(value) or not minimum <= value <= maximum:
            print(f"{minimum:g}부터 {maximum:g}까지의 숫자를 입력해 주세요.")
        elif integer and value != int(value):
            print("정수를 입력해 주세요.")
        else:
            return int(value) if integer else value


def read_day_info():
    month = read_number("월 (1~12): ", 1, 12, integer=True)
    weekday = read_number("요일 (0=월, 1=화, 2=수, 3=목, 4=금, 5=토, 6=일): ", 0, 6, integer=True)
    holiday = read_number("공휴일인가요? (1=예, 0=아니오): ", 0, 1, integer=True)
    return {"month": month, "weekday": weekday, "holiday": holiday}


def read_weather(ranges):
    lo, hi = ranges["temp"]
    temp = read_number(f"기온 (°C, {lo:g}~{hi:g}): ", lo, hi)
    humidity = read_number("습도 (%, 0~100): ", 0, 100)
    lo, hi = ranges["wind"]
    wind = read_number(f"풍속 (m/s, {lo:g}~{hi:g}): ", lo, hi)
    lo, hi = ranges["rain"]
    rain = read_number(f"시간당 강수량 (mm, 0이면 비 안 옴, 최대 {hi:g}): ", 0, hi)
    lo, hi = ranges["snow"]
    snow = read_number(f"적설량 (cm, 0이면 눈 없음, 최대 {hi:g}): ", 0, hi)
    return {"temp": temp, "humidity": humidity, "wind": wind, "rain": rain, "snow": snow}


def predict(bundle, rows):
    frame = pd.DataFrame(rows)[bundle["features"]]
    # 대여량은 음수가 될 수 없으므로 0 미만 예측값은 0으로 처리
    return [max(0.0, p) for p in bundle["model"].predict(frame)]


def demand_level(bundle, count):
    q = bundle["count_quantiles"]
    if count < q[0.25]:
        return "여유 (하위 25%)"
    if count < q[0.5]:
        return "보통 이하"
    if count < q[0.75]:
        return "보통 이상"
    return "혼잡 (상위 25%)"


# ---------- 기능 A: 특정 시간 대여 수요 예측 ----------
def feature_hourly_demand(bundle):
    print("\n[기능 A] 특정 시간의 따릉이 대여 수요 예측")
    day = read_day_info()
    hour = read_number("시각 (0~23시): ", 0, 23, integer=True)
    weather = read_weather(bundle["ranges"])
    count = predict(bundle, [{**day, "hour": hour, **weather}])[0]
    print(f"\n{day['month']}월 {WEEKDAY_NAMES[day['weekday']]}요일 {hour}시 예상 대여량: 약 {count:,.0f}대/시간")
    print(f"수요 수준: {demand_level(bundle, count)} (학습 데이터 시간당 대여량 분포 기준)")


# ---------- 기능 B: 하루 시간대별 예측과 이용 추천 시간 ----------
def feature_daily_plan(bundle):
    print("\n[기능 B] 하루 24시간 대여 수요 예측과 이용 추천 시간")
    print("하루 동안 날씨가 입력값으로 유지된다고 가정합니다.")
    day = read_day_info()
    weather = read_weather(bundle["ranges"])
    counts = predict(bundle, [{**day, "hour": h, **weather} for h in range(24)])
    peak = max(counts)
    print("\n시각  예상 대여량")
    for hour, count in enumerate(counts):
        bar = "#" * int(30 * count / peak) if peak > 0 else ""
        print(f"{hour:2d}시  {count:7,.0f}  {bar}")
    active = [(h, c) for h, c in enumerate(counts) if 7 <= h <= 22]  # 활동 시간대
    busy = sorted(active, key=lambda x: x[1], reverse=True)[:3]
    calm = sorted(active, key=lambda x: x[1])[:3]
    print("\n혼잡 예상 시간 (7~22시 중 상위 3):", ", ".join(f"{h}시" for h, _ in busy))
    print("여유 예상 시간 (7~22시 중 하위 3):", ", ".join(f"{h}시" for h, _ in calm))
    print(f"하루 예상 총 대여량: 약 {sum(counts):,.0f}대")


# ---------- 기능 C: 날씨 변화에 따른 수요 비교 ----------
def feature_weather_scenario(bundle):
    print("\n[기능 C] 날씨 변화에 따른 대여 수요 비교")
    print("먼저 기준 상황을 입력합니다.")
    day = read_day_info()
    hour = read_number("시각 (0~23시): ", 0, 23, integer=True)
    base = read_weather(bundle["ranges"])
    lo, hi = bundle["ranges"]["temp"]
    scenarios = {
        "기준 날씨": base,
        "기온 5°C 상승": {**base, "temp": min(hi, base["temp"] + 5)},
        "기온 5°C 하강": {**base, "temp": max(lo, base["temp"] - 5)},
        "시간당 비 3mm": {**base, "rain": 3.0},
        "강풍 (풍속 5m/s)": {**base, "wind": 5.0},
    }
    counts = predict(bundle, [{**day, "hour": hour, **w} for w in scenarios.values()])
    base_count = counts[0]
    print(f"\n{day['month']}월 {WEEKDAY_NAMES[day['weekday']]}요일 {hour}시 기준")
    for name, count in zip(scenarios, counts):
        change = (count - base_count) / base_count * 100 if base_count > 0 else 0.0
        print(f"{name:14s} 약 {count:7,.0f}대  (기준 대비 {change:+.1f}%)")


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"모델 파일이 없습니다: {MODEL_PATH}\n먼저 bike_demand_model.py를 실행해 주세요.")
    bundle = joblib.load(MODEL_PATH)
    print("<서울 따릉이 대여 수요 예측기>")
    print(f"모델 성능(평가 데이터): R² {bundle['metrics']['r2']:.3f}, 평균 오차(MAE) 약 {bundle['metrics']['mae']:.0f}대")
    print("학습 데이터는 2017.12~2018.11 서울시 전체 따릉이 시간당 대여량입니다.")
    menu = {"1": feature_hourly_demand, "2": feature_daily_plan, "3": feature_weather_scenario}
    while True:
        print("\n1. 특정 시간 대여 수요 예측\n2. 하루 시간대별 예측과 이용 추천 시간\n3. 날씨 변화에 따른 수요 비교\n0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("프로그램을 종료합니다.")
            return
        if choice in menu:
            menu[choice](bundle)
        else:
            print("0~3 중에서 선택해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
