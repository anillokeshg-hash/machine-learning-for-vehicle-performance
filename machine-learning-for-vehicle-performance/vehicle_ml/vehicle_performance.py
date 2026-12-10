"""Machine Learning for Vehicle Performance Optimization (base project).

1. Load vehicle data (or generate sample data)
2. Train and compare ML models that predict mileage (km/l)
3. Search for the driving settings that give the best predicted mileage
"""

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")  # save graphs to files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "engine_cc",
    "weight_kg",
    "horsepower",
    "speed_kmph",
    "rpm",
    "tyre_pressure_psi",
]
TARGET = "mileage_kmpl"


def generate_data(n=3000, seed=42):
    """Create SAMPLE data from simplified rules. It is not real measurement data."""
    rng = np.random.default_rng(seed)
    engine = rng.uniform(800, 2500, n)
    weight = 600 + 0.45 * engine + rng.normal(0, 80, n)
    hp = 0.07 * engine + rng.normal(0, 8, n)
    speed = rng.uniform(20, 120, n)
    rpm = np.clip(900 + 22 * speed + rng.normal(0, 400, n), 900, 5000)
    pressure = rng.uniform(26, 40, n)

    mileage = (
        30
        - 0.004 * engine
        - 0.006 * weight
        - 0.015 * hp
        - 0.0022 * (speed - 60) ** 2   # best near 60 km/h
        - 0.0015 * (rpm - 2000)        # higher rpm burns more fuel
        - 0.04 * (pressure - 33) ** 2  # best near 33 psi
        + rng.normal(0, 0.7, n)        # measurement noise
    )

    return pd.DataFrame(
        {
            "engine_cc": engine,
            "weight_kg": weight,
            "horsepower": hp,
            "speed_kmph": speed,
            "rpm": rpm,
            "tyre_pressure_psi": pressure,
            TARGET: np.clip(mileage, 3, None),
        }
    ).round(2)


def load_data(path):
    if path is None:
        df = generate_data()
        df.to_csv("vehicle_data.csv", index=False)
        print("No dataset given: generated sample data -> vehicle_data.csv")
        return df

    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing these columns: {missing}")
    return df.dropna(subset=FEATURES + [TARGET])


def train_models(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    print("\nModel performance on test data")
    print(f"{'Model':<20}{'R2':>8}{'MAE (km/l)':>14}")
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        results[name] = (r2, mae, model, pred)
        print(f"{name:<20}{r2:>8.3f}{mae:>14.3f}")

    best = max(results, key=lambda k: results[k][0])
    print(f"\nBest model: {best}")
    return results[best][2], best, y_test, results[best][3]


def optimize(model, vehicle):
    """Try many speed / rpm / tyre pressure combinations for one vehicle."""
    grid = itertools.product(
        range(40, 91, 5),         # speed (km/h)
        range(1500, 3001, 100),   # engine rpm
        range(30, 37),            # tyre pressure (psi)
    )
    candidates = pd.DataFrame(
        [
            {**vehicle, "speed_kmph": s, "rpm": r, "tyre_pressure_psi": p}
            for s, r, p in grid
        ]
    )[FEATURES]
    predictions = model.predict(candidates)
    i = int(np.argmax(predictions))
    return candidates.iloc[i], predictions[i]


def save_graphs(model, name, y_test, pred):
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, pred, s=10, alpha=0.5)
    limits = [y_test.min(), y_test.max()]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Actual mileage (km/l)")
    plt.ylabel("Predicted mileage (km/l)")
    plt.title(f"Actual vs Predicted ({name})")
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    plt.close()

    if hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=FEATURES)
    else:
        importance = pd.Series(np.abs(model.coef_), index=FEATURES)
    importance.sort_values().plot.barh(figsize=(7, 4))
    plt.title("Which factors affect mileage most")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="path to your own CSV file (optional)")
    args = parser.parse_args()

    df = load_data(args.data)
    model, name, y_test, pred = train_models(df)
    save_graphs(model, name, y_test, pred)

    # Change these values to test a different vehicle
    vehicle = {"engine_cc": 1200, "weight_kg": 1100, "horsepower": 85}
    current = {"speed_kmph": 95, "rpm": 3200, "tyre_pressure_psi": 28}

    current_row = pd.DataFrame([{**vehicle, **current}])[FEATURES]
    before = model.predict(current_row)[0]
    best, after = optimize(model, vehicle)

    print("\nOptimization for sample vehicle:", vehicle)
    print(f"Current settings : {current} -> {before:.2f} km/l")
    print(
        f"Suggested        : speed {best.speed_kmph:.0f} km/h, "
        f"rpm {best.rpm:.0f}, tyre pressure {best.tyre_pressure_psi:.0f} psi "
        f"-> {after:.2f} km/l"
    )
    print(f"Predicted improvement: {after - before:.2f} km/l")
    print("\nGraphs saved: actual_vs_predicted.png, feature_importance.png")


if __name__ == "__main__":
    main()
