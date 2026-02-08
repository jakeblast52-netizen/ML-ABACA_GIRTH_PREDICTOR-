import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os


def main():
    # ===============================
    # FILE PATH
    # ===============================
    file_path = r"C:\Users\wilmer hehe\OneDrive\RESEARCH\abaca_real_200.xlsx"

    if not os.path.exists(file_path):
        print(f"❌ Error: File not found -> {file_path}")
        return

    # ===============================
    # LOAD DATA
    # ===============================
    df = pd.read_excel(file_path)

    feature_cols = [
        "height_cm",
        "leaf_count",
        "moisture",
        "soil_pH",
        "temperature",
        "humidity",
        "sun_shade"
    ]
    target_col = "girth_cm"

    # ===============================
    # BASIC DATA CLEANING
    # ===============================
    df = df.dropna(subset=feature_cols + [target_col])

    df = df[
        (df["height_cm"] > 50) &
        (df["girth_cm"] > 0) &
        (df["moisture"] <= 100)
    ]

    X = df[feature_cols]
    y = df[target_col]

    # ===============================
    # LOG TRANSFORM TARGET
    # ===============================
    y_log = np.log1p(y)

    # ===============================
    # TRAIN–TEST SPLIT
    # ===============================
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_log,
        test_size=0.2,
        random_state=42
    )

    # ===============================
    # RANDOM FOREST MODEL
    # ===============================
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    # ===============================
    # MODEL EVALUATION
    # ===============================
    y_pred_log = rf_model.predict(X_test)

    y_pred = np.expm1(y_pred_log)
    y_test_real = np.expm1(y_test)

    mse = mean_squared_error(y_test_real, y_pred)
    r2 = r2_score(y_test_real, y_pred)

    print("\n" + "=" * 50)
    print("MODEL PERFORMANCE")
    print("=" * 50)
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R² Score               : {r2:.4f}")

    # ===============================
    # FEATURE IMPORTANCE
    # ===============================
    print("\n" + "=" * 50)
    print("FEATURE IMPORTANCE (%)")
    print("=" * 50)

    for f, i in sorted(
        zip(feature_cols, rf_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"{f:<15}: {i * 100:.2f}%")

    # ===============================
    # SAVE TRAINED MODEL + TEST DATA
    # ===============================
    model_package = {
        "model": rf_model,
        "features": feature_cols,
        "log_target": True,
        "X_test": X_test,   # 🔥 ADDED
        "y_test": y_test    # 🔥 ADDED (LOG SCALE)
    }

    with open("abaca_rf_model.pkl", "wb") as f:
        pickle.dump(model_package, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n✅ Model successfully saved with test data!")

    # ===============================
    # SAMPLE PREDICTION (OPTIONAL CHECK)
    # ===============================
    sample_abaca = pd.DataFrame([{
        "height_cm": 238.76,
        "leaf_count": 3.81,
        "moisture": 95,
        "soil_pH": 5.67,
        "temperature": 29.94,
        "humidity": 67,
        "sun_shade": 60
    }])

    predicted_log = rf_model.predict(sample_abaca)[0]
    predicted_girth = np.expm1(predicted_log)
    predicted_girth = max(predicted_girth, 0.5)

    print("\nPredicted Sample Abaca Girth:")
    print(f"{predicted_girth:.2f} cm")


if __name__ == "__main__":
    main()
