"""Train a model that estimates a KEAM closing rank.

Task (regression): given a course, a college and a reservation category,
predict the closing rank. The app uses this to estimate the cutoff for
category / college / course combinations that have no published rank.

Run:  python train_model.py
Output: keam_model.joblib and model_metrics.json
"""
import json

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from keam_ml import FEATURES, MODEL_PATH, TARGET, load_clean_data

RANDOM_STATE = 42


def make_pipeline(model):
    encoder = ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), FEATURES)])
    return Pipeline([("encode", encoder), ("model", model)])


def evaluate(pipe, X_train, y_train, X_test, y_test):
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    return {"MAE": round(float(mean_absolute_error(y_test, pred)), 1),
            "R2": round(float(r2_score(y_test, pred)), 3)}


def main():
    df = load_clean_data()
    X, y = df[FEATURES], df[TARGET]
    print(f"Records: {len(df)}  | rank range: {int(y.min())} to {int(y.max())}")

    candidates = {
        "Baseline (mean rank)": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    }

    # Test 1: random 80/20 split -> "fill in a missing category for a known course + college"
    tr, te = train_test_split(df.index, test_size=0.2, random_state=RANDOM_STATE)
    # Test 2: whole course+college pairs held out -> harder, "unseen course + college pair"
    groups = df.course + "|" + df.college_code
    tr_g, te_g = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(df, groups=groups))

    metrics = {"records": int(len(df)), "random_split": {}, "unseen_course_college_pairs": {}}
    print(f"\n{'Model':24s} {'Random split':>24s} {'Unseen course+college':>28s}")
    for name, model in candidates.items():
        m1 = evaluate(make_pipeline(model), X.loc[tr], y.loc[tr], X.loc[te], y.loc[te])
        m2 = evaluate(make_pipeline(model), X.iloc[tr_g], y.iloc[tr_g], X.iloc[te_g], y.iloc[te_g])
        metrics["random_split"][name], metrics["unseen_course_college_pairs"][name] = m1, m2
        print(f"{name:24s} MAE {m1['MAE']:>7.0f} R2 {m1['R2']:>6.3f}   MAE {m2['MAE']:>7.0f} R2 {m2['R2']:>6.3f}")

    # Final model: the one with the lowest error on the stricter test
    # (unseen course + college pairs), refit on all data so the app uses every record.
    # Random Forest is also much larger on disk (~137 MB), so a smaller winner is a bonus.
    real = {k: v for k, v in metrics["unseen_course_college_pairs"].items() if not k.startswith("Baseline")}
    best = min(real, key=lambda k: real[k]["MAE"])
    final = make_pipeline(candidates[best]).fit(X, y)
    joblib.dump(final, MODEL_PATH)
    metrics["saved_model"] = f"{best}, trained on all records (chosen by lowest MAE on unseen course+college pairs)"
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved {MODEL_PATH.name} and model_metrics.json")


if __name__ == "__main__":
    main()
