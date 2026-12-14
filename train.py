"""Task 2 - train, compare and check the churn models."""
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import prep

NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps", "outages_last_3m",
           "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(df[features], df[TARGET], test_size=0.25,
                            stratify=df[TARGET], random_state=42)


# AI-assisted (Claude), checked by me
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    columns = ColumnTransformer([
        ("num", numbers, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("prep", columns), ("model", model)])


# AI-assisted (Claude), checked by me
def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Claude), checked by me
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({"y": list(y_true), "p": list(y_pred), "g": list(groups)})
    rows = {}
    for name, part in data.groupby("g"):
        churners = part[part["y"] == 1]
        rows[name] = {
            "customers": len(part),
            "actual_churn_pct": round(float(part["y"].mean() * 100), 1),
            "predicted_churn_pct": round(float(part["p"].mean() * 100), 1),
            "recall": round(float(churners["p"].mean()), 3) if len(churners) else 0.0,
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def show(name, result):
    print(f"{name:18} accuracy={result['accuracy']:.3f} precision={result['precision']:.3f} "
          f"recall={result['recall']:.3f} f1={result['f1']:.3f} confusion={result['confusion']}")


# AI-assisted (Claude), checked by me
def main(argv=None):
    df = prep.clean_customers(prep.load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train rows: {len(X_train)}  Test rows: {len(X_test)}  Test churners: {y_test.sum()}")

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        fitted[name] = build_pipeline(model).fit(X_train, y_train)
        results[name] = evaluate(fitted[name], X_test, y_test)
        show(name, results[name])

    # cross-validation on training rows only
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    balanced = build_pipeline(LogisticRegression(max_iter=1000, class_weight="balanced"))
    scores = cross_val_score(balanced, X_train, y_train, cv=folds, scoring="f1")
    print(f"CV F1 (logistic_balanced): {scores.mean():.3f} ± {scores.std():.3f}")

    # leakage experiment: final_bill_raised is only known after a customer leaves
    X_tr, X_te, y_tr, y_te = split_data(df, FEATURES + ["final_bill_raised"])
    leaky = build_pipeline(LogisticRegression(max_iter=1000),
                           categorical=CATEGORICAL + ["final_bill_raised"]).fit(X_tr, y_tr)
    results["leakage"] = evaluate(leaky, X_te, y_te)
    show("leakage", results["leakage"])

    print("\nGroup report (logistic_balanced, test set):")
    pred = fitted["logistic_balanced"].predict(X_test)
    print(group_report(y_test, pred, df.loc[X_test.index, "area_type"]).to_string())

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
