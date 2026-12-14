"""Task 1 - load, clean and explore the MFN customer data."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Claude), checked by me
def clean_customers(raw):
    # R1: strip spaces (apply returns a new frame, so raw is not changed)
    df = raw.apply(lambda col: col.str.strip())
    # R2: Title case
    for col in ["plan", "area_type"]:
        df[col] = df[col].str.title()
    # R3: "Rs 1,099" -> 1099
    df["monthly_fee"] = (df["monthly_fee"].str.replace("Rs", "", regex=False)
                          .str.replace(",", "", regex=False).str.strip().astype(int))
    # df["monthly_fee"].str.replace("Rs", "", regex=False).str.strip().astype(int)
    # R4: yes/no -> 1/0, drop unknown outcomes
    df["churned"] = df["churned"].str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"])
    # R5: first row per customer
    df = df.drop_duplicates(subset="customer_id", keep="first")
    # R6: tenure must be a whole number >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[(tenure >= 1) & (tenure % 1 == 0)].copy()
    df["tenure_months"] = df["tenure_months"].astype(float).astype(int)
    # R7: missing speed stays NaN (filled later, inside the pipeline)
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    # R8: counts as int, original column order, fresh index
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m", "churned"]:
        df[col] = df[col].astype(int)
    return df[list(raw.columns)].reset_index(drop=True)


def churn_rate_by(df, column):
    return (df.groupby(column)["churned"].mean() * 100).round(1).sort_index()


# AI-assisted (Claude), checked by me
def save_chart(df, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col in zip(axes, ["payment_mode", "support_calls_last_3m"]):
        churn_rate_by(df, col).plot(kind="bar", ax=ax, rot=0)
        ax.set_title(f"Churn % by {col}")
        ax.set_ylabel("Churn %")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"
    raw = load_raw(path)
    df = clean_customers(raw)
    os.makedirs("out", exist_ok=True)
    df.to_csv("out/customers_clean.csv", index=False)
    save_chart(df, "out/eda.png")
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(df)}")
    print(f"Churn rate: {df['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {df['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
