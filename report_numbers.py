import os
import sys

sys.path.insert(0, os.getcwd())
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

import prep
import tickets

os.makedirs("out", exist_ok=True)
raw = prep.load_raw("data/customers.csv")
s = raw.apply(lambda c: c.str.strip())
r4 = s[s["churned"].str.lower().isin(["yes", "no"])]
r5 = r4.drop_duplicates("customer_id")
clean = prep.clean_customers(raw)
print(f"Rows removed: R4={len(s) - len(r4)}  R5={len(r4) - len(r5)}  R6={len(r5) - len(clean)}")
print(prep.churn_rate_by(clean, "area_type"))

plt.figure()
prep.churn_rate_by(clean, "plan").plot(kind="bar", rot=0, title="Churn % by plan")
plt.savefig("out/extra_chart.png")

df = pd.read_csv("data/tickets.csv")
model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
print(metrics)
ConfusionMatrixDisplay.from_predictions(y_test, model.predict(X_test), xticks_rotation=30)
plt.tight_layout()
plt.savefig("out/confusion.png")
for name in tickets.CATEGORIES:
    print(name, tickets.top_words(model, name))
for text, actual, predicted in zip(X_test, y_test, model.predict(X_test)):
    if actual != predicted:
        print(f"WRONG: {text!r} actual={actual} predicted={predicted}")

trial = tickets.build_text_model().set_params(tfidf__stop_words="english")
trial.fit(df["text"], df["category"])
vocab = trial.named_steps["tfidf"].vocabulary_
print("With stop words, 'no internet' kept:", "no internet" in vocab,
      "| 'not working' kept:", "not working" in vocab)