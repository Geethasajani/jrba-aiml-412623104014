
"""Task 3 - sort MFN support tickets with TF-IDF + Naive Bayes."""

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]

USAGE = 'Usage: python tickets.py "<ticket text>"'


def clean_text(text):
    """Convert text to lowercase and remove punctuation."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_text_model():
    """Build the TF-IDF and Multinomial Naive Bayes pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


def train_and_evaluate(df):
    """Train the model and evaluate it on the test data."""

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 3),
        "macro_f1": round(
            float(f1_score(y_test, predictions, average="macro")), 3
        )
    }

    return model, metrics, X_test, y_test


def top_words(model, category, n=5):
    """Return the top words and word pairs for a category."""

    words = model.named_steps["tfidf"].get_feature_names_out()
    nb = model.named_steps["nb"]

    category_index = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[category_index]

    ranked = sorted(
        zip(words, scores),
        key=lambda pair: (-pair[1], pair[0])
    )

    return [str(word) for word, score in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """Predict a ticket category or send it for human review."""

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    probability = float(probabilities[best_index])

    category = str(model.classes_[best_index])

    if probability < min_confidence:
        category = "needs_human"

    return category, round(probability, 2)


def main(argv=None):
    """Train on all tickets and predict a new ticket from the CLI."""

    args = sys.argv[1:] if argv is None else argv
    text = " ".join(args)

    if not text.strip():
        print(USAGE, file=sys.stderr)
        return 1

    df = pd.read_csv("data/tickets.csv")

    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, text)

    note = (
        " - send to a support agent"
        if category == "needs_human"
        else ""
    )

    print(f"{category} ({probability:.2f}){note}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
