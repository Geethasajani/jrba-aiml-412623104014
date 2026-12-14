import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----
# AI-assisted (Claude), checked by me
def test_clean_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_load_raw_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        prep.load_raw(tmp_path / "missing.csv")


def test_features_have_no_leakage_or_ids():
    banned = {"customer_id", "area", "area_type", "final_bill_raised", "churned"}
    assert not banned & set(train.FEATURES)


def test_group_report():
    report = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert report.loc["A", "recall"] == 0.0
    assert report.loc["B", "recall"] == 0.667


def test_unknown_text_needs_human():
    model = tickets.build_text_model().fit(
        pd.read_csv("data/tickets.csv")["text"], pd.read_csv("data/tickets.csv")["category"])
    assert tickets.predict_ticket(model, "hello")[0] == "needs_human"


def test_tickets_usage_message(capsys):
    assert tickets.main([]) == 1
    assert "Usage:" in capsys.readouterr().err
