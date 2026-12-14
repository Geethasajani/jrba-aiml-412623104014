# Malligai Fibernet - Churn Model and Ticket Classifier

## Setup
    python -m venv .venv
    .venv\Scripts\activate        (Windows)
    source .venv/bin/activate     (Mac/Linux)
    pip install -r requirements.txt

Run every command from the top folder of the repository.

## Commands
| Command | What it does |
|---|---|
| `python prep.py` | Cleans the customer data, writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Compares the churn models, runs the leakage and group checks, writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Sorts a ticket into a category, or sends it to a person |

## Tests
    python -m pytest