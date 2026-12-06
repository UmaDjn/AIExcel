"""A tiny k-nearest-neighbors churn model using only Python's standard library.

Run: python learn_ml.py
Dataset: customers.csv (one row per customer; churn is the known label).
"""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).with_name("customers.csv")
FEATURES = ("months_with_company", "monthly_spend", "support_calls")
K = 6  # Change this one value to control how many neighbors vote.


def load_rows():
    with DATA.open(newline="", encoding="utf-8") as f:
        rows = []
        for row in csv.DictReader(f):
            customer = {key: float(row[key]) for key in FEATURES}
            customer["customer_id"] = row["customer_id"]
            customer["churn"] = (row.get("churn") or "").strip().lower()
            if customer["churn"] not in ("", "yes", "no"):
                raise ValueError(f"{customer['customer_id']}: churn must be yes, no, or blank")
            rows.append(customer)
        return rows


def distance(a, b):
    """Euclidean distance after scaling each feature to a 0..1-ish range."""
    ranges = {"months_with_company": 24, "monthly_spend": 120, "support_calls": 10}
    return math.sqrt(sum(((a[key] - b[key]) / ranges[key]) ** 2 for key in FEATURES))


def get_neighbors(training_rows, customer, k=K):
    """Return the k closest labeled customers, nearest first."""
    return sorted(training_rows, key=lambda row: distance(row, customer))[:k]


def predict(training_rows, customer, k=K):
    """Find k similar known customers; use the majority churn label."""
    neighbors = get_neighbors(training_rows, customer, k)
    votes = {"yes": 0, "no": 0}
    for row in neighbors:
        votes[row["churn"]] += 1
    return max(votes, key=votes.get)


def show_prediction(training_rows, customer, customer_id, k=K):
    """Print each neighbor's label and show how the vote was decided."""
    neighbors = get_neighbors(training_rows, customer, k)
    votes = {"yes": 0, "no": 0}
    print(f"\n{customer_id}: {k} nearest neighbors")
    for rank, row in enumerate(neighbors, start=1):
        votes[row["churn"]] += 1
        print(f"  {rank}. {row['customer_id']} -> churn={row['churn']} (distance {distance(row, customer):.3f})")
    prediction = max(votes, key=votes.get)
    print(f"  Votes: yes={votes['yes']}, no={votes['no']}")
    if votes["yes"] == votes["no"]:
        print("  Tie: this script breaks ties as yes.")
    print(f"  Prediction: {prediction}")


def main():
    rows = load_rows()
    labeled = [row for row in rows if row["churn"] in ("yes", "no")]
    unlabeled = [row for row in rows if row["churn"] == ""]
    random.Random(7).shuffle(labeled)  # fixed seed makes the lesson repeatable
    split = int(len(labeled) * 0.8)
    train, test = labeled[:split], labeled[split:]

    if test:
        correct = sum(predict(train, row) == row["churn"] for row in test)
        print(f"Training rows: {len(train)} | Test rows: {len(test)}")
        print(f"Accuracy on unseen test rows: {correct}/{len(test)} = {correct / len(test):.0%}\n")

    customer = {"months_with_company": 3, "monthly_spend": 95, "support_calls": 7}
    print("New customer:", customer)
    show_prediction(train, customer, "Example customer")
    if unlabeled:
        print("\nPredictions for rows with blank churn:")
        for row in unlabeled:
            show_prediction(labeled, row, row["customer_id"])
    print("\nTry changing k, the train/test split, or the new customer's values.")


if __name__ == "__main__":
    main()
