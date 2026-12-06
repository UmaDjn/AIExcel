"""A small decision-tree churn model using only Python's standard library.

Run: python decision_tree.py
Uses customers.csv. Blank churn cells are predicted by the trained tree.
"""

import csv
import random
from pathlib import Path


DATA = Path(__file__).with_name("customers.csv")
FEATURES = ("months_with_company", "monthly_spend", "support_calls")
MAX_DEPTH = 3


def load_rows():
    with DATA.open(newline="", encoding="utf-8") as file:
        rows = []
        for row in csv.DictReader(file):
            customer = {key: float(row[key]) for key in FEATURES}
            customer["customer_id"] = row["customer_id"]
            customer["churn"] = (row.get("churn") or "").strip().lower()
            if customer["churn"] not in ("", "yes", "no"):
                raise ValueError(f"{customer['customer_id']}: churn must be yes, no, or blank")
            rows.append(customer)
        return rows


def gini(rows):
    """Measure how mixed the yes/no labels are; zero means all the same."""
    if not rows:
        return 0
    yes_share = sum(row["churn"] == "yes" for row in rows) / len(rows)
    no_share = 1 - yes_share
    return 1 - yes_share**2 - no_share**2


def majority_label(rows):
    yes = sum(row["churn"] == "yes" for row in rows)
    no = len(rows) - yes
    return "yes" if yes >= no else "no"


def best_split(rows):
    """Find the feature and cutoff that most cleanly separate the labels."""
    parent_impurity = gini(rows)
    best = None
    for feature in FEATURES:
        values = sorted({row[feature] for row in rows})
        thresholds = [(a + b) / 2 for a, b in zip(values, values[1:])]
        for threshold in thresholds:
            left = [row for row in rows if row[feature] <= threshold]
            right = [row for row in rows if row[feature] > threshold]
            if not left or not right:
                continue
            weighted_impurity = (len(left) * gini(left) + len(right) * gini(right)) / len(rows)
            gain = parent_impurity - weighted_impurity
            if best is None or gain > best["gain"]:
                best = {"feature": feature, "threshold": threshold,
                        "left_rows": left, "right_rows": right, "gain": gain}
    return best


def build_tree(rows, depth=0):
    """Recursively ask the best question until a stopping rule is reached."""
    labels = {row["churn"] for row in rows}
    if len(labels) == 1 or depth >= MAX_DEPTH or len(rows) < 4:
        return {"prediction": majority_label(rows), "size": len(rows)}

    split = best_split(rows)
    if split is None or split["gain"] <= 0:
        return {"prediction": majority_label(rows), "size": len(rows)}

    return {
        "feature": split["feature"],
        "threshold": split["threshold"],
        "left": build_tree(split["left_rows"], depth + 1),
        "right": build_tree(split["right_rows"], depth + 1),
    }


def predict(tree, customer):
    if "prediction" in tree:
        return tree["prediction"]
    if customer[tree["feature"]] <= tree["threshold"]:
        return predict(tree["left"], customer)
    return predict(tree["right"], customer)


def trace_prediction(tree, customer, indent="    "):
    """Print each question and branch followed for one customer."""
    if "prediction" in tree:
        print(f"{indent}Reached leaf: predict {tree['prediction']}")
        return tree["prediction"]

    feature = tree["feature"]
    threshold = tree["threshold"]
    value = customer[feature]
    goes_left = value <= threshold
    answer = "Yes" if goes_left else "No"
    print(f"{indent}{feature} = {value:g}: is it <= {threshold:g}? {answer}")
    branch = tree["left"] if goes_left else tree["right"]
    return trace_prediction(branch, customer, indent + "    ")


def print_tree(tree, indent=""):
    if "prediction" in tree:
        print(f"{indent}Predict {tree['prediction']} (based on {tree['size']} training rows)")
        return
    feature = tree["feature"]
    cutoff = tree["threshold"]
    print(f"{indent}Is {feature} <= {cutoff:g}?")
    print(f"{indent}  Yes:")
    print_tree(tree["left"], indent + "    ")
    print(f"{indent}  No:")
    print_tree(tree["right"], indent + "    ")


def main():
    rows = load_rows()
    labeled = [row for row in rows if row["churn"] in ("yes", "no")]
    unlabeled = [row for row in rows if row["churn"] == ""]
    random.Random(7).shuffle(labeled)
    split = int(len(labeled) * 0.8)
    train, test = labeled[:split], labeled[split:]

    tree = build_tree(train)
    print("Decision tree learned from training rows:")
    print_tree(tree)

    if test:
        print("\nHow the tree traverses each held-out test row:")
        correct = 0
        for row in test:
            print(f"\n{row['customer_id']} (actual churn={row['churn']}):")
            guess = trace_prediction(tree, row)
            print(f"    Correct: {guess == row['churn']}")
            correct += guess == row["churn"]
        print(f"\nTest accuracy: {correct}/{len(test)} = {correct / len(test):.0%}")

    if unlabeled:
        print("\nPredictions for rows with blank churn:")
        # Refit using every labeled row before making final predictions.
        final_tree = build_tree(labeled)
        for row in unlabeled:
            print(f"\n{row['customer_id']}:")
            trace_prediction(final_tree, row)


if __name__ == "__main__":
    main()
