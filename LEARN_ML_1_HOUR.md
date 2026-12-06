# Learn a machine learning model in one hour

This lesson builds a small **k-nearest-neighbors (k-NN)** model that predicts whether a customer will churn. It uses Python's standard library, so there is nothing to install.

## Run it

From this folder, run:

```powershell
python learn_ml.py
```

The program reports accuracy on held-out labeled rows, predicts churn for one example customer, and predicts any rows whose `churn` cell is blank. `customers.csv` is a familiar table: one row per customer, feature columns, and an outcome (`churn`). `customer_id` is an identifier and is deliberately not used as a feature.

## One-hour route

| Time | Activity |
|---|---|
| 0–10 min | Inspect `customers.csv`. Identify the rows, input columns (features), and outcome (label). |
| 10–20 min | Read `load_rows` and `main`. Follow how the CSV becomes rows, then is shuffled and split into training and test data. |
| 20–35 min | Read `distance` and `predict`. k-NN finds the five most similar training examples and lets their majority label vote. |
| 35–45 min | Trace the evaluation loop. Predictions are compared with known test labels; accuracy is correct predictions divided by all test predictions. |
| 45–60 min | Experiment: change `k=5` to 1 or 9; change the new customer's values; remove one feature from `FEATURES` and the matching range; compare the output. |

## The database-to-model translation

- **A row** is one example (one customer).
- **Feature columns** are the information the model may use to make a prediction.
- **Label column** is the answer the model is learning to predict.
- **Blank label** means the outcome is unknown; the row is a prediction request, not a training example.
- **Training set** is the examples the model can consult.
- **Test set** is kept aside to check whether predictions work on examples it did not consult.
- **Model** here means the prediction procedure plus its stored training examples. k-NN does not fit a complicated equation; it compares a new row with known rows.

The feature ranges in `distance` scale the measurements so monthly spend does not dominate just because its numeric values are larger. The values are simple teaching choices, not production settings.

## What to notice

Changing `k` changes how many neighbors vote. A very small `k` can be sensitive to one row; a large `k` can wash out local patterns. Accuracy is only a first check: this small, hand-made dataset is illustrative, and real churn data can be imbalanced, noisy, or contain information that would not be known at prediction time. A real project also needs careful data splitting, better validation, and checks for bias and data leakage.
