# Loan Approval ML

Repository scaffold for a loan approval machine-learning project.

Project layout

```
loan-approval-ml/
├─ data/
│  └─ loan.csv                # place the Kaggle download here
├─ src/
│  └─ train_eval.py           # train + eval entrypoint (runnable)
├─ requirements.txt
├─ README.md
└─ .gitignore
```

Quick start

1. Place the Kaggle `loan.csv` dataset into the `data/` folder.
2. Create and activate a Python virtual environment (Python 3.8+ recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run training/ evaluation (stub):

```bash
python -m src.train_eval
```

What I created

- `src/train_eval.py` — runnable stub that will later implement training and evaluation.
- `.gitignore` — ignores Python artifacts and `data/*.csv` to avoid committing the dataset.
- `requirements.txt` — common ML packages (you can edit to pin versions).

Next steps

- Implement data loaders and modeling in `src/train_eval.py`.
- Add tests and CI if you want.

## Full usage (training, API and CLI inference)

1. Setup (venv + install)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train model

- Make sure `data/loan.csv` is present.
- Run the training + EDA + fallback pipeline:

```bash
MPLBACKEND=Agg python -m src.train_eval
```

Notes about the training pipeline:

- The script runs a small EDA and saves `outputs/eda_summary.txt` and `outputs/class_dist.png`.
- If the target column (`Loan_Status` / `loan_status` etc.) contains only one class, the script will:
  1.  Fit an IsolationForest to detect outliers.
  2.  Save the IsolationForest pipeline to `outputs/model_isolation.joblib` and a report `outputs/fallback_isolation_report.txt`.
  3.  Derive pseudo-labels from IsolationForest (outlier -> 1, inlier -> 0) and train a supervised classifier (LogisticRegression) on those pseudo-labels.
  4.  Save the final supervised model to `outputs/model.joblib`.

## Model file format

- `outputs/model.joblib` is a joblib dump of a dictionary with keys:
  - `model`: the sklearn Pipeline (preprocessing + estimator)
  - `feature_names`: list of feature names (strings) used during training

3. Run the FastAPI server for inference

```bash
# Start server (development)
uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

Endpoint

- POST /predict
  - Body JSON: `{ "features": { <feature_key>: <value>, ... } }`
  - Feature keys are matched case-insensitively to the saved `feature_names` and common ID/target columns (e.g., `loan_id`, `loan_status`) are ignored.
  - Response JSON: `{ "prediction": 0|1, "probability": float|null }` (probability may be null if the model doesn't support `predict_proba`).

Example curl call

```bash
curl -sS -X POST "http://127.0.0.1:8000/predict" \
	-H "Content-Type: application/json" \
	-d '{"features": {"no_of_dependents": 1, "education": "Graduate", "income_annum": 50000, "loan_amount": 150000}}'
```

4. Local CLI inference (no server)

You can run a single JSON input through the saved model using the CLI script:

```bash
python -m src.infer '{"no_of_dependents":1,"education":"Graduate","income_annum":50000,"loan_amount":150000}'
```

This will print a JSON object with `prediction` and `probability`.

## Notes / Caveats

- The current pipeline may use IsolationForest + pseudo-labeling when real labels are not available or degenerate. That means the model's class semantics may represent "anomaly vs typical" rather than the real "approved vs rejected" label. Use caution when interpreting probabilities.
- The model was retrained in the current environment when the script was run; if you move the `model.joblib` between environments with different scikit-learn versions you may see compatibility warnings. Re-train in the target environment for production use.
- To make inference more robust, provide inputs that include the key features listed in `outputs/model.joblib` → `feature_names` (you can print them with the small snippet below).

## Helpful snippets

Print feature names expected by the model:

```bash
python - <<'PY'
import joblib, json
saved = joblib.load("outputs/model.joblib")
print(json.dumps(saved.get("feature_names", []), ensure_ascii=False, indent=2))
PY
```

If anything breaks (model file not found, server errors), paste the relevant error output and I can help diagnose.
