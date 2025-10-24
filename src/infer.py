"""Simple CLI to load outputs/model.joblib and run a JSON input.
Usage examples:
  echo '{"age": 40, "income": 50000, ...}' | python -m src.infer
  python -m src.infer '{"age": 40, "income": 50000}'
"""
import sys
import json
import joblib
import os

MODEL_PATH = os.environ.get("MODEL_PATH", "outputs/model.joblib")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        raw = sys.argv[1]
    else:
        raw = sys.stdin.read()
    try:
        obj = json.loads(raw)
    except Exception:
        print("Failed to parse JSON input")
        sys.exit(2)

    try:
        saved = joblib.load(MODEL_PATH)
        if isinstance(saved, dict) and "model" in saved and "feature_names" in saved:
            model = saved["model"]
            feat_names = saved["feature_names"]
        else:
            model = saved
            feat_names = None
    except Exception as e:
        print(f"Failed to load model: {e}")
        sys.exit(3)

    import pandas as pd
    # align keys to expected feature names (case-insensitive); fill missing with NaN
    if feat_names is not None:
        # Build lowercase mapping from input
        input_lower = {k.lower(): v for k, v in obj.items()}
        row = {}
        for k in feat_names:
            if k is None:
                row[k] = None
                continue
            # ignore common id/target names
            if k.lower() in ("loan_id", "loanid", "id", "loan_status", "approved"):
                row[k] = None
                continue
            row[k] = input_lower.get(k.lower(), None)
        X = pd.DataFrame([row])
    else:
        X = pd.DataFrame([obj])
    try:
        proba = model.predict_proba(X)[:, 1].tolist()
        pred = model.predict(X).tolist()
    except Exception:
        pred = model.predict(X).tolist()
        proba = [None for _ in pred]

    out = {"prediction": pred[0], "probability": proba[0]}
    print(json.dumps(out))
