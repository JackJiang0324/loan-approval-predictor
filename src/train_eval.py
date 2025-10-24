# src/train_eval.py
from __future__ import annotations
import argparse
import os
import joblib
import pandas as pd
import numpy as np
from typing import List

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
)
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cannot find dataset at: {path}")
    df = pd.read_csv(path)
    # 统一列名（去空格）
    df.columns = [c.strip() for c in df.columns]
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # 目标列名通常为 Loan_Status (Y/N 或 1/0)
    target_col_candidates = ["Loan_Status", "Approved", "Is_Approved", "loan_status", "approved"]
    # case-insensitive match
    cols_lower = {c.lower(): c for c in df.columns}
    target_col = None
    for cand in target_col_candidates:
        if cand.lower() in cols_lower:
            target_col = cols_lower[cand.lower()]
            break
    if target_col is None:
        raise ValueError(f"Cannot find target column in {df.columns.tolist()}")

    # 将目标映射为 0/1
    y_raw = df[target_col].astype(str).str.upper()
    if set(y_raw.unique()) <= {"Y","N"}:
        y = (y_raw == "Y").astype(int)
    elif set(y_raw.unique()) <= {"1","0"}:
        y = y_raw.astype(int)
    else:
        # 兜底：尝试把正例定义为“非N/0”
        y = (~y_raw.isin(["N","0"])).astype(int)

    # 去除明显无用列（目标列及 ID 列，ID 列可能大小写不同）
    id_candidates = ["loan_id", "loanid", "id"]
    cols_lower = {c.lower(): c for c in df.columns}
    drop_cols = [target_col]
    for ic in id_candidates:
        if ic in cols_lower:
            drop_cols.append(cols_lower[ic])
            break
    X = df.drop(columns=drop_cols, errors="ignore")

    # 列分类
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    return X, y, num_cols, cat_cols

def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    num_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_tf = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", num_tf, num_cols),
            ("cat", cat_tf, cat_cols),
        ]
    )
    return pre

def build_model(model_name: str):
    if model_name.lower() in ["lr", "logreg", "logistic"]:
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    elif model_name.lower() in ["rf", "randomforest"]:
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=SEED, class_weight="balanced_subsample"
        )
    else:
        raise ValueError("model must be one of: lr, rf")
    return clf

def train_and_eval(X: pd.DataFrame, y: pd.Series, model_name: str, test_size: float, out_dir: str):
    pre = build_preprocessor(
        num_cols=X.select_dtypes(include=[np.number]).columns.tolist(),
        cat_cols=[c for c in X.columns if c not in X.select_dtypes(include=[np.number]).columns]
    )
    clf = build_model(model_name)
    pipe = Pipeline(steps=[("pre", pre), ("model", clf)])

    # If target has only one class, perform unsupervised fallback using IsolationForest
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        print(f"[Warning] Target contains only one class: {unique_classes}. Running IsolationForest fallback.")
        os.makedirs(out_dir, exist_ok=True)
        # Build preprocessor based on X's dtypes
        pre = build_preprocessor(
            num_cols=X.select_dtypes(include=[np.number]).columns.tolist(),
            cat_cols=[c for c in X.columns if c not in X.select_dtypes(include=[np.number]).columns]
        )
        iso = IsolationForest(n_estimators=200, contamination='auto', random_state=SEED)
        iso_pipe = Pipeline(steps=[("pre", pre), ("iso", iso)])

        # fit on all available X
        iso_pipe.fit(X)

        # predict anomalies (-1 for outlier, 1 for inlier)
        preds = iso_pipe.predict(X)
        n_outliers = int((preds == -1).sum())

        report_path = os.path.join(out_dir, "fallback_isolation_report.txt")
        with open(report_path, "w") as f:
            f.write(f"rows={len(X)}\nfeatures={len(X.columns)}\n")
            f.write(f"isolation_outliers={n_outliers}\n")

    model_path = os.path.join(out_dir, "model_isolation.joblib")
    joblib.dump(iso_pipe, model_path)

    print(f"[Saved] {report_path}")
    print(f"[Saved] {model_path}")

    # --- pseudo-labeling: use IsolationForest to create labels and train a supervised model ---
    # preds: -1 = outlier, 1 = inlier. We'll map inlier->0 (negative), outlier->1 (positive)
    pseudo_y = (preds == -1).astype(int)

    print("[Info] Training supervised classifier on pseudo-labels (IsolationForest-derived)")
    clf = build_model("lr")
    supervised_pipe = Pipeline(steps=[("pre", pre), ("model", clf)])
    supervised_pipe.fit(X, pseudo_y)

    final_model_path = os.path.join(out_dir, "model.joblib")
    # Save both the pipeline and the feature names so inference can align inputs
    joblib.dump({"model": supervised_pipe, "feature_names": list(X.columns)}, final_model_path)
    print(f"[Saved] {final_model_path}")

    return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    # 有些模型支持 predict_proba
    try:
        y_proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        y_proba = None
        auc = np.nan

    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"ROC-AUC: {auc:.4f}" if not np.isnan(auc) else "ROC-AUC: NA")

    # 混淆矩阵图
    cm = confusion_matrix(y_test, y_pred)
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix ({model_name.upper()})")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, f"confusion_{model_name}.png")
    plt.savefig(cm_path)
    print(f"[Saved] {cm_path}")

    # ROC 曲线（如果有概率）
    if y_proba is not None:
        plt.figure(figsize=(4,3))
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title(f"ROC Curve ({model_name.upper()})")
        plt.tight_layout()
        roc_path = os.path.join(out_dir, f"roc_{model_name}.png")
        plt.savefig(roc_path)
        print(f"[Saved] {roc_path}")

    # 保存模型（含预处理）
    model_path = os.path.join(out_dir, f"model_{model_name}.joblib")
    joblib.dump(pipe, model_path)
    print(f"[Saved] {model_path}")


def do_eda(df: pd.DataFrame, out_dir: str):
    """Compute small EDA summary and save results/plot to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "eda_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"rows={len(df)}\ncolumns={len(df.columns)}\n\n")
        f.write("# Column null counts and dtypes\n")
        nulls = df.isnull().sum()
        dtypes = df.dtypes
        for c in df.columns:
            f.write(f"{c}: dtype={dtypes[c]}, nulls={nulls[c]}\n")

        f.write("\n# Head (first 5 rows)\n")
        f.write(df.head().to_string(index=False))
        f.write("\n")

    # If there's a target-like column, try to plot its distribution
    possible_targets = ["loan_status", "Loan_Status", "approved", "Approved"]
    target_col = None
    cols_lower = {c.lower(): c for c in df.columns}
    for t in possible_targets:
        if t.lower() in cols_lower:
            target_col = cols_lower[t.lower()]
            break

    if target_col is not None:
        try:
            plt.figure(figsize=(4,3))
            sns.countplot(x=target_col, data=df)
            plt.title("Target distribution")
            plt.tight_layout()
            plot_path = os.path.join(out_dir, "class_dist.png")
            plt.savefig(plot_path)
            print(f"[Saved] {plot_path}")
        except Exception as e:
            print(f"[EDA] failed to plot target distribution: {e}")
    else:
        print("[EDA] No target-like column found for distribution plot.")


def main():
    parser = argparse.ArgumentParser(description="Loan Approval Prediction")
    parser.add_argument("--data", type=str, default="data/loan.csv", help="Path to CSV")
    parser.add_argument("--model", type=str, default="lr", choices=["lr","rf"], help="Model: lr(logistic) or rf(randomforest)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--out", type=str, default="outputs")
    args = parser.parse_args()

    df = load_data(args.data)
    # small EDA
    do_eda(df, args.out)
    X, y, num_cols, cat_cols = basic_clean(df)
    print(f"[Info] rows={len(df)}, features={len(X.columns)} (num={len(num_cols)}, cat={len(cat_cols)})")
    train_and_eval(X, y, args.model, args.test_size, args.out)

if __name__ == "__main__":
    main()
