import argparse
import json
from pathlib import Path

import pandas as pd
from src.preprocess import load_raw_merged
from src.utils import MODELS_DIR, load_joblib


def _load_threshold(default_threshold: float = 0.5) -> float:
    info_path = MODELS_DIR / "best_model_info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            info = json.load(f)
            return float(info.get("best_threshold", default_threshold))
    return default_threshold


def load_preprocessor():
    return load_joblib(MODELS_DIR / "preprocess_artifacts.joblib")


def predict_batch(df: pd.DataFrame, threshold: float | None = None, preprocessed: bool = False):
    """Score transactions.

    df: raw merged transaction+identity rows (same columns as the Kaggle CSVs),
        or rows from data/clean_train.csv when preprocessed=True.
    """
    model = load_joblib(MODELS_DIR / "best_model.joblib")
    pre = load_preprocessor()

    clean = df if preprocessed else pre.transform(df)
    X = clean.reindex(columns=pre.feature_columns).astype("float32")

    if threshold is None:
        threshold = _load_threshold(0.5)

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)

    out = df.copy()
    out["fraud_probability"] = prob
    out["fraud_prediction"] = pred
    out["decision_threshold"] = threshold
    return out


def main():
    parser = argparse.ArgumentParser(description="Score raw transactions with the trained model")
    parser.add_argument("--tx_path", type=str, required=True, help="e.g. data/test_transaction.csv")
    parser.add_argument("--id_path", type=str, required=True, help="e.g. data/test_identity.csv")
    parser.add_argument("--out_path", type=str, default="predictions.csv")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    raw = load_raw_merged(Path(args.tx_path), Path(args.id_path))
    scored = predict_batch(raw, threshold=args.threshold)
    cols = [c for c in ["TransactionID", "fraud_probability", "fraud_prediction", "decision_threshold"] if c in scored]
    scored[cols].to_csv(args.out_path, index=False)
    print(f"Scored {len(scored)} rows -> {args.out_path} (flagged: {int(scored['fraud_prediction'].sum())})")


if __name__ == "__main__":
    main()
