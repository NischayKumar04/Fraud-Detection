import argparse
import json
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from src.utils import DATA_DIR, MODELS_DIR, ensure_dirs, save_joblib

TARGET_COL = "isFraud"
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
VELOCITY_KEYS = ["card1", "card2", "addr1"]

# Time-ordered split: earliest 70% train, next 10% valid (model/threshold selection),
# last 20% test (final reporting only).
VALID_SIZE = 0.1
TEST_SIZE = 0.2


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        dt = df[col].dtype
        if dt == "float64":
            df[col] = df[col].astype("float32")
        elif dt == "int64":
            cmin, cmax = df[col].min(), df[col].max()
            if cmin >= 0 and cmax <= 255:
                df[col] = df[col].astype("uint8")
            elif cmin >= -128 and cmax <= 127:
                df[col] = df[col].astype("int8")
            elif cmin >= -32768 and cmax <= 32767:
                df[col] = df[col].astype("int16")
            else:
                df[col] = df[col].astype("int32")
    return df


def load_raw_merged(tx_path, id_path) -> pd.DataFrame:
    train_tx = pd.read_csv(tx_path)
    train_id = pd.read_csv(id_path)
    # Kaggle's test_identity.csv names columns "id-01" instead of "id_01"
    train_id.columns = [c.replace("id-", "id_") for c in train_id.columns]
    df = pd.merge(train_tx, train_id, on=ID_COL, how="left")
    del train_tx, train_id
    gc.collect()
    return df


def assign_time_split(df: pd.DataFrame, valid_size: float = VALID_SIZE, test_size: float = TEST_SIZE) -> pd.Series:
    """Label each row train/valid/test by its rank in TransactionDT."""
    order = df[TIME_COL].rank(method="first").to_numpy() - 1
    n = len(df)
    train_end = int(n * (1 - valid_size - test_size))
    valid_end = int(n * (1 - test_size))
    split = np.where(order < train_end, "train", np.where(order < valid_end, "valid", "test"))
    return pd.Series(split, index=df.index, name="split")


# ---------------------------------------------------------------------------
# Stateless features (row-wise, no fitting needed)
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    if TIME_COL in df.columns:
        df["hour"] = ((df[TIME_COL] // 3600) % 24).astype("int8")
        df["day"] = ((df[TIME_COL] // (3600 * 24)) % 7).astype("int8")
        df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype("int8")
        df["is_fraud_peak_hour"] = df["hour"].isin([3, 4, 5]).astype("int8")
        df["is_weekend"] = df["day"].isin([5, 6]).astype("int8")
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    if "TransactionAmt" in df.columns:
        df["log_amount"] = np.log1p(df["TransactionAmt"]).astype("float32")
        cents = (df["TransactionAmt"] - df["TransactionAmt"].fillna(0).astype(int)).round(2)
        df["amount_cents"] = cents.astype("float32")
        df["is_round_amount"] = (df["amount_cents"] == 0).astype("int8")
        df["amount_bucket"] = pd.cut(
            df["TransactionAmt"],
            bins=[0, 50, 100, 200, 500, 1000, 5000, float("inf")],
            labels=[0, 1, 2, 3, 4, 5, 6],
        ).astype("float32")
    return df


# ---------------------------------------------------------------------------
# Stateful features (statistics learned from the training period only)
# ---------------------------------------------------------------------------
def fit_velocity_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for col in VELOCITY_KEYS:
        if col not in df.columns:
            continue
        g = df.groupby(col)["TransactionAmt"]
        stats[col] = pd.DataFrame({"count": g.size(), "mean": g.mean(), "std": g.std()})
    return stats


def apply_velocity_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    for col, s in stats.items():
        if col not in df.columns:
            df[col] = np.nan
        key = df[col]
        df[f"{col}_txn_count"] = key.map(s["count"]).fillna(0).astype("int32")
        df[f"{col}_mean_amt"] = key.map(s["mean"]).fillna(0).astype("float32")
        df[f"{col}_amt_deviation"] = (df["TransactionAmt"] - df[f"{col}_mean_amt"]).abs().fillna(0).astype("float32")
        df[f"{col}_std_amt"] = key.map(s["std"]).fillna(0).astype("float32")
    return df


def fit_graph_stats(df: pd.DataFrame) -> dict:
    """Card graph: two cards are linked when they share a billing address."""
    if not {"card1", "addr1"}.issubset(df.columns):
        return {}

    G = nx.Graph()

    card_counts = df["card1"].value_counts()
    active_cards = card_counts[card_counts >= 3].index
    df_graph = df[df["card1"].isin(active_cards)][["card1", "addr1"]].dropna()

    addr_groups = df_graph.groupby("addr1")["card1"].apply(lambda s: sorted(set(s)))

    for _, cards in addr_groups.items():
        if len(cards) < 2 or len(cards) > 50:
            continue
        for i in range(len(cards)):
            for j in range(i + 1, min(len(cards), i + 10)):
                G.add_edge(cards[i], cards[j])

    return {
        "degree": pd.Series(dict(G.degree()), dtype="float64"),
        "clustering": pd.Series(nx.clustering(G), dtype="float64"),
        "pagerank": pd.Series(nx.pagerank(G, max_iter=50, tol=1e-4), dtype="float64"),
    }


def apply_graph_stats(df: pd.DataFrame, graph: dict) -> pd.DataFrame:
    if not graph:
        return df
    if "card1" not in df.columns:
        df["card1"] = np.nan
    for name, s in graph.items():
        df[f"graph_{name}"] = df["card1"].map(s).fillna(0).astype("float32")
    df["graph_degree_log"] = np.log1p(df["graph_degree"]).astype("float32")
    return df


class FraudPreprocessor:
    """Fit on the training period, then transform any raw (merged) transaction frame.

    Everything that depends on data statistics -- dropped columns, velocity
    aggregates, graph centralities, missing-flag columns and label encoders --
    is learned in fit() so validation/test/new data never leak in.

    Numeric NaNs are left in place: XGBoost/LightGBM route them natively (being
    missing is itself a fraud signal here), and the LR/RF pipelines in
    src.train impute train-split medians themselves.
    """

    def __init__(self, drop_missing_threshold: float = 90.0):
        self.drop_missing_threshold = drop_missing_threshold

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop(columns=self.dropped_cols, errors="ignore")
        # Training rows went through reduce_memory() (float64 -> float32) before
        # fit/transform. Match that here so raw inputs get identical features,
        # e.g. amount_cents of 5.075 is 0.07 in float32 but 0.08 in float64.
        f64 = df.select_dtypes(include="float64").columns
        if len(f64):
            df[f64] = df[f64].astype("float32")
        df = add_time_features(df)
        df = add_amount_features(df)
        df = apply_velocity_stats(df, self.velocity_stats)
        df = apply_graph_stats(df, self.graph_stats)
        return df

    def fit(self, df: pd.DataFrame) -> "FraudPreprocessor":
        missing_pct = df.isnull().mean() * 100
        self.dropped_cols = missing_pct[missing_pct > self.drop_missing_threshold].index.tolist()

        base = df.drop(columns=self.dropped_cols, errors="ignore")
        self.velocity_stats = fit_velocity_stats(base)
        self.graph_stats = fit_graph_stats(base)
        del base

        feats = self._engineer(df.copy())
        # TransactionDT is passed through as metadata, not used as a feature:
        # every later timestamp lies outside the training range, so trees can't
        # generalise from it (hour/day already capture the time-of-week signal).
        feats = feats.drop(columns=[TARGET_COL, ID_COL, TIME_COL], errors="ignore")

        self.cat_cols = feats.select_dtypes(include=["object"]).columns.tolist()
        self.num_cols = [c for c in feats.columns if c not in self.cat_cols]

        num_missing = feats[self.num_cols].isnull().mean() * 100
        self.flag_cols = num_missing[(num_missing > 1) & (num_missing < 90)].index.tolist()

        # Deterministic label encoding; categories unseen in training map to -1
        self.label_encoders = {}
        for c in self.cat_cols:
            cats = sorted(feats[c].fillna("Unknown").astype(str).unique().tolist())
            self.label_encoders[c] = {v: i for i, v in enumerate(cats)}

        self.feature_columns = (
            list(feats.columns) + [f"{c}_was_missing" for c in self.flag_cols]
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._engineer(df.copy())

        # Raw inputs may lack some columns (e.g. no identity row): treat as missing
        missing = [c for c in self.num_cols + self.cat_cols if c not in df.columns]
        if missing:
            df = pd.concat([df, pd.DataFrame(np.nan, index=df.index, columns=missing)], axis=1)

        flags = pd.DataFrame(
            {f"{c}_was_missing": df[c].isnull().astype("int8") for c in self.flag_cols},
            index=df.index,
        )
        for c in self.cat_cols:
            enc = self.label_encoders[c]
            df[c] = df[c].fillna("Unknown").astype(str).map(enc).fillna(-1).astype("int32")
        df = pd.concat([df, flags], axis=1)

        keep = [c for c in (ID_COL, TIME_COL) if c in df.columns]
        keep += self.feature_columns
        if TARGET_COL in df.columns:
            keep.append(TARGET_COL)
        return df[keep]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tx_path", type=str, default=str(DATA_DIR / "train_transaction.csv"))
    parser.add_argument("--id_path", type=str, default=str(DATA_DIR / "train_identity.csv"))
    parser.add_argument("--out_path", type=str, default=str(DATA_DIR / "clean_train.csv"))
    parser.add_argument("--drop_missing_threshold", type=float, default=90.0)
    args = parser.parse_args()

    ensure_dirs()

    tx_path = Path(args.tx_path)
    id_path = Path(args.id_path)
    out_path = Path(args.out_path)

    if not tx_path.exists() or not id_path.exists():
        raise FileNotFoundError("Missing train_transaction.csv or train_identity.csv in data/")

    print("Loading + merging raw files...")
    df = load_raw_merged(tx_path, id_path)

    print("Reducing memory...")
    df = reduce_memory(df)

    print("Assigning time-based train/valid/test split...")
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    split = assign_time_split(df)

    print("Fitting preprocessor on train period only...")
    # Import via the package path so the pickle references src.preprocess, not __main__
    from src.preprocess import FraudPreprocessor as Preprocessor
    pre = Preprocessor(drop_missing_threshold=args.drop_missing_threshold)
    pre.fit(df[split == "train"])

    print("Transforming all rows...")
    out = pre.transform(df)
    out["split"] = split.values
    del df
    gc.collect()

    print("Final memory reduce...")
    out = reduce_memory(out)

    print(f"Saving clean dataset -> {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    save_joblib(pre, MODELS_DIR / "preprocess_artifacts.joblib")

    with open(MODELS_DIR / "preprocess_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows": int(out.shape[0]),
                "cols": int(out.shape[1]),
                "split_counts": {k: int(v) for k, v in split.value_counts().items()},
                "fit_on": "train",
                "n_features": len(pre.feature_columns),
                "dropped_cols": len(pre.dropped_cols),
                "output": str(out_path.name),
                "artifacts": "preprocess_artifacts.joblib",
            },
            f,
            indent=2,
        )

    print("✅ Preprocess complete.")
    print(f"Shape: {out.shape}")


if __name__ == "__main__":
    main()
