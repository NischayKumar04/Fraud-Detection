import pandas as pd

TARGET_COL = "isFraud"
SPLIT_COL = "split"
DROP_COLS = ["TransactionID", "TransactionDT", SPLIT_COL]  # ids/metadata, not features


def split_xy(df: pd.DataFrame, target_col: str = TARGET_COL):
    if target_col not in df.columns:
        raise ValueError(f"{target_col} not found in dataframe")
    X = df.drop(columns=[target_col], errors="ignore").copy()
    y = df[target_col].astype(int).copy()
    X = X.drop(columns=DROP_COLS, errors="ignore")
    return X, y


def get_split(df: pd.DataFrame, name: str, target_col: str = TARGET_COL):
    """Return (X, y) for one of the time-based splits written by src.preprocess."""
    if SPLIT_COL not in df.columns:
        raise ValueError(f"'{SPLIT_COL}' column missing -- re-run `python -m src.preprocess`")
    part = df[df[SPLIT_COL] == name]
    if part.empty:
        raise ValueError(f"No rows in split '{name}'")
    return split_xy(part, target_col=target_col)
