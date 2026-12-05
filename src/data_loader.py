import pandas as pd
from pathlib import Path

def load_clean_train(path: str = "data/clean_train.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing file: {p}")
    # Default int64/float64 parsing of ~700 columns needs >8 GB; float32 halves it
    cols = pd.read_csv(p, nrows=0).columns
    dtypes = {c: "float32" for c in cols}
    dtypes.update({"TransactionID": "int64", "TransactionDT": "int64", "isFraud": "int8", "split": "category"})
    return pd.read_csv(p, dtype={c: t for c, t in dtypes.items() if c in cols})
