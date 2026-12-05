import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_clean_train
from src.features import SPLIT_COL, get_split
from src.utils import MODELS_DIR, save_joblib, save_json

HAS_LGBM = True
HAS_XGB = True
try:
    from lightgbm import LGBMClassifier, early_stopping as lgbm_early_stopping
except Exception:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
except Exception:
    HAS_XGB = False

BOOSTED = ("lgbm", "xgb")
# Boosted models: small learning rate, many rounds, stop once valid PR-AUC stalls
GBM_LEARNING_RATE = 0.03
GBM_MAX_ROUNDS = 4000
EARLY_STOPPING_ROUNDS = 150
# scale_pos_weight candidates for the boosted models, as a function of neg/pos on train
SPW_OPTIONS = ("none", "sqrt", "full")


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def find_best_threshold_f1(y_true, y_prob):
    p, r, t = precision_recall_curve(y_true, y_prob)
    best = {"best_f1": -1.0, "best_threshold": 0.5, "precision": 0.0, "recall": 0.0}
    for i, th in enumerate(t):
        pp, rr = p[i], r[i]
        f1 = 0.0 if (pp + rr) == 0 else 2 * pp * rr / (pp + rr)
        if f1 > best["best_f1"]:
            best = {
                "best_f1": float(f1),
                "best_threshold": float(th),
                "precision": float(pp),
                "recall": float(rr),
            }
    return best


def find_best_threshold_by_cost(y_true, y_prob, fn_cost=20.0, fp_cost=1.0):
    """Cheapest threshold on a 0.001 grid (the app's slider step).

    Without scale_pos_weight the probabilities sit near the ~3.5% base rate, so
    the optimum can be a small value like 0.04 -- the grid needs to be fine there.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    thresholds = np.round(np.arange(0.001, 1.0, 0.001), 3)
    pos = np.sort(y_prob[y_true == 1])
    neg = np.sort(y_prob[y_true == 0])
    fn = np.searchsorted(pos, thresholds, side="left")              # frauds scored below t
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left")   # legit scored >= t
    cost = fn_cost * fn + fp_cost * fp
    i = int(np.argmin(cost))
    return {
        "best_threshold": float(thresholds[i]),
        "min_cost": float(cost[i]),
        "fn": int(fn[i]),
        "fp": int(fp[i]),
        "tn": int(len(neg) - fp[i]),
        "tp": int(len(pos) - fn[i]),
    }


def confusion_dict(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def test_report(y_true, y_prob, threshold, fn_cost, fp_cost):
    m = compute_metrics(y_true, y_prob, threshold)
    m["confusion"] = confusion_dict(y_true, y_prob, threshold)
    m["cost"] = float(fn_cost * m["confusion"]["fn"] + fp_cost * m["confusion"]["fp"])
    return m


def make_model(name, spw=None, n_estimators=None):
    """Fresh, unfitted model.

    The features keep NaNs: LR and RF impute train medians inside their
    pipeline, while LightGBM/XGBoost route missing values natively.
    Boosted models early-stop on valid unless n_estimators is fixed (refit).
    """
    if name == "lr":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=300,
                solver="saga",
                random_state=42,
            )),
        ])
    if name == "rf":
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=150,
                max_depth=14,
                min_samples_split=10,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ])
    if name == "lgbm":
        return LGBMClassifier(
            n_estimators=n_estimators or GBM_MAX_ROUNDS,
            learning_rate=GBM_LEARNING_RATE,
            max_depth=8,
            num_leaves=63,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,  # without this LightGBM ignores subsample
            colsample_bytree=0.8,
            scale_pos_weight=spw or 1.0,
            metric="average_precision",
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )
    if name == "xgb":
        return XGBClassifier(
            n_estimators=n_estimators or GBM_MAX_ROUNDS,
            learning_rate=GBM_LEARNING_RATE,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw or 1.0,
            eval_metric="aucpr",
            early_stopping_rounds=None if n_estimators else EARLY_STOPPING_ROUNDS,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_model(name, model, X, y, X_valid=None, y_valid=None):
    """Fit; boosted models early-stop on (X_valid, y_valid) when given. Returns rounds used."""
    if name == "lgbm" and X_valid is not None:
        model.fit(X, y, eval_set=[(X_valid, y_valid)],
                  callbacks=[lgbm_early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        return int(model.best_iteration_)
    if name == "xgb" and X_valid is not None:
        model.fit(X, y, eval_set=[(X_valid, y_valid)], verbose=False)
        return int(model.best_iteration) + 1
    model.fit(X, y)
    return None


def predict_pos(model, X):
    return model.predict_proba(X)[:, 1].astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all", choices=["all", "lr", "rf", "lgbm", "xgb"])
    parser.add_argument("--max_rows", type=int, default=0, help="0 means use full dataset")
    parser.add_argument("--target", type=str, default="isFraud")
    parser.add_argument("--threshold_mode", type=str, default="cost", choices=["f1", "cost"])
    parser.add_argument("--fn_cost", type=float, default=20.0)
    parser.add_argument("--fp_cost", type=float, default=1.0)
    parser.add_argument("--spw", type=str, default="search", choices=["search", *SPW_OPTIONS],
                        help="scale_pos_weight for lgbm/xgb: 'search' picks none/sqrt/full on valid PR-AUC")
    parser.add_argument("--refit", action=argparse.BooleanOptionalAction, default=True,
                        help="after selecting on valid, refit each model on train+valid (default: on)")
    parser.add_argument("--models_dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    out_dir = args.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_clean_train("data/clean_train.csv")

    # optional cap for debug: keep the earliest rows of each split to preserve time order
    if args.max_rows and len(df) > args.max_rows:
        frac = args.max_rows / len(df)
        df = df.groupby(SPLIT_COL, group_keys=False, sort=False).apply(
            lambda g: g.head(max(int(len(g) * frac), 1))
        )

    # train -> fit; valid -> settings, early stopping, threshold and model selection;
    # test -> final report only
    X_train, y_train = get_split(df, "train", target_col=args.target)
    X_valid, y_valid = get_split(df, "valid", target_col=args.target)
    X_test, y_test = get_split(df, "test", target_col=args.target)
    del df

    X_train = X_train.astype("float32", copy=False)
    X_valid = X_valid.astype("float32", copy=False)
    X_test = X_test.astype("float32", copy=False)

    ratio = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))
    spw_values = {"none": 1.0, "sqrt": float(np.sqrt(ratio)), "full": ratio}

    available = ["lr", "rf"] + (["lgbm"] if HAS_LGBM else []) + (["xgb"] if HAS_XGB else [])
    if args.model != "all" and args.model not in available:
        raise SystemExit(f"Model '{args.model}' needs a library that is not installed")
    names = available if args.model == "all" else [args.model]

    # ---- Phase 1: fit on train, choose everything on valid ----------------------------
    results, final_models = {}, {}
    for name in names:
        print(f"\nTraining model: {name}")
        if name in BOOSTED:
            spw_names = list(SPW_OPTIONS) if args.spw == "search" else [args.spw]
        else:
            spw_names = [None]  # LR/RF use class_weight instead

        best, search = None, {}
        for spw_name in spw_names:
            spw = spw_values[spw_name] if spw_name else None
            model = make_model(name, spw=spw)
            rounds = fit_model(name, model, X_train, y_train, X_valid, y_valid)
            prob_valid = predict_pos(model, X_valid)
            pr = float(average_precision_score(y_valid, prob_valid))
            if spw_name:
                search[spw_name] = {"scale_pos_weight": spw, "valid_pr_auc": pr, "rounds": rounds}
                print(f"  scale_pos_weight={spw_name} ({spw:.2f}): valid PR-AUC={pr:.4f} after {rounds} rounds")
            if best is None or pr > best["pr"]:
                best = {"model": model, "prob_valid": prob_valid, "pr": pr,
                        "spw_name": spw_name, "spw": spw, "rounds": rounds}
            del model

        model, prob_valid = best["model"], best["prob_valid"]
        default_metrics = compute_metrics(y_valid, prob_valid, threshold=0.5)
        f1_search = find_best_threshold_f1(y_valid, prob_valid)
        if args.threshold_mode == "cost":
            cost_search = find_best_threshold_by_cost(
                y_valid, prob_valid, fn_cost=args.fn_cost, fp_cost=args.fp_cost
            )
            selected_threshold = cost_search["best_threshold"]
        else:
            cost_search = None
            selected_threshold = f1_search["best_threshold"]

        valid_metrics = compute_metrics(y_valid, prob_valid, threshold=selected_threshold)
        # Reported for comparison only; nothing is chosen on the test split
        test_train_only = test_report(
            y_test, predict_pos(model, X_test), selected_threshold, args.fn_cost, args.fp_cost
        )

        results[name] = {
            "params": {
                "scale_pos_weight": best["spw"],
                "scale_pos_weight_option": best["spw_name"],
                "rounds_on_train": best["rounds"],
                "rounds_final": best["rounds"],
            },
            "scale_pos_weight_search": search or None,
            "valid_default_0.5": default_metrics,
            "threshold_search_f1": f1_search,
            "threshold_search_cost": cost_search,
            "selected_threshold_mode": args.threshold_mode,
            "selected_threshold": float(selected_threshold),
            "valid_metrics": valid_metrics,
            "test_metrics_train_only": test_train_only,
            "test_metrics": test_train_only,
            "trained_on": "train",
        }
        print(
            f"  valid PR-AUC={valid_metrics['pr_auc']:.4f} @ th={selected_threshold:.3f} | "
            f"test (train-only model) PR-AUC={test_train_only['pr_auc']:.4f} "
            f"ROC-AUC={test_train_only['roc_auc']:.4f} "
            f"P={test_train_only['precision']:.4f} R={test_train_only['recall']:.4f}"
        )
        if not args.refit:
            final_models[name] = model
        del best, model

    # ---- Phase 2: refit on train+valid with the settings chosen above -------------------
    # Fraud drifts over time, so the most recent (valid) period is the most useful data.
    # Boosted models keep their early-stopped round count, scaled to the larger data.
    if args.refit:
        scale = (len(y_train) + len(y_valid)) / len(y_train)
        X_fit = pd.concat([X_train, X_valid])
        y_fit = pd.concat([y_train, y_valid])
        del X_train, X_valid

        for name in names:
            r = results[name]
            rounds = r["params"]["rounds_on_train"]
            n_final = int(round(rounds * scale)) if rounds else None
            print(f"\nRefitting {name} on train+valid" + (f" ({n_final} rounds)" if n_final else ""))
            model = make_model(name, spw=r["params"]["scale_pos_weight"], n_estimators=n_final)
            fit_model(name, model, X_fit, y_fit)
            final_models[name] = model

            tm = test_report(y_test, predict_pos(model, X_test), r["selected_threshold"],
                             args.fn_cost, args.fp_cost)
            r["params"]["rounds_final"] = n_final
            r["test_metrics"] = tm
            r["trained_on"] = "train+valid"
            print(
                f"  test PR-AUC={tm['pr_auc']:.4f} ROC-AUC={tm['roc_auc']:.4f} "
                f"P={tm['precision']:.4f} R={tm['recall']:.4f} @ th={r['selected_threshold']:.3f}"
            )

    # Every model is saved so the app can switch between them
    for name, model in final_models.items():
        save_joblib(model, out_dir / f"model_{name}.joblib")

    # Rank models on the validation split; the test split is never used for selection
    best_name = max(names, key=lambda n: results[n]["valid_metrics"]["pr_auc"])
    best_threshold = results[best_name]["selected_threshold"]
    split_sizes = {"train": int(len(y_train)), "valid": int(len(y_valid)), "test": int(len(y_test))}
    trained_on = "train+valid" if args.refit else "train"

    save_json(
        {
            "rows_used": int(sum(split_sizes.values())),
            "split_sizes": split_sizes,
            "target": args.target,
            "scale_pos_weight_ratio": ratio,
            "models": results,
            "best_model": best_name,
            "best_threshold": float(best_threshold),
            "best_valid_pr_auc": float(results[best_name]["valid_metrics"]["pr_auc"]),
            "best_test_metrics": results[best_name]["test_metrics"],
            "split_type": "time_based_train_valid_test",
            "selection_split": "valid",
            "final_models_trained_on": trained_on,
            "threshold_mode": args.threshold_mode,
            "fn_cost": args.fn_cost,
            "fp_cost": args.fp_cost,
        },
        out_dir / "metrics.json",
    )

    save_json(
        {
            "best_model": best_name,
            "best_threshold": float(best_threshold),
            "rows_used": int(sum(split_sizes.values())),
            "split_type": "time_based_train_valid_test",
            "trained_on": trained_on,
            "threshold_mode": args.threshold_mode,
            "fn_cost": args.fn_cost,
            "fp_cost": args.fp_cost,
        },
        out_dir / "best_model_info.json",
    )

    save_joblib(final_models[best_name], out_dir / "best_model.joblib")

    tm = results[best_name]["test_metrics"]
    print("\nTraining complete.")
    print(f"Split sizes: {split_sizes} | final models trained on: {trained_on}")
    print(f"Best model (by valid PR-AUC): {best_name}")
    print(f"Threshold (tuned on valid): {best_threshold:.4f}")
    print(f"Test PR-AUC={tm['pr_auc']:.4f} ROC-AUC={tm['roc_auc']:.4f} "
          f"Precision={tm['precision']:.4f} Recall={tm['recall']:.4f} Confusion={tm['confusion']}")


if __name__ == "__main__":
    main()
