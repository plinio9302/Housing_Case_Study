"""Train the house price model and save everything the API needs.

Run from the repository root:

    python -m ml.train

Outputs (in ml/artifacts/):
    model.joblib      fitted scikit-learn pipeline (not committed, rebuild it)
    model_meta.json   feature schema, metrics and prediction interval factors
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from ml.features import (
    CHOICE_LABELS, FEATURES, ID_COLUMN, LOG_FEATURES, MAX_LIVING_AREA, MORTY_ID,
    NOMINAL_FEATURES, NUMERIC_FEATURES, ORDINAL_FEATURES, TARGET,
)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "housing.txt"
MORTY_PATH = ROOT / "Morty.txt"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
INTERVAL_LEVEL = 0.90


def load_housing(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the Ames data.

    keep_default_na=False matters: pandas otherwise reads the literal category
    "None" (for example MasVnrType = "None", 864 houses) as a missing value.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=["NA"])


def load_morty(path: Path = MORTY_PATH) -> pd.DataFrame:
    """Morty.txt was exported from R: it has a row name column and R renamed
    columns that start with a digit (1stFlrSF became X1stFlrSF)."""
    morty = pd.read_csv(path, index_col=0, keep_default_na=False, na_values=["NA"])
    return morty.rename(columns={"X1stFlrSF": "1stFlrSF", "X2ndFlrSF": "2ndFlrSF", "X3SsnPorch": "3SsnPorch"})


def to_model_frame(rows: pd.DataFrame | list[dict]) -> pd.DataFrame:
    """Force the exact column order and dtypes the pipeline was trained with."""
    frame = pd.DataFrame(rows)[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        frame[col] = frame[col].astype(float)
    for col in list(ORDINAL_FEATURES) + list(NOMINAL_FEATURES):
        frame[col] = frame[col].astype(object)
    return frame


def build_preprocessor(nominal_categories: dict[str, list[str]]) -> ColumnTransformer:
    plain_numeric = [c for c in NUMERIC_FEATURES if c not in LOG_FEATURES]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), plain_numeric),
            ("log", Pipeline([
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), LOG_FEATURES),
            ("ord", Pipeline([
                ("encode", OrdinalEncoder(categories=[cats for _, cats in ORDINAL_FEATURES.values()])),
                ("scale", StandardScaler()),
            ]), list(ORDINAL_FEATURES)),
            ("nom", OneHotEncoder(
                categories=[nominal_categories[c] for c in NOMINAL_FEATURES],
                handle_unknown="ignore", sparse_output=False,
            ), list(NOMINAL_FEATURES)),
        ],
        verbose_feature_names_out=False,
    )


def build_candidates(nominal_categories: dict[str, list[str]]) -> dict[str, TransformedTargetRegressor]:
    """Every candidate is preprocessing + regressor in ONE pipeline, so scaling
    and encoding are refit inside each cross validation fold (no leakage), and
    every candidate predicts log(price), converted back to dollars on output."""
    regressors = {
        # Wide grids: the old notebook's best alpha sat on the edge of its grid.
        "ridge": RidgeCV(alphas=np.logspace(-3, 4, 60)),
        "lasso": LassoCV(alphas=np.logspace(-5, 0, 60), cv=5, max_iter=50_000, random_state=SEED),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=SEED),
    }
    return {
        name: TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_preprocessor(nominal_categories)), ("model", reg)]),
            func=np.log, inverse_func=np.exp,
        )
        for name, reg in regressors.items()
    }


def score(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_abs_pct_error": float(np.median(np.abs(y_pred - y_true) / y_true) * 100),
    }


def main() -> None:
    raw = load_housing()
    n_raw = len(raw)

    # 1. Row filters, decided before looking at any model result.
    df = raw[(raw[ID_COLUMN] != MORTY_ID) & (raw["GrLivArea"] <= MAX_LIVING_AREA)].reset_index(drop=True)
    assert df[FEATURES + [TARGET]].isna().sum().sum() == 0, "selected features must have no missing values"

    X, y = to_model_frame(df), df[TARGET].astype(float)
    nominal_categories = {c: sorted(X[c].unique()) for c in NOMINAL_FEATURES}

    # 2. Split FIRST. The test set is touched exactly once, at step 4.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # 3. Model selection with cross validation on the training set only.
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = build_candidates(nominal_categories)
    cv_results, oof = {}, {}
    for name, model in candidates.items():
        oof[name] = cross_val_predict(model, X_train, y_train, cv=folds)
        cv_results[name] = score(y_train, oof[name])
        print(f"CV   {name:<18} RMSE ${cv_results[name]['rmse']:>8,.0f}   R2 {cv_results[name]['r2']:.4f}")
    best_name = min(cv_results, key=lambda n: cv_results[n]["rmse"])
    print(f"Selected by CV: {best_name}")

    # Prediction interval from out of fold residuals in log space.
    # A log residual of 0.10 means the true price was about 10.5% above the prediction.
    log_resid = np.log(y_train.to_numpy()) - np.log(oof[best_name])
    tail = (1 - INTERVAL_LEVEL) / 2
    low_factor, high_factor = (float(np.exp(q)) for q in np.quantile(log_resid, [tail, 1 - tail]))

    # 4. One final, honest evaluation on the test set.
    best = candidates[best_name].fit(X_train, y_train)
    test_pred = best.predict(X_test)
    test_metrics = score(y_test, test_pred)
    coverage = float(np.mean((y_test >= test_pred * low_factor) & (y_test <= test_pred * high_factor)))
    baseline = score(y_test, np.full(len(y_test), y_train.median()))
    print(f"TEST {best_name:<18} RMSE ${test_metrics['rmse']:>8,.0f}   R2 {test_metrics['r2']:.4f}   "
          f"{INTERVAL_LEVEL:.0%} interval covers {coverage:.1%}")
    print(f"TEST median baseline    RMSE ${baseline['rmse']:>8,.0f}")

    # 5. Morty: a house the model has never seen (removed in step 1).
    morty = load_morty()
    morty_pred = float(best.predict(to_model_frame(morty))[0])
    morty_actual = float(morty[TARGET].iloc[0])
    print(f"Morty: predicted ${morty_pred:,.0f} (range ${morty_pred * low_factor:,.0f} to "
          f"${morty_pred * high_factor:,.0f}), actual ${morty_actual:,.0f}")

    # 6. Refit on all rows for serving. Reported metrics stay those of step 4.
    final_model = candidates[best_name].fit(X, y)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, ARTIFACT_DIR / "model.joblib")

    def numeric_spec(col: str) -> dict:
        label, unit = NUMERIC_FEATURES[col]
        return {"name": col, "label": label, "unit": unit, "type": "number", "integer": True,
                "min": int(X[col].min()), "max": int(X[col].max()), "default": int(X[col].median())}

    def choice_spec(col: str, label: str, values: list[str]) -> dict:
        labels = CHOICE_LABELS.get(col, {})
        return {"name": col, "label": label, "type": "choice", "default": X[col].mode().iloc[0],
                "choices": [{"value": v, "label": labels.get(v, v)} for v in values]}

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "data": {"rows_in_file": n_raw, "rows_used": len(df), "train_rows": len(X_train),
                 "test_rows": len(X_test), "seed": SEED},
        "model": best_name,
        "features": (
            [numeric_spec(c) for c in NUMERIC_FEATURES]
            + [choice_spec(c, label, cats) for c, (label, cats) in ORDINAL_FEATURES.items()]
            + [choice_spec(c, label, nominal_categories[c]) for c, label in NOMINAL_FEATURES.items()]
        ),
        "interval": {"level": INTERVAL_LEVEL, "low_factor": low_factor, "high_factor": high_factor,
                     "test_coverage": coverage},
        "metrics": {"cv": cv_results, "test": test_metrics, "test_median_baseline": baseline},
        "morty": {
            "inputs": to_model_frame(morty).iloc[0].to_dict(),
            "predicted": morty_pred, "actual": morty_actual,
        },
    }
    (ARTIFACT_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(f"Saved model and metadata to {ARTIFACT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
