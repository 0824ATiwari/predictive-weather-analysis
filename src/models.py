"""Model registry and training/evaluation helpers.

Two evaluation flavours are supported:

* :func:`evaluate_model` — an internal train/test split of the training data
  (kept for backwards-compatibility with the original dashboard).
* :func:`evaluate_holdout` — trains on the full training set and scores against
  the *held-out* ``DailyDelhiClimateTest.csv`` for a genuine out-of-sample
  MAE/R².
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Cross-parameter regression: predict mean temperature from the other params.
DEFAULT_FEATURES = ["humidity", "wind_speed", "meanpressure"]
DEFAULT_TARGET = "meantemp"


def build_model(name: str):
    """Instantiate a regressor (wrapped in a scaler for linear models)."""
    name = name.lower()
    if name in ("linear", "linear regression"):
        return Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    if name == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    if name == "lasso":
        return Pipeline([("scaler", StandardScaler()), ("model", Lasso(alpha=0.1))])
    if name in ("random forest", "randomforest", "rf"):
        return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    if name in ("gradient boosting", "gradientboosting", "gbr"):
        return GradientBoostingRegressor(random_state=42)
    raise ValueError(f"Unknown model: {name!r}")


AVAILABLE_MODELS = [
    "Linear Regression",
    "Ridge",
    "Lasso",
    "Random Forest",
    "Gradient Boosting",
]


@dataclass
class EvalResult:
    """Container for a single model's evaluation output."""

    name: str
    mae: float
    r2: float
    y_true: np.ndarray
    y_pred: np.ndarray
    model: object
    features: list[str]
    target: str

    @property
    def residuals(self) -> np.ndarray:
        return self.y_true - self.y_pred

    def coefficients(self) -> dict[str, float] | None:
        """Linear coefficients keyed by feature name, if the model is linear."""
        est = self.model
        if isinstance(est, Pipeline):
            est = est.named_steps.get("model")
        coef = getattr(est, "coef_", None)
        if coef is None:
            return None
        return dict(zip(self.features, np.ravel(coef)))

    def feature_importances(self) -> dict[str, float] | None:
        """Tree-based feature importances keyed by feature name, if available."""
        imp = getattr(self.model, "feature_importances_", None)
        if imp is None:
            return None
        return dict(zip(self.features, np.ravel(imp)))


def _xy(df: pd.DataFrame, features: list[str], target: str):
    return df[features], df[target]


def evaluate_model(
    df: pd.DataFrame,
    name: str = "Linear Regression",
    features: list[str] | None = None,
    target: str = DEFAULT_TARGET,
    test_size: float = 0.2,
    random_state: int = 42,
) -> EvalResult:
    """Train/evaluate a model using an internal split of ``df``."""
    features = features or DEFAULT_FEATURES
    X, y = _xy(df, features, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model = build_model(name)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return EvalResult(
        name=name,
        mae=mean_absolute_error(y_test, y_pred),
        r2=r2_score(y_test, y_pred),
        y_true=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        model=model,
        features=features,
        target=target,
    )


def evaluate_holdout(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    name: str = "Linear Regression",
    features: list[str] | None = None,
    target: str = DEFAULT_TARGET,
) -> EvalResult:
    """Train on ``train_df`` and score on the held-out ``test_df``."""
    features = features or DEFAULT_FEATURES
    X_train, y_train = _xy(train_df, features, target)
    X_test, y_test = _xy(test_df, features, target)
    model = build_model(name)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return EvalResult(
        name=name,
        mae=mean_absolute_error(y_test, y_pred),
        r2=r2_score(y_test, y_pred),
        y_true=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        model=model,
        features=features,
        target=target,
    )


def compare_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    names: list[str] | None = None,
    features: list[str] | None = None,
    target: str = DEFAULT_TARGET,
) -> tuple[pd.DataFrame, dict[str, EvalResult]]:
    """Evaluate several models and return a comparison table + results dict.

    When ``test_df`` is provided the comparison is genuinely out-of-sample;
    otherwise an internal split is used.
    """
    names = names or AVAILABLE_MODELS
    results: dict[str, EvalResult] = {}
    for name in names:
        if test_df is not None:
            results[name] = evaluate_holdout(train_df, test_df, name, features, target)
        else:
            results[name] = evaluate_model(train_df, name, features, target)

    table = pd.DataFrame(
        [{"Model": r.name, "MAE": r.mae, "R²": r.r2} for r in results.values()]
    ).sort_values("MAE").reset_index(drop=True)
    return table, results
