import pytest

from src.data_loader import load_test_data, load_training_data
from src.models import (
    AVAILABLE_MODELS,
    build_model,
    compare_models,
    evaluate_holdout,
    evaluate_model,
)


@pytest.fixture(scope="module")
def data():
    return load_training_data("Delhi"), load_test_data("Delhi")


def test_build_model_unknown_raises():
    with pytest.raises(ValueError):
        build_model("does-not-exist")


def test_evaluate_model_internal_split(data):
    train, _ = data
    res = evaluate_model(train, "Linear Regression")
    assert 0.0 <= res.r2 <= 1.0
    assert res.mae > 0
    assert len(res.y_true) == len(res.y_pred)


def test_evaluate_holdout_is_out_of_sample(data):
    train, test = data
    res = evaluate_holdout(train, test, "Ridge")
    assert res.mae > 0
    assert res.r2 > 0.5  # cross-parameter regression should be reasonably good
    coefs = res.coefficients()
    assert coefs is not None and set(coefs) == {"humidity", "wind_speed", "meanpressure"}


def test_random_forest_has_importances(data):
    train, test = data
    res = evaluate_holdout(train, test, "Random Forest")
    assert res.coefficients() is None
    imps = res.feature_importances()
    assert imps is not None
    assert abs(sum(imps.values()) - 1.0) < 1e-6


def test_compare_models_returns_sorted_table(data):
    train, test = data
    table, results = compare_models(train, test)
    assert set(results) == set(AVAILABLE_MODELS)
    assert list(table["MAE"]) == sorted(table["MAE"])
    assert {"Model", "MAE", "R²"} <= set(table.columns)
