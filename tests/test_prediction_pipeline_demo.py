import pytest
import pandas as pd
import numpy as np
import math
from prediction_pipeline_demo import data_preparation, data_split, train_model, eval_model

@pytest.fixture
def housing_data_sample():
    rows = []
    base = {
        "price": 13_300_000,
        "area": 7420,
        "bedrooms": 4,
        "bathrooms": 2,
        "stories": 3,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "no",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "parking": 2,
        "prefarea": "yes",
        "furnishingstatus": "furnished",
    }
    # Create 10 slightly varied rows
    for i in range(10):
        rows.append({
            **base,
            "price": base["price"] - i * 100_000,
            "area": base["area"] + i * 150,
            "bedrooms": 3 + (i % 3),
            "bathrooms": 2 + (i % 3),
            "stories": 2 + (i % 3),
            "mainroad": "yes" if i % 2 == 0 else "no",
            "guestroom": "no" if i % 3 else "yes",
            "basement": "no" if (i+1) % 3 else "yes",
            "hotwaterheating": "no" if i % 4 else "yes",
            "airconditioning": "yes" if i % 5 else "no",
            "parking": 1 + (i % 3),
            "prefarea": "yes" if i % 2 == 0 else "no",
            "furnishingstatus": "furnished" if i % 2 == 0 else "unfurnished",
        })
    return pd.DataFrame(rows)

def test_data_preparation(housing_data_sample):
    feature_df, target_series = data_preparation(housing_data_sample)
    # Target and datapoints have same length
    assert feature_df.shape[0] == len(target_series)
    # Features are numeric/bool after one-hot
    numeric_bool_cols = feature_df.select_dtypes(include=(np.number, bool)).shape[1]
    assert feature_df.shape[1] == numeric_bool_cols
    # No missing values in features (common expectation after prep)
    assert not feature_df.isna().any().any()

@pytest.fixture
def feature_target_sample(housing_data_sample):
    feature_df, target_series = data_preparation(housing_data_sample)
    return (feature_df, target_series)

def test_data_split_returns_four_parts(feature_target_sample):
    # get the split
    parts = data_split(*feature_target_sample)
    # assertions
    assert isinstance(parts, tuple)
    assert len(parts) == 4
    X_train, X_test, y_train, y_test = parts
    # basic sanity: non-empty splits and matching lengths
    assert len(X_train) > 0 and len(X_test) > 0
    assert len(y_train) > 0 and len(y_test) > 0
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

def test_end_to_end_train_and_eval(feature_target_sample):
    X_train, X_test, y_train, y_test = data_split(*feature_target_sample)
    model = train_model(X_train, y_train)
    score = eval_model(X_test, y_test, model)

    # type + finiteness
    assert isinstance(score, (float, np.floating))
    assert not (math.isnan(score) or math.isinf(score))

    # R^2 is typically in [-inf, 1], but in practice here we expect a sane bound
    assert -1.0 <= float(score) <= 1.0
