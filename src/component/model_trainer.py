import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

from src.component.datatransformation import FEATURES, PREP, TARGET, preprocessor


SEED = 42


def fit_and_evaluate(data):
    train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    features, target = train[FEATURES], train[TARGET]
    test_features, actual = test[FEATURES], test[TARGET]
    search = GridSearchCV(
        Pipeline([("features", preprocessor()), ("model", Ridge())]),
        [
            {"model": [Ridge()], "model__alpha": [0.1, 1.0, 10.0]},
            {
                "model": [RandomForestRegressor(n_estimators=120, random_state=SEED)],
                "model__min_samples_leaf": [5, 12, 24],
            },
        ],
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
        error_score="raise",
    )
    search.fit(features, target)
    prediction = np.clip(search.predict(test_features), 0, 100)
    baseline = DummyRegressor(strategy="median").fit(features, target)
    errors = np.abs(actual.to_numpy() - prediction)

    best_by_model = {}
    for parameters, score in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"]):
        name = type(parameters["model"]).__name__
        best_by_model[name] = min(best_by_model.get(name, float("inf")), -float(score))

    return search.best_estimator_, {
        "model": type(search.best_estimator_["model"]).__name__,
        "parameters": {
            name.removeprefix("model__"): value
            for name, value in search.best_params_.items()
            if name.startswith("model__")
        },
        "train_rows": len(train),
        "test_rows": len(test),
        "seed": SEED,
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "r2": float(r2_score(actual, prediction)),
        "baseline_mae": float(mean_absolute_error(actual, baseline.predict(test_features))),
        "error_90": float(np.quantile(errors, 0.90)),
        "cv_mae": best_by_model,
        "prep_groups": [
            {"Test preparation": str(group), "Rows": len(group_errors), "MAE": float(group_errors.mean())}
            for group, group_errors in prep_group_errors(test_features, errors)
        ],
    }


def prep_group_errors(test_features, errors):
    for group, positions in test_features.groupby(PREP).indices.items():
        if len(positions) >= 10:
            yield group, errors[positions]
