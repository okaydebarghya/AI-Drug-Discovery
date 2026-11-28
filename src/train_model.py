
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_loader import load_dataset

from src.feature_engineering import (
    smiles_to_descriptors,
    get_feature_names,
    get_molecular_scaffold
)


def calculate_metrics(y_true, predictions):

    return {
        "MAE": float(
            mean_absolute_error(y_true, predictions)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, predictions)
            )
        ),

        "R2": float(
            r2_score(y_true, predictions)
        )
    }


def train():

    print("\nLOADING ESOL DATASET")

    df = load_dataset()

    smiles_column = "smiles"

    target_column = (
        "measured log solubility in mols per litre"
    )

    df = df.dropna(
        subset=[smiles_column, target_column]
    )

    features = []
    targets = []
    scaffolds = []
    valid_smiles = []

    print("\nGENERATING MOLECULAR FEATURES")

    for _, row in df.iterrows():

        smiles = row[smiles_column]

        try:

            vector = smiles_to_descriptors(smiles)

            scaffold = get_molecular_scaffold(smiles)

            features.append(vector)

            targets.append(
                float(row[target_column])
            )

            scaffolds.append(scaffold)

            valid_smiles.append(smiles)

        except Exception as error:

            print("Skipping molecule:", error)

    X = np.asarray(features, dtype=float)

    y = np.asarray(targets, dtype=float)

    groups = np.asarray(scaffolds)

    print("Molecular feature matrix:", X.shape)

    print("Valid molecules:", len(X))

    print("Unique scaffolds:", len(set(groups)))

    # Scaffold-based train/test split

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    groups_train = groups[train_indices]

    print("\nTRAINING SAMPLES:", len(X_train))
    print("TESTING SAMPLES:", len(X_test))

    # ML pipeline

    pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "regressor",
            ExtraTreesRegressor(
                random_state=42,
                n_jobs=1
            )
        )

    ])

    # Hyperparameter search

    parameters = {

        "regressor__n_estimators": [
            250, 400
        ],

        "regressor__max_features": [
            0.35, 0.6, 0.85, 1.0
        ],

        "regressor__min_samples_leaf": [
            1, 2, 3
        ],

        "regressor__max_depth": [
            None, 20, 35
        ]

    }

    unique_groups = len(set(groups_train))

    folds = min(3, unique_groups)

    if folds < 2:
        raise ValueError(
            "Not enough distinct scaffolds for cross-validation."
        )

    cv = GroupKFold(n_splits=folds)

    search = RandomizedSearchCV(

        estimator=pipeline,

        param_distributions=parameters,

        n_iter=12,

        scoring="neg_mean_absolute_error",

        cv=cv,

        random_state=42,

        n_jobs=-1,

        verbose=1,

        refit=True

    )

    print("\nSTARTING HYPERPARAMETER OPTIMIZATION")

    search.fit(
        X_train,
        y_train,
        groups=groups_train
    )

    best_model = search.best_estimator_

    best_model.set_params(
        regressor__n_jobs=-1
    )

    print("\nBEST PARAMETERS:")
    print(search.best_params_)

    # Final test predictions

    predictions = best_model.predict(X_test)

    # Evaluate model

    test_metrics = calculate_metrics(
        y_test,
        predictions
    )

    # Mean baseline

    baseline = DummyRegressor(
        strategy="mean"
    )

    baseline.fit(
        X_train,
        y_train
    )

    baseline_predictions = baseline.predict(X_test)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    print("\nFINAL MODEL PERFORMANCE")

    for name, value in test_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nBASELINE PERFORMANCE")

    for name, value in baseline_metrics.items():
        print(f"{name}: {value:.4f}")

    print(
        "\nBEST CROSS-VALIDATION MAE:",
        round(-search.best_score_, 4)
    )

    # Save model

    os.makedirs("models", exist_ok=True)

    bundle = {

        "model": best_model,

        "feature_names": get_feature_names(),

        "model_name": "Optimized Extra Trees",

        "fingerprint_size": 2048,

        "fingerprint_radius": 2

    }

    joblib.dump(
        bundle,
        "models/solubility_model.pkl"
    )

    # Save metrics

    metrics = {

        "model_name": "Optimized Extra Trees",

        "split_method": "Bemis-Murcko scaffold split",

        "test_metrics": test_metrics,

        "baseline_metrics": baseline_metrics,

        "cross_validation_mae": float(
            -search.best_score_
        ),

        "training_samples": int(len(X_train)),

        "testing_samples": int(len(X_test)),

        "unique_scaffolds": int(len(set(groups))),

        "best_parameters": {
            key: (
                str(value) if value is None else value
            )
            for key, value in search.best_params_.items()
        }

    }

    with open(
        "models/model_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Save test predictions for diagnostics

    results = pd.DataFrame({

        "SMILES": [
            valid_smiles[i]
            for i in test_indices
        ],

        "Actual_logS": y_test,

        "Predicted_logS": predictions,

        "Absolute_Error": np.abs(
            y_test - predictions
        )

    })

    results.to_csv(
        "models/test_predictions.csv",
        index=False
    )

    print("\nMODEL SAVED SUCCESSFULLY!")

    print("models/solubility_model.pkl")

    print("models/model_metrics.json")

    print("models/test_predictions.csv")


if __name__ == "__main__":
    train()
