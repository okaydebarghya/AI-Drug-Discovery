import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_loader import load_dataset

from src.feature_engineering import (
    smiles_to_descriptors,
    get_feature_names
)


def train():

    print("Loading dataset...")

    df = load_dataset()

    smiles_column = "smiles"

    target_column = (
        "measured log solubility in mols per litre"
    )

    df = df.dropna(
        subset=[smiles_column, target_column]
    )

    print("Generating molecular descriptors...")

    X = []
    y = []

    for _, row in df.iterrows():

        try:

            features = smiles_to_descriptors(
                row[smiles_column]
            )

            X.append(features)

            y.append(
                float(row[target_column])
            )

        except Exception as error:

            print("Skipping invalid molecule:", error)

    X = np.array(X, dtype=float)

    y = np.array(y, dtype=float)

    print("Feature matrix shape:", X.shape)

    # Split dataset into training and testing sets

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42
        )
    )

    # Create machine learning pipeline

    model = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_split=2,
                random_state=42,
                n_jobs=-1
            )
        )

    ])

    print("Training model...")

    model.fit(X_train, y_train)

    print("Model training completed!")

    # Predictions

    predictions = model.predict(X_test)

    # Evaluation

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMODEL PERFORMANCE")

    print("MAE:", round(mae, 4))

    print("RMSE:", round(rmse, 4))

    print("R2 Score:", round(r2, 4))

    # Save model

    os.makedirs("models", exist_ok=True)

    model_bundle = {

        "model": model,

        "feature_names": get_feature_names()

    }

    joblib.dump(
        model_bundle,
        "models/solubility_model.pkl"
    )

    # Save evaluation metrics

    metrics = {

        "MAE": float(mae),

        "RMSE": float(rmse),

        "R2": float(r2),

        "training_samples": int(len(X_train)),

        "testing_samples": int(len(X_test))

    }

    with open(
        "models/model_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nModel saved successfully!")

    print("Location: models/solubility_model.pkl")


if __name__ == "__main__":

    train()