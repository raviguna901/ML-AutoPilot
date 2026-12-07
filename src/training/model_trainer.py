import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC, SVR

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)


def train_models(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type,
    training_mode="Multiple Models",
    selected_models=None,
):
    """
    Train and compare selected classification or regression models.

    X_train, X_test must already contain numeric, model-ready features.
    Classification targets may be strings (e.g. "Satisfied") or numbers.
    training_mode: "Single Model", "Multiple Models", or "Train All Models".
    selected_models: list of exact model names from the relevant task.
    Returns (results_df, trained_models).
    """

    task_type = str(task_type).strip().lower()
    training_mode = str(training_mode).strip().lower()

    if task_type == "classification":
        available_models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "KNN Classifier": Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, random_state=42
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
            "SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC()),
            ]),
        }

    elif task_type == "regression":
        available_models = {
            "Linear Regression": LinearRegression(),
            "KNN Regressor": Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(n_neighbors=5)),
            ]),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=100, random_state=42
            ),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42),
            "SVR": Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVR()),
            ]),
        }

    else:
        raise ValueError(
            "task_type must be 'Classification' or 'Regression'."
        )

    if training_mode == "single model":
        if not selected_models or len(selected_models) != 1:
            raise ValueError("Select exactly one model in Single Model mode.")
        model_names = selected_models

    elif training_mode == "multiple models":
        if not selected_models:
            raise ValueError("Select at least one model in Multiple Models mode.")
        model_names = selected_models

    elif training_mode == "train all models":
        model_names = list(available_models.keys())

    else:
        raise ValueError(
            "training_mode must be 'Single Model', 'Multiple Models', "
            "or 'Train All Models'."
        )

    invalid_names = [
        name for name in model_names if name not in available_models
    ]
    if invalid_names:
        raise ValueError(
            f"Unknown model(s): {invalid_names}. "
            f"Available models: {list(available_models.keys())}"
        )

    models = {name: available_models[name] for name in model_names}
    results = []
    trained_models = {}

    for name, model in models.items():
        try:
            # Cross-validation on training data
            if task_type == "classification":
                cv_scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="f1_weighted",
                )

                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()

            else:
                cv_scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="neg_root_mean_squared_error",
                )

                cv_mean = -cv_scores.mean()
                cv_std = cv_scores.std()

            # Train final model
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            if task_type == "classification":
                metrics = {
                    "Model": name,
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Precision": precision_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "Recall": recall_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "F1 Score": f1_score(
                        y_test, predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "CV Mean F1": cv_mean,
                    "CV Std F1": cv_std,
                }
            else:
                rmse = np.sqrt(mean_squared_error(y_test, predictions))
                metrics = {
                    "Model": name,
                    "R2 Score": r2_score(y_test, predictions),
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": rmse,
                    "CV Mean RMSE": cv_mean,
                    "CV Std RMSE": cv_std,
                }

            results.append(metrics)
            trained_models[name] = model

        except Exception as error:
            results.append({"Model": name, "Error": str(error)})

    results_df = pd.DataFrame(results)

    if task_type == "classification" and "F1 Score" in results_df.columns:
        results_df = results_df.sort_values(
            by="F1 Score", ascending=False, na_position="last"
        )
    elif task_type == "regression" and "RMSE" in results_df.columns:
        results_df = results_df.sort_values(
            by="RMSE", ascending=True, na_position="last"
        )

    results_df = results_df.reset_index(drop=True)
    return results_df, trained_models
