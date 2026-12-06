import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def train_models(X_train, X_test, y_train, y_test, task_type):
    """
    Train multiple classification or regression models and compare their metrics.

    Parameters
    ----------
    X_train, X_test : array-like or DataFrame
        Training and testing features.
    y_train, y_test : array-like
        Training and testing target values.
    task_type : str
        "Classification" or "Regression".

    Returns
    -------
    results_df : pandas.DataFrame
        Model performance comparison.
    trained_models : dict
        Successfully trained estimators, keyed by model name.
    """

    task_type = task_type.strip().lower()

    if task_type == "classification":
        models = {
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
        models = {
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
            "task_type must be 'Classification' or 'Regression'"
        )

    results = []
    trained_models = {}

    for name, model in models.items():
        try:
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
                }

            else:
                rmse = np.sqrt(mean_squared_error(y_test, predictions))

                metrics = {
                    "Model": name,
                    "R2 Score": r2_score(y_test, predictions),
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": rmse,
                }

            results.append(metrics)
            trained_models[name] = model

        except Exception as error:
            results.append({
                "Model": name,
                "Error": str(error),
            })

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
