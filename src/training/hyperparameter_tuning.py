import pandas as pd

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LinearRegression

from scipy.stats import randint, uniform


def get_model_and_params(model_name, task_type):
    """
    Return an estimator and its hyperparameter search space.
    model_name must match a name in the Phase 6 model comparison.
    """

    task_type = task_type.strip().lower()
    model_name = model_name.strip()

    if task_type == "classification":
        configs = {
            "Logistic Regression": (
                LogisticRegression(max_iter=2000),
                {
                    "C": [0.01, 0.1, 1, 10],
                    "solver": ["lbfgs"],
                },
            ),
            "KNN Classifier": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsClassifier()),
                ]),
                {
                    "model__n_neighbors": [3, 5, 7, 9, 11, 15],
                    "model__weights": ["uniform", "distance"],
                    "model__metric": ["euclidean", "manhattan"],
                },
            ),
            "Decision Tree": (
                DecisionTreeClassifier(random_state=42),
                {
                    "max_depth": [None, 5, 10, 20],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                    "criterion": ["gini", "entropy"],
                },
            ),
            "Random Forest": (
                RandomForestClassifier(random_state=42),
                {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                    "max_features": ["sqrt", "log2"],
                },
            ),
            "Gradient Boosting": (
                GradientBoostingClassifier(random_state=42),
                {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [2, 3, 5],
                    "subsample": [0.8, 1.0],
                },
            ),
            "SVM": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", SVC()),
                ]),
                {
                    "model__C": [0.1, 1, 10],
                    "model__kernel": ["linear", "rbf"],
                    "model__gamma": ["scale", "auto"],
                },
            ),
        }

    elif task_type == "regression":
        configs = {
            "Linear Regression": (
                LinearRegression(),
                {"fit_intercept": [True, False]},
            ),
            "KNN Regressor": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", KNeighborsRegressor()),
                ]),
                {
                    "model__n_neighbors": [3, 5, 7, 9, 11, 15],
                    "model__weights": ["uniform", "distance"],
                    "model__metric": ["euclidean", "manhattan"],
                },
            ),
            "Decision Tree": (
                DecisionTreeRegressor(random_state=42),
                {
                    "max_depth": [None, 5, 10, 20],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                },
            ),
            "Random Forest": (
                RandomForestRegressor(random_state=42),
                {
                    "n_estimators": [100, 200, 300],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5, 10],
                    "min_samples_leaf": [1, 2, 4],
                    "max_features": [1.0, "sqrt"],
                },
            ),
            "Gradient Boosting": (
                GradientBoostingRegressor(random_state=42),
                {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "max_depth": [2, 3, 5],
                    "subsample": [0.8, 1.0],
                },
            ),
            "SVR": (
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", SVR()),
                ]),
                {
                    "model__C": [0.1, 1, 10],
                    "model__kernel": ["linear", "rbf"],
                    "model__epsilon": [0.01, 0.1, 0.2],
                },
            ),
        }

    else:
        raise ValueError("task_type must be 'Classification' or 'Regression'")

    if model_name not in configs:
        raise ValueError(f"Unsupported model: {model_name}")

    return configs[model_name]


def tune_model(
    model_name,
    X_train,
    y_train,
    task_type,
    search_method="GridSearchCV",
    cv=5,
    n_iter=20,
    random_state=42,
    n_jobs=-1,
):
    """
    Tune one model using training data only.

    Returns:
        best_estimator: fitted best estimator
        results_df: cross-validation results sorted by score
        search: fitted GridSearchCV or RandomizedSearchCV object
    """

    estimator, param_space = get_model_and_params(model_name, task_type)
    task_type = task_type.strip().lower()

    scoring = "f1_weighted" if task_type == "classification" else "neg_root_mean_squared_error"

    if search_method == "GridSearchCV":
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_space,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            refit=True,
            return_train_score=True,
        )

    elif search_method == "RandomizedSearchCV":
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            random_state=random_state,
            refit=True,
            return_train_score=True,
        )

    else:
        raise ValueError("search_method must be GridSearchCV or RandomizedSearchCV")

    search.fit(X_train, y_train)

    results_df = pd.DataFrame(search.cv_results_)
    results_df = results_df.sort_values(
        by="rank_test_score"
    ).reset_index(drop=True)

    return search.best_estimator_, results_df, search
