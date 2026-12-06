import optuna

from sklearn.model_selection import cross_val_score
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


def build_model(trial, model_name, task_type):
    task_type = task_type.strip().lower()

    if task_type == "classification":
        if model_name == "Logistic Regression":
            return LogisticRegression(
                C=trial.suggest_float("C", 0.01, 10.0, log=True),
                max_iter=2000,
            )

        if model_name == "KNN Classifier":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(
                    n_neighbors=trial.suggest_int("n_neighbors", 3, 25, step=2),
                    weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
                    metric=trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
                )),
            ])

        if model_name == "Decision Tree":
            return DecisionTreeClassifier(
                max_depth=trial.suggest_int("max_depth", 2, 30),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
                random_state=42,
            )

        if model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
                max_depth=trial.suggest_int("max_depth", 3, 30),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
                random_state=42,
                n_jobs=-1,
            )

        if model_name == "Gradient Boosting":
            return GradientBoostingClassifier(
                n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 6),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                random_state=42,
            )

        if model_name == "SVM":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVC(
                    C=trial.suggest_float("C", 0.01, 100.0, log=True),
                    kernel=trial.suggest_categorical("kernel", ["linear", "rbf"]),
                    gamma=trial.suggest_categorical("gamma", ["scale", "auto"]),
                )),
            ])

    elif task_type == "regression":
        if model_name == "Linear Regression":
            return LinearRegression(
                fit_intercept=trial.suggest_categorical("fit_intercept", [True, False])
            )

        if model_name == "KNN Regressor":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", KNeighborsRegressor(
                    n_neighbors=trial.suggest_int("n_neighbors", 3, 25, step=2),
                    weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
                    metric=trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
                )),
            ])

        if model_name == "Decision Tree":
            return DecisionTreeRegressor(
                max_depth=trial.suggest_int("max_depth", 2, 30),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                random_state=42,
            )

        if model_name == "Random Forest":
            return RandomForestRegressor(
                n_estimators=trial.suggest_int("n_estimators", 100, 500, step=100),
                max_depth=trial.suggest_int("max_depth", 3, 30),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                max_features=trial.suggest_categorical("max_features", [1.0, "sqrt"]),
                random_state=42,
                n_jobs=-1,
            )

        if model_name == "Gradient Boosting":
            return GradientBoostingRegressor(
                n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                max_depth=trial.suggest_int("max_depth", 2, 6),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                random_state=42,
            )

        if model_name == "SVR":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", SVR(
                    C=trial.suggest_float("C", 0.01, 100.0, log=True),
                    kernel=trial.suggest_categorical("kernel", ["linear", "rbf"]),
                    epsilon=trial.suggest_float("epsilon", 0.01, 0.5, log=True),
                )),
            ])

    raise ValueError(f"Unsupported model '{model_name}' for task '{task_type}'")


def optimize_model(
    model_name,
    X_train,
    y_train,
    task_type,
    n_trials=30,
    cv=5,
    random_state=42,
):
    """
    Optimize a model with Optuna using training data only.

    Classification maximizes weighted F1.
    Regression maximizes negative RMSE (equivalent to minimizing RMSE).
    Returns best estimator fitted on all X_train, the study, and trial results.
    """
    task_type = task_type.strip().lower()
    scoring = "f1_weighted" if task_type == "classification" else "neg_root_mean_squared_error"

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        estimator = build_model(trial, model_name, task_type)
        scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        return float(scores.mean())

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_model = build_model(
        optuna.trial.FixedTrial(study.best_trial.params),
        model_name,
        task_type,
    )
    best_model.fit(X_train, y_train)

    trials_df = study.trials_dataframe(
        attrs=("number", "value", "params", "state")
    ).sort_values("value", ascending=False, na_position="last")

    return best_model, study, trials_df
