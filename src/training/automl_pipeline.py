
import optuna
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SklearnPipeline
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
)

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold,
    KFold,
    train_test_split,
)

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


def build_preprocessor(
    numerical_features,
    categorical_features,
    encoding_method="OneHotEncoder",
    scaling_method="StandardScaler",
):
    if scaling_method == "StandardScaler":
        scaler = StandardScaler()
    elif scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
    elif scaling_method == "RobustScaler":
        scaler = RobustScaler()
    else:
        scaler = MaxAbsScaler()

    transformers = []

    if numerical_features:
        transformers.append(
            ("num", scaler, numerical_features)
        )

    if categorical_features:
        if encoding_method == "OneHotEncoder":
            encoder = OneHotEncoder(
                handle_unknown="ignore"
            )
        else:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )

        transformers.append(
            ("cat", encoder, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_estimator(trial, model_name, task_type, imbalance_method="None"):

    balanced_weight = "balanced" if imbalance_method == "Class Weights" else None

    if task_type == "Classification":

        if model_name == "Logistic Regression":
            return LogisticRegression(
                C=trial.suggest_float(
                    "C", 0.01, 10.0, log=True
                ),
                max_iter=2000,
                class_weight=balanced_weight,
            )

        if model_name == "KNN Classifier":
            return KNeighborsClassifier(
                n_neighbors=trial.suggest_int(
                    "n_neighbors", 3, 25, step=2
                ),
                weights=trial.suggest_categorical(
                    "weights", ["uniform", "distance"]
                ),
            )

        if model_name == "Decision Tree":
            return DecisionTreeClassifier(
                max_depth=trial.suggest_int(
                    "max_depth", 2, 30
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split", 2, 20
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf", 1, 10
                ),
                random_state=42,
                class_weight=balanced_weight,
            )

        if model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=trial.suggest_int(
                    "n_estimators", 100, 500, step=100
                ),
                max_depth=trial.suggest_int(
                    "max_depth", 3, 30
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split", 2, 20
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf", 1, 10
                ),
                max_features=trial.suggest_categorical(
                    "max_features", ["sqrt", "log2"]
                ),
                random_state=42,
                n_jobs=-1,
                class_weight=balanced_weight,
            )

        if model_name == "Gradient Boosting":
            return GradientBoostingClassifier(
                n_estimators=trial.suggest_int(
                    "n_estimators", 50, 300, step=50
                ),
                learning_rate=trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                max_depth=trial.suggest_int(
                    "max_depth", 2, 6
                ),
                random_state=42,
            )

        if model_name == "SVM":
            return SVC(
                C=trial.suggest_float(
                    "C", 0.01, 100.0, log=True
                ),
                kernel=trial.suggest_categorical(
                    "kernel", ["linear", "rbf"]
                ),
                probability=True,
                class_weight=balanced_weight,
            )

    elif task_type == "Regression":

        if model_name == "Linear Regression":
            return LinearRegression(
                fit_intercept=trial.suggest_categorical(
                    "fit_intercept", [True, False]
                )
            )

        if model_name == "KNN Regressor":
            return KNeighborsRegressor(
                n_neighbors=trial.suggest_int(
                    "n_neighbors", 3, 25, step=2
                ),
                weights=trial.suggest_categorical(
                    "weights", ["uniform", "distance"]
                ),
            )

        if model_name == "Decision Tree":
            return DecisionTreeRegressor(
                max_depth=trial.suggest_int(
                    "max_depth", 2, 30
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split", 2, 20
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf", 1, 10
                ),
                random_state=42,
            )

        if model_name == "Random Forest":
            return RandomForestRegressor(
                n_estimators=trial.suggest_int(
                    "n_estimators", 100, 500, step=100
                ),
                max_depth=trial.suggest_int(
                    "max_depth", 3, 30
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split", 2, 20
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf", 1, 10
                ),
                max_features=trial.suggest_categorical(
                    "max_features", [1.0, "sqrt"]
                ),
                random_state=42,
                n_jobs=-1,
            )

        if model_name == "Gradient Boosting":
            return GradientBoostingRegressor(
                n_estimators=trial.suggest_int(
                    "n_estimators", 50, 300, step=50
                ),
                learning_rate=trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                max_depth=trial.suggest_int(
                    "max_depth", 2, 6
                ),
                random_state=42,
            )

        if model_name == "SVR":
            return SVR(
                C=trial.suggest_float(
                    "C", 0.01, 100.0, log=True
                ),
                kernel=trial.suggest_categorical(
                    "kernel", ["linear", "rbf"]
                ),
                epsilon=trial.suggest_float(
                    "epsilon", 0.01, 0.5, log=True
                ),
            )

    raise ValueError(
        f"Unsupported model: {model_name} for {task_type}"
    )


def optimize_pipeline(
    model_name,
    task_type,
    X_train,
    y_train,
    numerical_features,
    categorical_features,
    encoding_method="OneHotEncoder",
    scaling_method="StandardScaler",
    n_trials=30,
    cv=5,
    random_state=42,
    imbalance_method="None",
    training_mode="Auto",
    tuning_sample_size=50000,
):

    # Auto/Quick tune on a representative sample for large datasets.
    # The selected pipeline is still fitted on ALL training rows below.
    row_count = len(X_train)
    tuning_X = X_train
    tuning_y = y_train

    if training_mode not in ("Auto", "Quick", "Full"):
        raise ValueError("training_mode must be Auto, Quick, or Full")

    use_quick = training_mode == "Quick" or (
        training_mode == "Auto" and row_count > 100000
    )

    if use_quick:
        n_trials = min(int(n_trials), 10)
        cv = min(int(cv), 3)

        if row_count > tuning_sample_size:
            indices = np.arange(row_count)
            stratify_values = y_train if task_type == "Classification" else None

            sampled_indices, _ = train_test_split(
                indices,
                train_size=tuning_sample_size,
                random_state=random_state,
                stratify=stratify_values,
            )

            if hasattr(X_train, "iloc"):
                tuning_X = X_train.iloc[sampled_indices]
                tuning_y = (
                    y_train.iloc[sampled_indices]
                    if hasattr(y_train, "iloc")
                    else np.asarray(y_train)[sampled_indices]
                )
            else:
                tuning_X = np.asarray(X_train)[sampled_indices]
                tuning_y = np.asarray(y_train)[sampled_indices]

    if task_type == "Regression" and imbalance_method != "None":
        raise ValueError("Imbalance handling is available only for classification.")

    if task_type == "Classification":
        scoring = "f1_weighted"
        splitter = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state,
        )
    else:
        scoring = "neg_root_mean_squared_error"
        splitter = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state,
        )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=random_state
        ),
    )

    def objective(trial):

        preprocessor = build_preprocessor(
            numerical_features,
            categorical_features,
            encoding_method,
            scaling_method,
        )

        estimator = build_estimator(
            trial,
            model_name,
            task_type,
            imbalance_method,
        )

        steps = [("preprocessor", preprocessor)]
        if imbalance_method == "SMOTE":
            steps.append(("sampler", SMOTE(random_state=random_state, k_neighbors=3)))
        elif imbalance_method == "Random Oversampling":
            steps.append(("sampler", RandomOverSampler(random_state=random_state)))
        elif imbalance_method == "Random Undersampling":
            steps.append(("sampler", RandomUnderSampler(random_state=random_state)))
        steps.append(("model", estimator))
        pipeline = ImbalancedPipeline(steps) if len(steps) > 2 else SklearnPipeline(steps)

        scores = cross_val_score(
            pipeline,
            tuning_X,
            tuning_y,
            cv=splitter,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        return float(scores.mean())

    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best_trial = optuna.trial.FixedTrial(
        study.best_trial.params
    )

    best_preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
        encoding_method,
        scaling_method,
    )

    best_estimator = build_estimator(
        best_trial,
        model_name,
        task_type,
        imbalance_method,
    )

    final_steps = [("preprocessor", best_preprocessor)]
    if imbalance_method == "SMOTE":
        final_steps.append(("sampler", SMOTE(random_state=random_state, k_neighbors=3)))
    elif imbalance_method == "Random Oversampling":
        final_steps.append(("sampler", RandomOverSampler(random_state=random_state)))
    elif imbalance_method == "Random Undersampling":
        final_steps.append(("sampler", RandomUnderSampler(random_state=random_state)))
    final_steps.append(("model", best_estimator))
    best_pipeline = ImbalancedPipeline(final_steps) if len(final_steps) > 2 else SklearnPipeline(final_steps)

    best_pipeline.fit(X_train, y_train)

    trials_df = study.trials_dataframe(
        attrs=("number", "value", "params", "state")
    ).sort_values(
        "value",
        ascending=False,
        na_position="last",
    )

    return best_pipeline, study, trials_df
