import hashlib
import pickle

import pandas as pd
import plotly.express as px

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st



from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (

    OneHotEncoder,

    OrdinalEncoder,

    StandardScaler,

    MinMaxScaler,

    RobustScaler,

    MaxAbsScaler,

)



from src.data.loader import load_csv

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



# EDA modules*

from src.eda.univariate import render_univariate_analysis

from src.eda.bivariate import render_bivariate_analysis

from src.eda.multivariate import render_multivariate_analysis

from src.eda.outliers import render_outlier_analysis

from src.eda.statistical import render_statistical_analysis



# Cleaning modules*

from src.cleaning.missing_values import handle_missing_values

from src.cleaning.duplicates import handle_duplicates

from src.cleaning.data_types import handle_data_types

from src.cleaning.outliers import handle_outliers



# Feature identification*

from src.preprocessing.feature_selection import identify_features
from src.training.model_trainer import train_models
from src.training.optuna_tuning import optimize_model
from src.training.automl_pipeline import optimize_pipeline
from reporting.report_generator import generate_automl_report


def rank_regression_models(results):
    """
    Rank models using CV RMSE.
    Test metrics are displayed but never used for ranking.
    """
    df = pd.DataFrame(results)

    if "CV Mean RMSE" not in df.columns:
        raise ValueError("CV Mean RMSE is missing from model results.")

    df["CV Mean RMSE"] = pd.to_numeric(
        df["CV Mean RMSE"], errors="coerce"
    )

    df = df.dropna(subset=["CV Mean RMSE"])

    df = df.sort_values(
        "CV Mean RMSE",
        ascending=True,
    ).reset_index(drop=True)

    df.insert(0, "Rank", range(1, len(df) + 1))

    return df





# ==================================================*

# PAGE CONFIGURATION*

# ==================================================*



st.set_page_config(

    page_title="ML AutoPilot",

    page_icon="🤖",

    layout="wide",

)



# ==================================================
# PROFESSIONAL RESPONSIVE UI THEME
# ==================================================

st.markdown("""
<style>

/* ===== GLOBAL LIGHT THEME ===== */
:root {
    color-scheme: light;
    --bg: #F8FAFC;
    --surface: #FFFFFF;
    --text: #0F172A;
    --muted: #475569;
    --border: #E2E8F0;
    --primary: #0D9488;
    --primary-hover: #0F766E;
}

.stApp,
[data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

html, body, [class*="css"] {
    color: var(--text);
}

.block-container {
    max-width: 1450px;
    padding: 1.5rem 2rem 3rem;
}

/* ===== HEADINGS ===== */
h1, h2, h3, h4,
[data-testid="stHeader"],
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #0F172A !important;
    font-weight: 750 !important;
}

p, span, label, li {
    color: #334155;
}

[data-testid="stMarkdownContainer"] p {
    color: #475569 !important;
}

/* ===== SIDEBAR ===== */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #0F172A !important;
}

.sidebar-brand {
    padding: 18px;
    margin-bottom: 20px;
    border-radius: 14px;
    background: linear-gradient(120deg, #0D9488, #2563EB);
    color: #FFFFFF !important;
}

.sidebar-brand * {
    color: #FFFFFF !important;
}

.sidebar-brand .brand-name {
    font-size: 20px;
    font-weight: 800;
}

.sidebar-brand .brand-sub {
    font-size: 11px;
    color: #E0F2FE !important;
}

.workflow-list {
    padding: 14px;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    background: #FFFFFF;
}

.workflow-row {
    display: flex;
    gap: 10px;
    padding: 8px 0;
    color: #334155 !important;
    font-size: 13px;
}

.workflow-row * {
    color: #334155 !important;
}

.workflow-num {
    min-width: 25px;
    color: #0D9488 !important;
    font-weight: 800;
}

/* ===== INPUTS & SELECTBOXES ===== */
input,
textarea,
[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
}

input::placeholder,
textarea::placeholder {
    color: #64748B !important;
}

[data-testid="stSelectbox"] label,
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label,
[data-testid="stMultiSelect"] label {
    color: #0F172A !important;
    font-weight: 650 !important;
}

/* ===== BUTTONS ===== */
.stButton > button,
.stDownloadButton > button {
    background: #0D9488 !important;
    color: #FFFFFF !important;
    border: 1px solid #0D9488 !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #0F766E !important;
    border-color: #0F766E !important;
    color: #FFFFFF !important;
}

/* ===== METRIC CARDS ===== */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 13px !important;
    padding: 16px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: #475569 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: #0D9488 !important;
    font-weight: 800 !important;
}

/* ===== EXPANDERS ===== */
[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span {
    color: #0F172A !important;
    font-weight: 650 !important;
}

/* ===== DATA TABLE CONTAINERS ===== */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    overflow: hidden;
}

/* ===== FILE UPLOADER ===== */
[data-testid="stFileUploader"] {
    background: #FFFFFF !important;
    border: 1px dashed #0D9488 !important;
    border-radius: 12px !important;
    padding: 14px !important;
}

[data-testid="stFileUploader"] section {
    background: #F0FDFA !important;
    border: 1px solid #CCFBF1 !important;
}

[data-testid="stFileUploader"] button {
    background: #0D9488 !important;
    color: #FFFFFF !important;
}

/* ===== ALERTS ===== */
[data-testid="stAlert"] {
    border-radius: 10px !important;
}

hr {
    border-color: #E2E8F0 !important;
}

/* ===== RESPONSIVE ===== */
@media (max-width: 900px) {
    .block-container {
        padding: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="ml-header">
  <div>
    <h1>🤖 ML AutoPilot</h1>
    <p>Automated Machine Learning · Explore data · Train models · Optimize · Predict</p>
  </div>
  <div class="ml-header-pill">YOUR ML WORKSPACE</div>
</div>
""", unsafe_allow_html=True)

# Phase 9 result-state initialization (separate from widget keys)
for _key, _default in {
    "phase9_task": "Regression",
    "phase9_trials_df": None,
    "phase9_model": None,
    "phase9_study": None,
    "phase9_test_metrics": None,
    "phase9_model_name": None,
    "phase9_feature_columns": None,
}.items():
    if _key not in st.session_state:
        st.session_state[_key] = _default



st.sidebar.markdown("""
<div class="sidebar-brand">
  <div class="brand-icon">🤖</div>
  <div class="brand-name">ML AutoPilot</div>
  <div class="brand-sub">AUTOMATE · EXPLORE · PREDICT</div>
</div>
""", unsafe_allow_html=True)
st.sidebar.markdown("### Workflow Guide")
st.sidebar.markdown("""
<div class="workflow-list">
  <div class="workflow-row"><span class="workflow-num">01</span><span>Dataset Upload & Summary</span></div>
  <div class="workflow-row"><span class="workflow-num">02</span><span>Target & Data Validation</span></div>
  <div class="workflow-row"><span class="workflow-num">03</span><span>Exploratory Data Analysis</span></div>
  <div class="workflow-row"><span class="workflow-num">04</span><span>Data Cleaning</span></div>
  <div class="workflow-row"><span class="workflow-num">05</span><span>Preprocessing & Split</span></div>
  <div class="workflow-row"><span class="workflow-num">06</span><span>Baseline Model Training</span></div>
  <div class="workflow-row"><span class="workflow-num">07</span><span>Optuna Optimization</span></div>
  <div class="workflow-row"><span class="workflow-num">08</span><span>Model Evaluation</span></div>
  <div class="workflow-row"><span class="workflow-num">09</span><span>Leakage-Safe AutoML</span></div>
  <div class="workflow-row"><span class="workflow-num">10</span><span>Model Ranking</span></div>
  <div class="workflow-row"><span class="workflow-num">11</span><span>Export & Prediction</span></div>
</div>
""", unsafe_allow_html=True)





# ==================================================*

# DATASET UPLOAD*

# ==================================================*



st.header("Dataset Upload")



uploaded_file = st.file_uploader(

    "Upload your CSV dataset",

    type=["csv"],

)



if uploaded_file is None:

    st.info("Please upload a CSV dataset to get started.")

    st.stop()





try:

    df = load_csv(uploaded_file)



    dataset_id = hashlib.md5(

        uploaded_file.getvalue()

    ).hexdigest()



    if st.session_state.get("dataset_id") != dataset_id:



        st.session_state.dataset_id = dataset_id

        st.session_state.original_df = df.copy()

        st.session_state.cleaned_df = df.copy()



# Clear old target and preprocessing results*

        st.session_state.pop("target_column", None)



        for key in [

            "X_train",

            "X_test",

            "y_train",

            "y_test",

            "X_train_raw",

            "X_test_raw",

            "preprocessor",

            "encoded_df",

            "scaled_df",

            "encoder",

            "scaler",

        ]:

            st.session_state.pop(key, None)



    original_df = st.session_state.original_df

    cleaned_df = st.session_state.cleaned_df.copy()



    st.success("Dataset uploaded successfully!")





# ==================================================*

# DATASET SUMMARY*

# ==================================================*



    st.header("Dataset Summary")



    rows, columns = df.shape



    col1, col2, col3 = st.columns(3)



    col1.metric("Total Rows", rows)

    col2.metric("Total Columns", columns)

    col3.metric(

        "Duplicate Rows",

        int(df.duplicated().sum()),

    )



    st.subheader("First 5 Records")

    st.dataframe(df.head(), width="stretch")



    st.subheader("Last 5 Records")

    st.dataframe(df.tail(), width="stretch")



    st.subheader("Column Information")



    column_info = pd.DataFrame({

        "Column": df.columns,

        "Data Type": df.dtypes.astype(str).values,

        "Missing Values": df.isnull().sum().values,

        "Unique Values": df.nunique().values,

    })



    st.dataframe(

        column_info,

        width="stretch",

        hide_index=True,

    )





# ==================================================*

# TARGET COLUMN*

# ==================================================*



    st.divider()

    st.subheader("Target Column Selection")



    target_column = st.selectbox(

        "Select the target variable",

        options=df.columns.tolist(),

        index=None,

        placeholder="Choose target column",

        key="target_column",

    )



    if target_column is not None:



        st.success(f"Selected target: {target_column}")



        st.subheader("Target Distribution")



        target_counts = df[target_column].value_counts(

            dropna=False

        )



        if df[target_column].nunique(dropna=True) <= 30:

            st.bar_chart(target_counts)

        else:

            st.info(

                "Target has more than 30 unique values. "

                "Use statistical analysis to explore it."

            )





# ==================================================*

# PHASE 3: EDA*

# ==================================================*



    st.divider()

    st.header("Phase 3: Exploratory Data Analysis")



    with st.expander("Univariate Analysis", expanded=False):

        render_univariate_analysis(df)



    with st.expander("Bivariate Analysis", expanded=False):

        if target_column is not None:

            render_bivariate_analysis(df, target_column)

        else:

            st.info("Select a target column first.")



    with st.expander("Multivariate Analysis", expanded=False):

        render_multivariate_analysis(df)



    with st.expander("Outlier Analysis", expanded=False):

        render_outlier_analysis(df)



    with st.expander("Statistical Analysis", expanded=False):

        render_statistical_analysis(df)





# ==================================================*

# PHASE 4: DATA CLEANING*

# ==================================================*



    st.divider()

    st.header("Phase 4: Data Cleaning")



    st.caption(

        "Cleaning operations work on a copy. "

        "The original dataset remains unchanged."

    )



    if st.button("Reset All Cleaning"):



        st.session_state.cleaned_df = original_df.copy()



        for key in [

            "X_train",

            "X_test",

            "y_train",

            "y_test",

            "X_train_raw",

            "X_test_raw",

            "preprocessor",

            "encoded_df",

            "scaled_df",

            "encoder",

            "scaler",

        ]:

            st.session_state.pop(key, None)



        st.success("Dataset reset to original.")



# Missing values*

    with st.expander("Missing Value Handling", expanded=False):



        cleaned_df = handle_missing_values(

            st.session_state.cleaned_df.copy()

        )



        st.session_state.cleaned_df = cleaned_df.copy()



# Duplicates*

    with st.expander("Duplicate Handling", expanded=False):



        cleaned_df = handle_duplicates(

            st.session_state.cleaned_df.copy()

        )



        st.session_state.cleaned_df = cleaned_df.copy()



# Data types*

    with st.expander("Data Type Correction", expanded=False):



        cleaned_df = handle_data_types(

            st.session_state.cleaned_df.copy()

        )



        st.session_state.cleaned_df = cleaned_df.copy()



# Outliers*

    with st.expander("Outlier Treatment", expanded=False):



        cleaned_df = handle_outliers(

            st.session_state.cleaned_df.copy()

        )



        st.session_state.cleaned_df = cleaned_df.copy()





# ==================================================*

# FINAL CLEANED DATASET*

# ==================================================*



    st.divider()

    st.header("Final Cleaned Dataset")



    cleaned_df = st.session_state.cleaned_df.copy()



    col1, col2, col3 = st.columns(3)



    col1.metric("Original Rows", len(original_df))

    col2.metric("Cleaned Rows", len(cleaned_df))

    col3.metric(

        "Remaining Missing Values",

        int(cleaned_df.isnull().sum().sum()),

    )



    st.dataframe(

        cleaned_df.head(10),

        width="stretch",

    )



    st.download_button(

        label="Download Cleaned Dataset",

        data=cleaned_df.to_csv(index=False).encode("utf-8"),

        file_name="cleaned_dataset.csv",

        mime="text/csv",

    )





# ==================================================*

# PHASE 5: DATA PREPROCESSING*

# ==================================================*



    st.divider()

    st.header("Phase 5: Data Preprocessing")



    if target_column is None:



        st.warning(

            "Select a target column before preprocessing."

        )



    else:



        feature_info = identify_features(

            cleaned_df,

            target_column,

        )



        numerical_features = feature_info["numerical"]

        categorical_features = feature_info["categorical"]



        st.subheader("Feature Identification")



        st.write("Numerical Features:", numerical_features)

        st.write("Categorical Features:", categorical_features)

        st.write("Target Column:", target_column)



        st.divider()



        st.subheader("Encoding and Scaling")



        encoding_method = st.selectbox(

            "Select Encoding Method",

            [

                "OneHotEncoder",

                "OrdinalEncoder",

            ],

        )



        scaling_method = st.selectbox(

            "Select Scaling Method",

            [

                "StandardScaler",

                "MinMaxScaler",

                "RobustScaler",

                "MaxAbsScaler",

            ],

        )



        test_size = st.slider(

            "Test Dataset Percentage",

            min_value=10,

            max_value=40,

            value=20,

            step=5,

        )



        st.caption(

            "The dataset is split before preprocessing. "

            "Encoders and scalers are fitted only on training data."

        )



        if st.button("Run Preprocessing Pipeline"):



            try:



# Separate features and target*

                X = cleaned_df.drop(

                    columns=[target_column]

                )



                y = cleaned_df[target_column]



                if y.isnull().any():

                    raise ValueError(

                        "Target column contains missing values. "

                        "Clean the target before training."

                    )



                if X.empty:

                    raise ValueError(

                        "No input features available."

                    )



# Split before preprocessing to prevent leakage*

                X_train, X_test, y_train, y_test = train_test_split(

                    X,

                    y,

                    test_size=test_size / 100,

                    random_state=42,

                )



                transformers = []



# Numerical scaling*

                if numerical_features:



                    if scaling_method == "StandardScaler":

                        scaler = StandardScaler()



                    elif scaling_method == "MinMaxScaler":

                        scaler = MinMaxScaler()



                    elif scaling_method == "RobustScaler":

                        scaler = RobustScaler()



                    else:

                        scaler = MaxAbsScaler()



                    transformers.append(

                        (

                            "num",

                            scaler,

                            numerical_features,

                        )

                    )



# Categorical encoding*

                if categorical_features:



                    if encoding_method == "OneHotEncoder":



                        encoder = OneHotEncoder(

                            handle_unknown="ignore",

                        )



                    else:



                        encoder = OrdinalEncoder(

                            handle_unknown="use_encoded_value",

                            unknown_value=-1,

                        )



                    transformers.append(

                        (

                            "cat",

                            encoder,

                            categorical_features,

                        )

                    )



                if not transformers:

                    raise ValueError(

                        "No numerical or categorical features found."

                    )



                preprocessor = ColumnTransformer(

                    transformers=transformers,

                    remainder="drop",

                )



# Fit only on training data*

                X_train_processed = preprocessor.fit_transform(

                    X_train

                )



# Transform test data without refitting*

                X_test_processed = preprocessor.transform(

                    X_test

                )



# Save results*

                st.session_state.X_train = X_train_processed

                st.session_state.X_test = X_test_processed

                st.session_state.y_train = y_train

                st.session_state.y_test = y_test

                st.session_state.X_train_raw = X_train

                st.session_state.X_test_raw = X_test

                st.session_state.preprocessor = preprocessor



                st.success(

                    "Preprocessing Pipeline Completed!"

                )



                col1, col2 = st.columns(2)



                col1.metric(

                    "Training Rows",

                    X_train_processed.shape[0],

                )



                col2.metric(

                    "Testing Rows",

                    X_test_processed.shape[0],

                )

            except Exception as e:
                st.error(f"Preprocessing failed: {e}")

    # ==================================================
    # PHASE 6: MODEL TRAINING & COMPARISON
    # ==================================================

    st.divider()
    st.header("Phase 6: Model Training & Comparison")

    st.write(
        "Train individual models, compare selected algorithms, "
        "or train all available models to identify the best performer."
    )

    task_type = st.selectbox(
        "Select Machine Learning Task",
        ["Classification", "Regression"],
        key="phase6_task_type",
    )

    if task_type == "Classification":
        st.info(
            "Classification predicts categories or classes, "
            "such as churn or disease labels."
        )

        model_options = [
            "Logistic Regression",
            "KNN Classifier",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "SVM",
        ]

    else:
        st.info(
            "Regression predicts continuous numeric values, "
            "such as prices or scores."
        )

        model_options = [
            "Linear Regression",
            "KNN Regressor",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "SVR",
        ]

    # ----------------------------------------------
    # TRAINING MODE SELECTION
    # ----------------------------------------------

    training_mode = st.selectbox(
        "Training Mode",
        [
            "Single Model",
            "Multiple Models",
            "Train All Models",
        ],
        key="phase6_training_mode",
    )

    if training_mode == "Single Model":

        selected_models = [
            st.selectbox(
                "Select Model",
                model_options,
                key="phase6_single_model",
            )
        ]

    elif training_mode == "Multiple Models":

        selected_models = st.multiselect(
            "Select Models to Compare",
            model_options,
            default=model_options[:3],
            key="phase6_multiple_models",
        )

    else:

        selected_models = model_options

        st.info(
            f"All {len(model_options)} available models "
            "will be trained."
        )

    st.caption(
        "Single Model trains one algorithm. Multiple Models trains "
        "your selected algorithms. Train All Models compares every "
        "available algorithm."
    )

    # ----------------------------------------------
    # CHECK PREPROCESSING DATA
    # ----------------------------------------------

    if all(
        key in st.session_state
        for key in ["X_train", "X_test", "y_train", "y_test"]
    ):

        X_train = st.session_state.X_train
        X_test = st.session_state.X_test
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test

        st.subheader("Training Data Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Training Rows", X_train.shape[0])
        c2.metric("Testing Rows", X_test.shape[0])
        c3.metric("Features", X_train.shape[1])

        # ------------------------------------------
        # TRAIN MODELS
        # ------------------------------------------

        if st.button(
            "Train Models",
            type="primary",
            key="phase6_train_button",
        ):

            if not selected_models:

                st.warning(
                    "Select at least one model before training."
                )

            else:

                try:

                    with st.spinner(
                        f"Training {len(selected_models)} model(s)..."
                    ):

                        results_df, trained_models = train_models(
                            X_train,
                            X_test,
                            y_train,
                            y_test,
                            task_type=task_type,
                            training_mode=training_mode,
                            selected_models=selected_models,
                        )

                    if "Error" in results_df.columns:

                        valid_results = results_df[
                            results_df["Error"].isna()
                        ]

                    else:

                        valid_results = results_df.copy()

                    if valid_results.empty or not trained_models:

                        st.session_state.phase6_results = None
                        st.session_state.phase6_models = None
                        st.session_state.phase6_best_model = None

                        st.error(
                            "All selected models failed. "
                            "Check the Error column in the results."
                        )

                    else:

                        # Select best model based on task
                        if task_type == "Classification":

                            best_row = valid_results.sort_values(
                                "F1 Score",
                                ascending=False,
                            ).iloc[0]

                            best_metric = "F1 Score"

                        else:

                            best_row = valid_results.sort_values(
                                "RMSE",
                                ascending=True,
                            ).iloc[0]

                            best_metric = "RMSE"

                        best_model_name = best_row["Model"]

                        # Save results for later phases
                        st.session_state.phase6_results = results_df

                        st.session_state.phase6_models = trained_models

                        st.session_state.phase6_best_model_name = (
                            best_model_name
                        )

                        st.session_state.phase6_best_model = (
                            trained_models[best_model_name]
                        )

                        st.session_state.phase6_task = task_type

                        st.session_state.phase6_best_metric = best_metric

                        st.session_state.phase6_training_mode_result = (
                            training_mode
                        )

                        st.session_state.phase6_selected_models_result = (
                            selected_models
                        )

                        st.success(
                            f"Training completed successfully! "
                            f"{len(trained_models)} model(s) trained."
                        )

                except Exception as e:

                    st.error(f"Model training failed: {e}")

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        if st.session_state.get("phase6_results") is not None:

            results_df = st.session_state.phase6_results

            if "Error" in results_df.columns:

                valid_results = results_df[
                    results_df["Error"].isna()
                ]

            else:

                valid_results = results_df.copy()

            st.subheader("Model Performance Comparison")

            st.caption(
                "Training Mode: "
                f"{st.session_state.get('phase6_training_mode_result', 'Unknown')}"
            )

            st.dataframe(
                results_df,
                width="stretch",
                hide_index=True,
            )

            st.subheader("Cross-Validation Stability")

            cv_columns = (
                ["Model", "CV Mean F1", "CV Std F1"]
                if st.session_state.phase6_task == "Classification"
                else ["Model", "CV Mean RMSE", "CV Std RMSE"]
            )

            available_columns = [
                col for col in cv_columns
                if col in results_df.columns
            ]

            st.dataframe(
                results_df[available_columns],
                width="stretch",
                hide_index=True,
            )

            # ------------------------------------------
            # BEST MODEL
            # ------------------------------------------

            best_model_name = (
                st.session_state.phase6_best_model_name
            )

            st.subheader("Best Performing Model")

            st.success(
                f"Best Model: {best_model_name} | "
                f"Selection Metric: "
                f"{st.session_state.phase6_best_metric}"
            )

            # ------------------------------------------
            # MODEL COMPARISON CHART
            # ------------------------------------------

            st.subheader("Model Performance Visualization")

            if st.session_state.phase6_task == "Classification":

                chart_metric = st.selectbox(
                    "Comparison Metric",
                    [
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1 Score",
                    ],
                    key="phase6_classification_chart_metric",
                )

            else:

                chart_metric = st.selectbox(
                    "Comparison Metric",
                    [
                        "R2 Score",
                        "MAE",
                        "RMSE",
                    ],
                    key="phase6_regression_chart_metric",
                )

            if not valid_results.empty and chart_metric in valid_results.columns:

                fig = px.bar(
                    valid_results,
                    x="Model",
                    y=chart_metric,
                    color="Model",
                    title=f"Model Comparison - {chart_metric}",
                    text_auto=".3f",
                )

                fig.update_layout(
                    xaxis_title="Model",
                    yaxis_title=chart_metric,
                    showlegend=False,
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )

            # ------------------------------------------
            # EXPORT BEST MODEL
            # ------------------------------------------

            st.subheader("Export Best Model")

            model_bytes = pickle.dumps(
                st.session_state.phase6_best_model
            )

            st.download_button(
                "Download Best Model (.pkl)",
                data=model_bytes,
                file_name=(
                    f"{best_model_name.replace(' ', '_')}.pkl"
                ),
                mime="application/octet-stream",
                key="phase6_download_model",
            )

            st.warning(
                "This download contains the trained estimator only. "
                "Keep the fitted preprocessing object separately "
                "to transform future inputs correctly."
            )

    else:

        st.warning(
            "Complete Phase 5 preprocessing first. "
            "Training and testing data are required."
        )

    # ==================================================
    # PHASE 7: OPTUNA HYPERPARAMETER OPTIMIZATION
    # ==================================================
    st.divider()
    st.header("Phase 7: Hyperparameter Optimization")
    st.write("Optimize one model using Optuna's adaptive search and cross-validation.")

    if all(key in st.session_state for key in ["X_train", "X_test", "y_train", "y_test"]):
        X_train = st.session_state.X_train
        X_test = st.session_state.X_test
        y_train = st.session_state.y_train
        y_test = st.session_state.y_test

        phase7_model_options = (
            ["Logistic Regression", "KNN Classifier", "Decision Tree",
             "Random Forest", "Gradient Boosting", "SVM"]
            if task_type == "Classification"
            else ["Linear Regression", "KNN Regressor", "Decision Tree",
                  "Random Forest", "Gradient Boosting", "SVR"]
        )

        tune_model_name = st.selectbox(
            "Choose model to optimize",
            phase7_model_options,
            key="phase7_model_name",
        )
        cv_folds = st.selectbox(
            "Cross-validation folds",
            [3, 5, 10],
            index=1,
            key="phase7_cv_folds",
        )
        n_trials = st.slider(
            "Optuna trials",
            min_value=10,
            max_value=100,
            value=30,
            step=10,
            key="phase7_n_trials",
        )
        st.caption(
            "Optuna optimizes weighted F1 for classification and RMSE for regression. "
            "It uses only training data during cross-validation."
        )

        if st.button("Run Optuna Optimization", type="primary", key="phase7_optimize_button"):
            try:
                with st.spinner(f"Optimizing {tune_model_name} across {n_trials} trials..."):
                    tuned_model, study, trials_df = optimize_model(
                        model_name=tune_model_name,
                        X_train=X_train,
                        y_train=y_train,
                        task_type=task_type,
                        n_trials=n_trials,
                        cv=cv_folds,
                    )

                test_predictions = tuned_model.predict(X_test)

                if task_type == "Classification":
                    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                    test_metrics = {
                        "Accuracy": accuracy_score(y_test, test_predictions),
                        "Precision": precision_score(y_test, test_predictions, average="weighted", zero_division=0),
                        "Recall": recall_score(y_test, test_predictions, average="weighted", zero_division=0),
                        "F1 Score": f1_score(y_test, test_predictions, average="weighted", zero_division=0),
                    }
                else:
                    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
                    import numpy as np
                    test_metrics = {
                        "R2 Score": r2_score(y_test, test_predictions),
                        "MAE": mean_absolute_error(y_test, test_predictions),
                        "RMSE": float(np.sqrt(mean_squared_error(y_test, test_predictions))),
                    }

                st.session_state.phase7_model = tuned_model
                st.session_state.phase7_result_model_name = tune_model_name
                st.session_state.phase7_task = task_type
                st.session_state.phase7_study = study
                st.session_state.phase7_trials_df = trials_df
                st.session_state.phase7_test_metrics = test_metrics
                st.session_state.phase7_cv_score = study.best_value
                st.success("Optuna optimization completed!")

            except Exception as e:
                st.error(f"Optuna optimization failed: {e}")

        if st.session_state.get("phase7_study") is not None:
            study = st.session_state.phase7_study
            trials_df = st.session_state.phase7_trials_df

            st.subheader("Best Hyperparameters")
            st.json(study.best_trial.params)

            cv_label = "Weighted F1 CV Score" if task_type == "Classification" else "Negative RMSE CV Score"
            st.metric(cv_label, f"{study.best_value:.4f}")
            if task_type == "Regression":
                st.caption(f"Approximate CV RMSE: {-study.best_value:.4f}")

            st.subheader("Optimization Trial Results")
            # Fix mixed parameter types for Streamlit / PyArrow
            trials_df = trials_df.copy()

            for col in trials_df.columns:
                if col.startswith("params_"):
                    trials_df[col] = trials_df[col].astype(str)

            st.dataframe(
                trials_df,
                width="stretch",
                hide_index=True,
            )

            completed_trials = trials_df.dropna(subset=["value"])
            if not completed_trials.empty:
                fig_optuna = px.line(
                    completed_trials.sort_values("number"),
                    x="number",
                    y="value",
                    markers=True,
                    title="Optuna Optimization History",
                )
                fig_optuna.update_layout(
                    xaxis_title="Trial",
                    yaxis_title="CV Score (higher is better)",
                )
                st.plotly_chart(fig_optuna, width="stretch")

            st.subheader("Final Test Set Evaluation")
            st.caption("This evaluation uses the held-out test set after tuning is complete.")
            st.dataframe(
                pd.DataFrame([st.session_state.phase7_test_metrics]),
                width="stretch",
                hide_index=True,
            )

            export_bundle = {
                "model": st.session_state.phase7_model,
                "preprocessor": st.session_state.preprocessor,
                "model_name": st.session_state.phase7_result_model_name,
                "task_type": st.session_state.phase7_task,
                "feature_columns": list(st.session_state.X_train_raw.columns),
            }
            st.download_button(
                "Download Tuned Model + Preprocessor (.pkl)",
                data=pickle.dumps(export_bundle),
                file_name=f"{st.session_state.phase7_result_model_name.replace(' ', '_')}_tuned_pipeline_bundle.pkl",
                mime="application/octet-stream",
                key="phase7_download_model",
            )
            st.info(
                "The download contains the fitted model and preprocessing object. "
                "For raw input data, call preprocessor.transform(input_df) before model.predict()."
            )
    else:
        st.warning("Complete Phase 5 preprocessing first. The training and testing data are required.")

    # ==================================================
    # PHASE 8: MODEL EVALUATION & OPTIMIZATION REPORT
    # ==================================================

    st.divider()
    st.header("Phase 8: Model Evaluation & Optimization Report")

    st.write(
        "Detailed evaluation of the optimized model using the held-out test dataset."
    )

    if (
        st.session_state.get("phase7_model") is not None
        and st.session_state.get("phase7_test_metrics") is not None
        and st.session_state.get("X_test") is not None
        and st.session_state.get("y_test") is not None
    ):

        import numpy as np
        import pandas as pd
        import plotly.express as px
        import plotly.graph_objects as go

        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            confusion_matrix,
            classification_report,
            r2_score,
            mean_absolute_error,
            mean_squared_error,
            roc_auc_score,
        )

        # ----------------------------------------------
        # LOAD OPTIMIZED MODEL
        # ----------------------------------------------

        optimized_model = st.session_state.phase7_model

        optimized_model_name = st.session_state.get(
            "phase7_result_model_name",
            st.session_state.get("phase7_model_name", "Optimized Model")
        )

        optimized_task = st.session_state.phase7_task
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test

        # Generate predictions on held-out test set
        y_pred = optimized_model.predict(X_test)

        y_true = np.asarray(y_test)
        y_pred = np.asarray(y_pred)

        st.subheader("Optimized Model")

        st.success(
            f"Model: {optimized_model_name} | Task: {optimized_task}"
        )

        # ----------------------------------------------
        # CLASSIFICATION EVALUATION
        # ----------------------------------------------

        if optimized_task == "Classification":

            st.subheader("Classification Performance Metrics")

            accuracy = accuracy_score(y_true, y_pred)

            precision = precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )

            recall = recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0
            )

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Accuracy", f"{accuracy:.4f}")
            col2.metric("Precision", f"{precision:.4f}")
            col3.metric("Recall", f"{recall:.4f}")
            col4.metric("Weighted F1", f"{f1:.4f}")

            # ------------------------------------------
            # CONFUSION MATRIX
            # ------------------------------------------

            st.subheader("Confusion Matrix")

            labels = np.unique(np.concatenate([y_true, y_pred]))

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=labels
            )

            cm_fig = px.imshow(
                cm,
                x=[str(label) for label in labels],
                y=[str(label) for label in labels],
                text_auto=True,
                color_continuous_scale="Blues",
                labels={
                    "x": "Predicted Label",
                    "y": "Actual Label",
                    "color": "Count"
                },
                title="Confusion Matrix"
            )

            st.plotly_chart(cm_fig, width="stretch")

            # ------------------------------------------
            # CLASSIFICATION REPORT
            # ------------------------------------------

            st.subheader("Classification Report")

            report_dict = classification_report(
                y_true,
                y_pred,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report_dict).transpose()

            st.dataframe(
                report_df.round(4),
                width="stretch"
            )

            # ------------------------------------------
            # ROC-AUC
            # ------------------------------------------

            st.subheader("ROC-AUC Evaluation")

            if hasattr(optimized_model, "predict_proba"):

                try:

                    y_probability = optimized_model.predict_proba(X_test)

                    if len(labels) == 2:

                        positive_class = labels[1]

                        positive_index = list(
                            optimized_model.classes_
                        ).index(positive_class)

                        auc = roc_auc_score(
                            y_true,
                            y_probability[:, positive_index]
                        )

                        st.metric(
                            "ROC-AUC",
                            f"{auc:.4f}"
                        )

                        st.caption(
                            f"Positive class: {positive_class}"
                        )

                    else:

                        auc = roc_auc_score(
                            y_true,
                            y_probability,
                            multi_class="ovr",
                            average="weighted"
                        )

                        st.metric(
                            "Weighted ROC-AUC",
                            f"{auc:.4f}"
                        )

                except Exception as e:

                    st.info(
                        f"ROC-AUC could not be calculated: {e}"
                    )

            else:

                st.info(
                    "ROC-AUC requires a model that supports predict_proba()."
                )

            # ------------------------------------------
            # CLASSIFICATION REPORT DOWNLOAD
            # ------------------------------------------

            classification_metrics = {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "Weighted F1": f1
            }

            classification_metrics_df = pd.DataFrame(
                [classification_metrics]
            )

            st.download_button(
                "Download Classification Metrics CSV",
                data=classification_metrics_df.to_csv(index=False),
                file_name="classification_metrics.csv",
                mime="text/csv",
                key="phase8_classification_metrics_download"
            )

        # ----------------------------------------------
        # REGRESSION EVALUATION
        # ----------------------------------------------

        else:

            st.subheader("Regression Performance Metrics")

            r2 = r2_score(y_true, y_pred)

            mae = mean_absolute_error(
                y_true,
                y_pred
            )

            rmse = float(
                np.sqrt(
                    mean_squared_error(y_true, y_pred)
                )
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("R2 Score", f"{r2:.4f}")
            col2.metric("MAE", f"{mae:.4f}")
            col3.metric("RMSE", f"{rmse:.4f}")

            # ------------------------------------------
            # ACTUAL VS PREDICTED
            # ------------------------------------------

            st.subheader("Actual vs Predicted Values")

            actual_predicted_df = pd.DataFrame({
                "Actual": y_true,
                "Predicted": y_pred
            })

            fig_actual = px.scatter(
                actual_predicted_df,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted",
                opacity=0.7
            )

            min_value = min(
                actual_predicted_df["Actual"].min(),
                actual_predicted_df["Predicted"].min()
            )

            max_value = max(
                actual_predicted_df["Actual"].max(),
                actual_predicted_df["Predicted"].max()
            )

            fig_actual.add_trace(
                go.Scatter(
                    x=[min_value, max_value],
                    y=[min_value, max_value],
                    mode="lines",
                    name="Perfect Prediction",
                    line=dict(
                        dash="dash",
                        color="red"
                    )
                )
            )

            st.plotly_chart(
                fig_actual,
                width="stretch"
            )

            # ------------------------------------------
            # RESIDUAL ANALYSIS
            # ------------------------------------------

            st.subheader("Residual Analysis")

            residuals = y_true - y_pred

            residual_df = pd.DataFrame({
                "Predicted": y_pred,
                "Residual": residuals
            })

            residual_fig = px.scatter(
                residual_df,
                x="Predicted",
                y="Residual",
                title="Residuals vs Predicted Values",
                opacity=0.7
            )

            residual_fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="red"
            )

            st.plotly_chart(
                residual_fig,
                width="stretch"
            )

            # ------------------------------------------
            # RESIDUAL DISTRIBUTION
            # ------------------------------------------

            st.subheader("Residual Distribution")

            residual_hist = px.histogram(
                residual_df,
                x="Residual",
                nbins=30,
                title="Distribution of Prediction Errors"
            )

            st.plotly_chart(
                residual_hist,
                width="stretch"
            )

            # ------------------------------------------
            # REGRESSION METRICS DOWNLOAD
            # ------------------------------------------

            regression_metrics = {
                "R2 Score": r2,
                "MAE": mae,
                "RMSE": rmse
            }

            regression_metrics_df = pd.DataFrame(
                [regression_metrics]
            )

            st.download_button(
                "Download Regression Metrics CSV",
                data=regression_metrics_df.to_csv(index=False),
                file_name="regression_metrics.csv",
                mime="text/csv",
                key="phase8_regression_metrics_download"
            )

        # ----------------------------------------------
        # PREDICTION RESULTS DOWNLOAD
        # ----------------------------------------------

        st.divider()

        st.subheader("Download Test Predictions")

        predictions_df = pd.DataFrame({
            "Actual": y_true,
            "Predicted": y_pred
        })

        if optimized_task == "Regression":

            predictions_df["Residual"] = (
                y_true - y_pred
            )

        else:

            predictions_df["Correct Prediction"] = (
                y_true == y_pred
            )

        st.dataframe(
            predictions_df.head(20),
            width="stretch"
        )

        st.download_button(
            "Download Test Predictions CSV",
            data=predictions_df.to_csv(index=False),
            file_name="model_test_predictions.csv",
            mime="text/csv",
            key="phase8_predictions_download"
        )

    else:

        st.warning(
            "Run Phase 7 Optuna Optimization first to evaluate the optimized model."
        )

    # ==================================================
    # PHASE 9: LEAKAGE-SAFE AUTOML PIPELINE
    # ==================================================
    st.divider()
    st.header("Phase 9: Leakage-Safe AutoML Pipeline")
    st.write(
        "Optimize models using raw training data. Each CV fold fits its own "
        "preprocessing, and the held-out test set is reserved for final evaluation."
    )

    if all(
        key in st.session_state
        for key in ["X_train_raw", "X_test_raw", "y_train", "y_test", "cleaned_df", "target_column"]
    ):
        X_train_raw = st.session_state.X_train_raw
        X_test_raw = st.session_state.X_test_raw
        y_train_raw = st.session_state.y_train
        y_test_raw = st.session_state.y_test
        selected_target = st.session_state.target_column

        feature_info9 = identify_features(
            st.session_state.cleaned_df,
            selected_target,
        )
        numerical_features9 = feature_info9.get("numerical", [])
        categorical_features9 = feature_info9.get("categorical", [])

        st.subheader("Feature Identification")
        st.write("Selected Target", selected_target)
        st.write("Numerical Features", numerical_features9)
        st.write("Categorical Features", categorical_features9)
        st.write("Datetime Features", feature_info9.get("datetime", []))

        phase9_task_type = st.selectbox(
            "AutoML Task",
            ["Classification", "Regression"],
            index=1,
            key="phase9_task_type_widget",
        )

        if phase9_task_type == "Classification":
            phase9_imbalance_method = st.selectbox(
                "Imbalanced Data Handling",
                ["None", "Class Weights", "SMOTE", "Random Oversampling", "Random Undersampling"],
                help=("Balancing is applied only inside each training CV fold. "
                      "Class weights are supported for Logistic Regression, Decision Tree, Random Forest, and SVM."),
                key="phase9_imbalance_method_widget",
            )
            st.caption("Choose None if your class distribution is reasonably balanced. SMOTE requires enough minority samples in each CV training fold.")
        else:
            phase9_imbalance_method = "None"
            st.info("Imbalance handling applies to classification only; regression is unaffected.")

        phase9_model_options = (
            ["Logistic Regression", "KNN Classifier", "Decision Tree", "Random Forest", "Gradient Boosting", "SVM"]
            if phase9_task_type == "Classification"
            else ["Linear Regression", "KNN Regressor", "Decision Tree", "Random Forest", "Gradient Boosting", "SVR"]
        )

        phase9_model_name = st.selectbox(
            "Choose AutoML Model",
            phase9_model_options,
            key="phase9_model_name_widget",
        )
        phase9_encoding = st.selectbox(
            "AutoML Encoding",
            ["OneHotEncoder", "OrdinalEncoder"],
            key="phase9_encoding_widget",
        )
        phase9_scaling = st.selectbox(
            "AutoML Scaling",
            ["StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"],
            key="phase9_scaling_widget",
        )
        phase9_cv_folds = st.selectbox(
            "AutoML CV Folds",
            [3, 5, 10],
            index=1,
            key="phase9_cv_folds_widget",
        )
        phase9_n_trials = st.slider(
            "AutoML Optuna Trials",
            min_value=10,
            max_value=100,
            value=20,
            step=10,
            key="phase9_trials",
        )

        st.caption(
            "Preprocessing is fitted inside each CV fold. The held-out test set is "
            "used only after tuning for final evaluation."
        )

        if st.button("Run Leakage-Safe AutoML", type="primary", key="phase9_run_button"):
            try:
                with st.spinner(
                    f"Tuning {phase9_model_name} with {phase9_n_trials} Optuna trials..."
                ):
                    automl_pipeline, automl_study, automl_trials_df = optimize_pipeline(
                        X_train=X_train_raw,
                        y_train=y_train_raw,
                        numerical_features=numerical_features9,
                        categorical_features=categorical_features9,
                        model_name=phase9_model_name,
                        task_type=phase9_task_type,
                        encoding_method=phase9_encoding,
                        scaling_method=phase9_scaling,
                        n_trials=phase9_n_trials,
                        cv=phase9_cv_folds,
                        imbalance_method=phase9_imbalance_method,
                    )

                phase9_predictions = automl_pipeline.predict(X_test_raw)

                if phase9_task_type == "Classification":
                    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
                    phase9_metrics = {
                        "Accuracy": accuracy_score(y_test_raw, phase9_predictions),
                        "Precision": precision_score(y_test_raw, phase9_predictions, average="weighted", zero_division=0),
                        "Recall": recall_score(y_test_raw, phase9_predictions, average="weighted", zero_division=0),
                        "F1 Score": f1_score(y_test_raw, phase9_predictions, average="weighted", zero_division=0),
                    }
                else:
                    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
                    import numpy as np
                    phase9_metrics = {
                        "R2 Score": r2_score(y_test_raw, phase9_predictions),
                        "MAE": mean_absolute_error(y_test_raw, phase9_predictions),
                        "RMSE": float(np.sqrt(mean_squared_error(y_test_raw, phase9_predictions))),
                    }

                # Save results under non-widget keys to avoid Streamlit key collisions.
                st.session_state["phase9_model"] = automl_pipeline
                st.session_state["phase9_study"] = automl_study
                st.session_state["phase9_trials_df"] = automl_trials_df
                st.session_state["phase9_test_metrics"] = phase9_metrics
                st.session_state["phase9_model_name"] = phase9_model_name
                st.session_state["phase9_task"] = phase9_task_type
                st.session_state["phase9_imbalance_method"] = phase9_imbalance_method
                st.session_state["phase9_feature_columns"] = list(X_train_raw.columns)
                st.success("Leakage-safe AutoML completed!")

            except Exception as e:
                st.error(f"AutoML failed: {e}")

        if st.session_state.get("phase9_study") is not None:
            st.subheader("Best Hyperparameters")
            st.json(st.session_state.phase9_study.best_trial.params)

            if st.session_state.phase9_task == "Classification":
                st.metric("Best CV Weighted F1", f"{st.session_state.phase9_study.best_value:.4f}")
            else:
                st.metric("Best CV RMSE", f"{-st.session_state.phase9_study.best_value:.4f}")

            st.subheader("Optuna Trial Results")
            trials_df = st.session_state["phase9_trials_df"].copy()

            for col in trials_df.columns:
                if col.startswith("params_"):
                    trials_df[col] = trials_df[col].astype(str)

            st.dataframe(
                trials_df,
                width="stretch",
                hide_index=True,
            )

            if st.session_state.get("phase9_task") == "Classification":
                st.info(f"Imbalance strategy used: {st.session_state.get('phase9_imbalance_method', 'None')}")

            st.subheader("Held-Out Test Evaluation")
            st.dataframe(
                pd.DataFrame([st.session_state.phase9_test_metrics]),
                width="stretch",
                hide_index=True,
            )

            automl_bundle = {
                "pipeline": st.session_state.phase9_model,
                "model_name": st.session_state.phase9_model_name,
                "task_type": st.session_state.phase9_task,
                "feature_columns": st.session_state.phase9_feature_columns,
            }
            st.download_button(
                "Download AutoML Pipeline (.pkl)",
                data=pickle.dumps(automl_bundle),
                file_name="automl_pipeline_bundle.pkl",
                mime="application/octet-stream",
                key="phase9_download_pipeline",
            )
            st.info(
                "This bundle includes preprocessing and the trained estimator. "
                "Use pipeline.predict(raw_input_dataframe) on new raw rows."
            )

            # FEATURE IMPORTANCE
            st.subheader("Feature Importance")

            try:
                from sklearn.inspection import permutation_importance

                pi_scoring = (
                    "f1_weighted"
                    if st.session_state.phase9_task == "Classification"
                    else "neg_root_mean_squared_error"
                )

                importance = permutation_importance(
                    st.session_state.phase9_model,
                    X_test_raw,
                    y_test_raw,
                    scoring=pi_scoring,
                    n_repeats=5,
                    random_state=42,
                )

                importance_df = pd.DataFrame({
                    "Feature": X_test_raw.columns,
                    "Importance": importance.importances_mean,
                    "Std": importance.importances_std,
                }).sort_values(
                    by="Importance",
                    ascending=False,
                )

                st.bar_chart(
                    importance_df.set_index("Feature")["Importance"].head(15)
                )

                st.dataframe(
                    importance_df,
                    width="stretch",
                    hide_index=True,
                )

            except Exception as e:
                st.warning(f"Feature importance unavailable: {e}")
    else:
        st.warning("Complete Phase 5 preprocessing first. Raw train/test data are required for Phase 9.")

    # ==================================================
    # PHASE 10: AUTOMATIC MODEL SELECTION & RANKING
    # ==================================================

    st.divider()
    st.header("Phase 10: Automatic Model Selection & Ranking")

    st.write(
        "Models are ranked using cross-validation performance. "
        "Held-out test metrics remain reserved for final evaluation."
    )

    if (
        st.session_state.get("phase6_results") is not None
        and st.session_state.get("phase9_study") is not None
    ):

        baseline_results = st.session_state.phase6_results.copy()

        phase6_task = st.session_state.phase6_task
        phase9_task = st.session_state.phase9_task

        if phase6_task != phase9_task:
            st.warning(
                "Phase 6 and Phase 9 use different tasks. "
                "Train both using the same task before comparing."
            )

        else:

            if phase6_task == "Classification":

                metric = "CV Mean F1"
                ascending = False
                automl_score = st.session_state.phase9_study.best_value

            else:

                metric = "CV Mean RMSE"
                ascending = True
                automl_score = -st.session_state.phase9_study.best_value

            if metric in baseline_results.columns:

                model_results = baseline_results.dropna(
                    subset=[metric]
                ).copy()

                model_results["Model Type"] = "Baseline"

                automl_row = {
                    "Model": "Leakage-Safe AutoML",
                    metric: automl_score,
                    "Model Type": "AutoML",
                }
                phase9_test_metrics = st.session_state.get("phase9_test_metrics") or {}
                for k, v in phase9_test_metrics.items():
                    if k not in automl_row:
                        automl_row[k] = v

                combined_results = pd.concat(
                    [
                        model_results,
                        pd.DataFrame([automl_row]),
                    ],
                    ignore_index=True,
                )

                if phase6_task == "Regression":
                    ranking_df = rank_regression_models(combined_results)
                else:
                    ranking_df = combined_results.sort_values(
                        by=metric,
                        ascending=ascending,
                    ).reset_index(drop=True)

                    ranking_df.insert(
                        0,
                        "Rank",
                        range(1, len(ranking_df) + 1),
                    )

                display_columns = (
                    [
                        "Rank",
                        "Model",
                        "Model Type",
                        "CV Mean F1",
                        "CV Std F1",
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1 Score",
                    ]
                    if phase6_task == "Classification"
                    else [
                        "Rank",
                        "Model",
                        "Model Type",
                        "CV Mean RMSE",
                        "CV Std RMSE",
                        "R2 Score",
                        "MAE",
                        "RMSE",
                    ]
                )
                available_columns = [
                    col for col in display_columns
                    if col in ranking_df.columns
                ]
                ranking_df = ranking_df[available_columns]

                st.subheader("Final Model Ranking")
                st.session_state["phase10_results"] = ranking_df

                st.dataframe(
                    ranking_df,
                    width="stretch",
                    hide_index=True,
                )

                if not ranking_df.empty:

                    best_model = ranking_df.iloc[0]["Model"]
                    best_score = ranking_df.iloc[0][metric]

                    st.success(f"Top Ranked Model: {best_model}")

                    st.metric(
                        f"Best {metric}",
                        f"{best_score:.4f}",
                    )

                    st.download_button(
                        "Download Model Ranking CSV",
                        data=ranking_df.to_csv(index=False),
                        file_name="model_ranking.csv",
                        mime="text/csv",
                        key="phase10_ranking_download",
                    )

            else:
                st.warning(
                    f"Missing {metric}. Run the updated Phase 6 training first."
                )

    else:
        st.info(
            "Run Phase 6 and Phase 9 first to generate model rankings."
        )

    # ==================================================
    # PHASE 11: SAVE AUTOML PIPELINE & PREDICTION
    # ==================================================

    st.divider()
    st.header("Phase 11: Save Best AutoML Pipeline & Predict")

    if st.session_state.get("phase9_model") is not None:

        pipeline = st.session_state["phase9_model"]
        model_name = st.session_state["phase9_model_name"]
        task = st.session_state["phase9_task"]
        features = st.session_state["phase9_feature_columns"]

        st.success(f"Selected AutoML Model: {model_name}")

        bundle = {
            "pipeline": pipeline,
            "model_name": model_name,
            "task": task,
            "feature_columns": features,
        }

        st.download_button(
            "Download Trained AutoML Pipeline",
            data=pickle.dumps(bundle),
            file_name="ml_autopilot_pipeline.pkl",
            mime="application/octet-stream",
            key="phase11_model_download",
        )

        st.subheader("Prediction on New Dataset")

        uploaded_csv = st.file_uploader(
            "Upload CSV for prediction",
            type=["csv"],
            key="phase11_upload",
        )

        if uploaded_csv is not None:

            new_data = pd.read_csv(uploaded_csv)

            missing = [
                col for col in features
                if col not in new_data.columns
            ]

            if missing:
                st.error(f"Missing required features: {missing}")

            else:
                input_data = new_data[features]

                predictions = pipeline.predict(input_data)

                result_df = new_data.copy()
                result_df["Prediction"] = predictions

                st.dataframe(
                    result_df,
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "Download Prediction Results",
                    data=result_df.to_csv(index=False),
                    file_name="automl_predictions.csv",
                    mime="text/csv",
                    key="phase11_predictions_download",
                )

    else:
        st.warning("Complete Phase 9 AutoML training first.")

    # ==================================================
    # PHASE 12: PROFESSIONAL AUTOML REPORT GENERATION
    # ==================================================

    st.divider()
    st.header("📄 Phase 12: Professional ML Report")

    st.markdown("""
Generate a comprehensive machine learning report covering the complete
AutoML workflow.

The report is designed for both technical and non-technical readers,
with model metrics, dataset analysis, performance interpretation,
limitations, and recommendations.
""")

    st.info(
        "The report uses results already available in your session. "
        "It does not retrain any models."
    )

    # Check if any results exist
    report_available = any([
        st.session_state.get("phase6_results") is not None,
        st.session_state.get("phase7_test_metrics") is not None,
        st.session_state.get("phase7_metrics") is not None,
        st.session_state.get("phase9_test_metrics") is not None,
        st.session_state.get("phase9_metrics") is not None,
    ])

    if not report_available:
        st.warning(
            "Complete at least Phase 6 model training before generating "
            "the report. Later phases provide more detailed results."
        )

    if st.button(
        "📑 Generate Professional Report",
        type="primary",
        disabled=not report_available,
        key="phase12_generate_report",
    ):

        try:
            with st.spinner("Generating your professional ML report..."):

                report_state = dict(st.session_state)
                if report_state.get("df") is None:
                    report_state["df"] = (
                        st.session_state.get("cleaned_df")
                        if st.session_state.get("cleaned_df") is not None
                        else st.session_state.get("original_df")
                    )
                if report_state.get("phase7_metrics") is None:
                    report_state["phase7_metrics"] = st.session_state.get("phase7_test_metrics")
                if (
                    report_state.get("phase7_best_params") is None
                    and st.session_state.get("phase7_study") is not None
                ):
                    report_state["phase7_best_params"] = (
                        st.session_state.phase7_study.best_trial.params
                    )
                if report_state.get("phase9_metrics") is None:
                    report_state["phase9_metrics"] = st.session_state.get("phase9_test_metrics")
                if report_state.get("phase9_best_model_name") is None:
                    report_state["phase9_best_model_name"] = st.session_state.get("phase9_model_name")

                report_pdf = generate_automl_report(report_state)

                st.session_state["automl_report_pdf"] = (
                    report_pdf.getvalue()
                )

            st.success("Professional report generated successfully!")

        except Exception as e:
            st.error(f"Report generation failed: {e}")

    # Report preview and download
    if st.session_state.get("automl_report_pdf"):

        st.subheader("Report Ready")

        st.markdown("""
        Your report includes:

        - Executive Summary
        - Dataset Overview
        - Data Quality Analysis
        - Preprocessing Summary
        - Baseline Model Comparison
        - Optuna Hyperparameter Optimization
        - AutoML Results
        - Final Model Ranking
        - Performance Metric Interpretation
        - Limitations and Reliability
        - Recommendations and Conclusion
        """)

        st.download_button(
            label="⬇️ Download Professional ML Report (PDF)",
            data=st.session_state["automl_report_pdf"],
            file_name="ML_AutoPilot_Professional_Report.pdf",
            mime="application/pdf",
            type="primary",
            key="phase12_download_report",
        )

except Exception as e:
    st.error(f"Unable to load or process dataset: {e}")
