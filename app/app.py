
import streamlit as st
import pandas as pd
import hashlib

from src.data.loader import load_csv

# EDA modules
from src.eda.univariate import render_univariate_analysis
from src.eda.bivariate import render_bivariate_analysis
from src.eda.multivariate import render_multivariate_analysis
from src.eda.outliers import render_outlier_analysis
from src.eda.statistical import render_statistical_analysis

# Cleaning modules
from src.cleaning.missing_values import handle_missing_values
from src.cleaning.duplicates import handle_duplicates
from src.cleaning.data_types import handle_data_types
from src.cleaning.outliers import handle_outliers


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("🤖 ML AutoPilot")
st.caption("Automated Machine Learning Platform")

st.sidebar.title("ML Workflow")
st.sidebar.info("Phase 3: EDA | Phase 4: Data Cleaning")


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

st.header("Dataset Upload")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        # Load original dataset
        df = load_csv(uploaded_file)

        # --------------------------------------------------
        # SESSION STATE INITIALIZATION
        # --------------------------------------------------

        dataset_id = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.get("dataset_id") != dataset_id:

            st.session_state.dataset_id = dataset_id

            st.session_state.original_df = df.copy()

            st.session_state.cleaned_df = df.copy()

        original_df = st.session_state.original_df

        st.success("Dataset uploaded successfully!")

        # --------------------------------------------------
        # DATASET SUMMARY
        # --------------------------------------------------

        rows, columns = df.shape

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Rows", rows)
        col2.metric("Total Columns", columns)

        col3.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

        # --------------------------------------------------
        # DATASET PREVIEW
        # --------------------------------------------------

        st.subheader("First 5 Records")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        st.subheader("Last 5 Records")

        st.dataframe(
            df.tail(),
            use_container_width=True
        )

        # --------------------------------------------------
        # COLUMN INFORMATION
        # --------------------------------------------------

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # FEATURE IDENTIFICATION
        # --------------------------------------------------

        st.subheader("Feature Identification")

        numerical_features = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_features = df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Numerical Features**")
            st.write(numerical_features)

        with col2:
            st.write("**Categorical Features**")
            st.write(categorical_features)

        # --------------------------------------------------
        # TARGET COLUMN SELECTION
        # --------------------------------------------------

        st.divider()

        st.subheader("Target Column Selection")

        target_column = st.selectbox(
            "Select the target variable",
            options=df.columns.tolist(),
            index=None,
            placeholder="Choose target column",
            key="target_column"
        )

        if target_column is not None:

            st.success(
                f"Selected target: {target_column}"
            )

            st.write("### Target Distribution")

            target_counts = df[target_column].value_counts(
                dropna=False
            ).sort_index()

            if df[target_column].nunique(dropna=True) <= 30:
                st.bar_chart(target_counts)
            else:
                st.info(
                    "This target has more than 30 unique values."
                )

            st.write(
                f"Unique target values: "
                f"{df[target_column].nunique(dropna=True)}"
            )

        # --------------------------------------------------
        # UNIVARIATE ANALYSIS
        # --------------------------------------------------

        st.divider()

        render_univariate_analysis(df)

        # --------------------------------------------------
        # BIVARIATE ANALYSIS
        # --------------------------------------------------

        st.divider()

        if target_column is not None:
            render_bivariate_analysis(df, target_column)
        else:
            st.info("Select a target column for Bivariate Analysis.")

        # --------------------------------------------------
        # MULTIVARIATE ANALYSIS
        # --------------------------------------------------

        st.divider()

        render_multivariate_analysis(df)

        # --------------------------------------------------
        # OUTLIER ANALYSIS
        # --------------------------------------------------

        st.divider()

        render_outlier_analysis(df)

        # --------------------------------------------------
        # STATISTICAL ANALYSIS
        # --------------------------------------------------

        st.divider()

        render_statistical_analysis(df)

        # ==================================================
        # PHASE 4: DATA CLEANING
        # ==================================================

        st.divider()

        st.header("Phase 4: Data Cleaning")

        st.caption(
            "Cleaning operations are applied to a working copy. "
            "The original dataset remains unchanged."
        )

        # --------------------------------------------------
        # RESET CLEANING
        # --------------------------------------------------

        if st.button("Reset All Cleaning"):

            st.session_state.cleaned_df = original_df.copy()

            st.success("Dataset reset to original.")

        # Always use the latest cleaned dataset
        cleaned_df = st.session_state.cleaned_df.copy()

        # --------------------------------------------------
        # STEP 1: MISSING VALUE HANDLING
        # --------------------------------------------------

        st.divider()

        cleaned_df = handle_missing_values(cleaned_df)

        st.session_state.cleaned_df = cleaned_df.copy()

        # --------------------------------------------------
        # STEP 2: DUPLICATE REMOVAL
        # --------------------------------------------------

        st.divider()

        cleaned_df = handle_duplicates(
            st.session_state.cleaned_df
        )

        st.session_state.cleaned_df = cleaned_df.copy()

        # --------------------------------------------------
        # STEP 3: DATA TYPE CORRECTION
        # --------------------------------------------------

        st.divider()

        cleaned_df = handle_data_types(
            st.session_state.cleaned_df
        )

        st.session_state.cleaned_df = cleaned_df.copy()

        # --------------------------------------------------
        # STEP 4: OUTLIER TREATMENT
        # --------------------------------------------------

        st.divider()

        cleaned_df = handle_outliers(
            st.session_state.cleaned_df
        )

        st.session_state.cleaned_df = cleaned_df.copy()

        # --------------------------------------------------
        # FINAL CLEANED DATASET
        # --------------------------------------------------

        st.divider()

        st.header("Final Cleaned Dataset")

        cleaned_df = st.session_state.cleaned_df

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Original Rows",
            len(original_df)
        )

        col2.metric(
            "Cleaned Rows",
            len(cleaned_df)
        )

        col3.metric(
            "Remaining Missing Values",
            int(cleaned_df.isnull().sum().sum())
        )

        st.subheader("Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(10),
            use_container_width=True
        )

        # --------------------------------------------------
        # DOWNLOAD CLEANED DATASET
        # --------------------------------------------------

        csv_data = cleaned_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Cleaned Dataset",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

    except ValueError as e:

        st.error(str(e))

    except Exception as e:

        st.error(f"Unable to process dataset: {e}")

else:

    st.info("Please upload a CSV dataset to get started.")
