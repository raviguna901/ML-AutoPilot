
import streamlit as st
import pandas as pd
from src.eda.univariate import render_univariate_analysis
from src.eda.bivariate import render_bivariate_analysis
from src.eda.multivariate import render_multivariate_analysis
from src.eda.outliers import render_outlier_analysis
from src.eda.statistical import render_statistical_analysis

from src.data.loader import load_csv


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
st.sidebar.info("Phase 2: Dataset Upload & Validation")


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

        # Load dataset
        df = load_csv(uploaded_file)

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
            placeholder="Choose target column"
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
                    "This target has more than 30 unique values. "
                    "A histogram will be implemented in the EDA phase."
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

            render_bivariate_analysis(df, target_column)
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

    except ValueError as e:

        st.error(str(e))

    except Exception as e:

        st.error(f"Unable to process dataset: {e}")

else:

    st.info("Please upload a CSV dataset to get started.")
