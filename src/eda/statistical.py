
import pandas as pd
import streamlit as st

def get_mode(series):
    modes = series.mode(dropna=True)
    return modes.iloc[0] if not modes.empty else None


def render_statistical_analysis(df):

    st.subheader("Statistical Analysis")

    # Dataset-wide overview
    total_rows, total_columns = df.shape
    total_missing = int(df.isnull().sum().sum())
    missing_percentage = (
        total_missing / (total_rows * total_columns) * 100
        if total_rows * total_columns > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Rows", total_rows)
    col2.metric("Total Columns", total_columns)
    col3.metric("Missing Values", total_missing)
    col4.metric("Missing Percentage", f"{missing_percentage:.2f}%")

    # Separate numerical and categorical columns
    numerical_df = df.select_dtypes(include="number")

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    # Numerical statistical summary
    st.write("### Numerical Statistical Summary")

    if not numerical_df.empty:

        numerical_summary = numerical_df.describe().T

        numerical_summary["Median"] = numerical_df.median()
        numerical_summary["Mode"] = numerical_df.apply(get_mode)
        numerical_summary["Variance"] = numerical_df.var()
        numerical_summary["Skewness"] = numerical_df.skew()
        numerical_summary["Kurtosis"] = numerical_df.kurt()
        numerical_summary["Missing Values"] = numerical_df.isnull().sum()

        st.dataframe(
            numerical_summary.round(3),
            use_container_width=True
        )

    else:
        st.info("No numerical columns available.")

    # Categorical statistical summary
    st.write("### Categorical Statistical Summary")

    if not categorical_df.empty:

        categorical_summary = pd.DataFrame(index=categorical_df.columns)

        categorical_summary["Count"] = categorical_df.count()
        categorical_summary["Missing Values"] = categorical_df.isnull().sum()
        categorical_summary["Unique Values"] = categorical_df.nunique()
        categorical_summary["Mode"] = categorical_df.apply(get_mode)
        categorical_summary["Mode Frequency"] = (
            categorical_df.apply(
                lambda column: column.value_counts().iloc[0]
                if column.count() > 0 else 0
            )
        )

        st.dataframe(
            categorical_summary,
            use_container_width=True
        )

    else:
        st.info("No categorical columns available.")

    # Missing-value report
    st.write("### Missing Value Analysis")

    missing_summary = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    missing_summary = missing_summary[
        missing_summary["Missing Values"] > 0
    ]

    if not missing_summary.empty:

        st.dataframe(
            missing_summary,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No missing values found in the dataset.")
