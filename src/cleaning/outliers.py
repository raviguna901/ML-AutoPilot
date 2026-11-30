
import pandas as pd
import streamlit as st


def handle_outliers(df):
    st.subheader("Outlier Treatment")

    cleaned_df = df.copy()

    numerical_columns = cleaned_df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numerical_columns:
        st.info("No numerical columns available.")
        return cleaned_df

    column = st.selectbox(
        "Select numerical column",
        numerical_columns,
        key="treatment_outlier_column"
    )

    multiplier = st.slider(
        "IQR Multiplier",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        key="treatment_iqr_multiplier"
    )

    q1 = cleaned_df[column].quantile(0.25)
    q3 = cleaned_df[column].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    outlier_mask = (
        (cleaned_df[column] < lower_bound) |
        (cleaned_df[column] > upper_bound)
    )

    outlier_count = int(outlier_mask.sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Outliers", outlier_count)
    col2.metric("Lower Bound", round(lower_bound, 3))
    col3.metric("Upper Bound", round(upper_bound, 3))

    st.write("### Select Treatment")

    treatment = st.selectbox(
        "Treatment method",
        ["Capping", "Removal"],
        key="outlier_treatment_method"
    )

    if st.button("Apply Outlier Treatment"):
        if treatment == "Capping":
            cleaned_df[column] = cleaned_df[column].clip(
                lower=lower_bound,
                upper=upper_bound
            )
            st.success("Outliers capped successfully.")

        else:
            cleaned_df = cleaned_df.loc[~outlier_mask].copy()
            st.success("Outlier rows removed successfully.")

    st.write("### Treatment Results")

    st.metric("Rows After Treatment", len(cleaned_df))

    st.write("Updated column statistics:")
    st.dataframe(
        cleaned_df[column].describe().to_frame().round(3),
        use_container_width=True
    )

    return cleaned_df
