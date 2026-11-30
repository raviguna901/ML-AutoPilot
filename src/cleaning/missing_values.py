
import pandas as pd
import streamlit as st


def get_missing_summary(df):
    summary = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2),
        "Data Type": df.dtypes.astype(str)
    })

    return summary[summary["Missing Count"] > 0]


def handle_missing_values(df):

    st.subheader("Missing Value Handling")

    cleaned_df = df.copy()

    missing_summary = get_missing_summary(cleaned_df)

    if missing_summary.empty:
        st.success("No missing values found.")
        return cleaned_df

    st.write("### Missing Values Before Cleaning")

    st.dataframe(
        missing_summary,
        use_container_width=True
    )

    st.write("### Select Cleaning Strategies")

    strategies = {}

    # Form prevents automatic reruns while selecting strategies
    with st.form("missing_value_form"):

        for column in missing_summary.index:

            st.write(f"**Column: {column}**")

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                strategies[column] = st.selectbox(
                    f"Strategy for {column}",
                    ["Median", "Mean", "Drop Rows"],
                    key=f"missing_{column}"
                )

            else:

                strategies[column] = st.selectbox(
                    f"Strategy for {column}",
                    ["Mode", "Drop Rows"],
                    key=f"missing_{column}"
                )

        submitted = st.form_submit_button(
            "Apply All Missing Value Strategies"
        )

    if submitted:

        for column, strategy in strategies.items():

            if strategy == "Median":
                value = cleaned_df[column].median()

                if pd.notna(value):
                    cleaned_df[column] = cleaned_df[column].fillna(value)

            elif strategy == "Mean":
                value = cleaned_df[column].mean()

                if pd.notna(value):
                    cleaned_df[column] = cleaned_df[column].fillna(value)

            elif strategy == "Mode":
                modes = cleaned_df[column].mode(dropna=True)

                if not modes.empty:
                    cleaned_df[column] = cleaned_df[column].fillna(
                        modes.iloc[0]
                    )

            elif strategy == "Drop Rows":
                cleaned_df = cleaned_df.dropna(
                    subset=[column]
                )

        st.success("All selected strategies applied successfully!")

    st.write("### Missing Values After Cleaning")

    remaining = get_missing_summary(cleaned_df)

    if remaining.empty:
        st.success("All missing values have been handled.")

    else:
        st.dataframe(
            remaining,
            use_container_width=True
        )

    col1, col2 = st.columns(2)

    col1.metric("Original Rows", len(df))
    col2.metric("Cleaned Rows", len(cleaned_df))

    return cleaned_df
