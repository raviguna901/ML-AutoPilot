
import pandas as pd
import streamlit as st


def identify_features(df, target_column=None):

    st.subheader("Feature Identification")

    numerical_features = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    datetime_features = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    # Exclude target from input features
    if target_column in df.columns:

        numerical_features = [
            col for col in numerical_features
            if col != target_column
        ]

        categorical_features = [
            col for col in categorical_features
            if col != target_column
        ]

        datetime_features = [
            col for col in datetime_features
            if col != target_column
        ]

    st.write("### Selected Target")
    st.info(target_column if target_column else "No target selected")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("### Numerical Features")
        st.write(numerical_features)

    with col2:
        st.write("### Categorical Features")
        st.write(categorical_features)

    with col3:
        st.write("### Datetime Features")
        st.write(datetime_features)

    st.write("### Feature Summary")

    summary = pd.DataFrame({
        "Feature": (
            numerical_features
            + categorical_features
            + datetime_features
        ),
        "Feature Type": (
            ["Numerical"] * len(numerical_features)
            + ["Categorical"] * len(categorical_features)
            + ["Datetime"] * len(datetime_features)
        )
    })

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True
    )

    return {
        "numerical": numerical_features,
        "categorical": categorical_features,
        "datetime": datetime_features,
        "target": target_column
    }
