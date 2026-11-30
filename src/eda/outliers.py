
import pandas as pd
import plotly.express as px
import streamlit as st


def render_outlier_analysis(df):

    st.subheader("Outlier Analysis")

    numerical_df = df.select_dtypes(include="number")

    if numerical_df.empty:
        st.warning("No numerical columns available for outlier analysis.")
        return

    # IQR multiplier
    multiplier = st.slider(
        "IQR multiplier",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.5,
        key="outlier_iqr_multiplier"
    )

    results = []

    # Calculate IQR for each numerical feature
    for column in numerical_df.columns:

        series = numerical_df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        outlier_mask = (
            (series < lower_bound) |
            (series > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())

        results.append({
            "Feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outlier Count": outlier_count,
            "Outlier Percentage": (
                outlier_count / len(series) * 100
            )
        })

    if not results:
        st.warning("No valid numerical observations found.")
        return

    # Summary table
    summary = pd.DataFrame(results)

    st.write("### Outlier Summary")

    st.dataframe(
        summary.round(3),
        use_container_width=True,
        hide_index=True
    )

    # Feature selection
    st.write("### Individual Feature Analysis")

    selected_column = st.selectbox(
        "Select a feature",
        options=summary["Feature"].tolist(),
        key="outlier_feature"
    )

    series = numerical_df[selected_column].dropna()

    selected_result = summary[
        summary["Feature"] == selected_column
    ].iloc[0]

    lower_bound = selected_result["Lower Bound"]
    upper_bound = selected_result["Upper Bound"]

    outlier_mask = (
        (series < lower_bound) |
        (series > upper_bound)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Outliers",
        int(outlier_mask.sum())
    )

    col2.metric(
        "Valid Observations",
        len(series)
    )

    col3.metric(
        "Outlier Percentage",
        f"{outlier_mask.sum() / len(series) * 100:.2f}%"
    )

    # Boxplot
    fig = px.box(
        numerical_df,
        y=selected_column,
        points="outliers",
        title=f"Outlier Distribution: {selected_column}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Display detected outlier values
    st.write("### Detected Outlier Values")

    outlier_values = series[outlier_mask]

    if outlier_values.empty:
        st.success("No outliers detected.")
    else:
        st.dataframe(
            outlier_values.rename("Outlier Value").to_frame(),
            use_container_width=True
        )

    st.info(
        "Outliers are identified for analysis only. "
        "The original dataset is not modified."
    )
