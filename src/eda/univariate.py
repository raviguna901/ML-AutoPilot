
import pandas as pd
import plotly.express as px
import streamlit as st


def render_univariate_analysis(df):

    st.subheader("Univariate Analysis")

    selected_column = st.selectbox(
        "Select a feature to analyze",
        options=df.columns.tolist(),
        key="univariate_feature"
    )

    if pd.api.types.is_numeric_dtype(df[selected_column]):

        # Numerical feature analysis
        series = df[selected_column].dropna()

        st.write(f"### Distribution of {selected_column}")

        if series.empty:
            st.warning("This feature contains no valid numerical values.")
            return

        # Statistical summary
        metrics = {
            "Mean": series.mean(),
            "Median": series.median(),
            "Standard Deviation": series.std(),
            "Skewness": series.skew(),
            "Kurtosis": series.kurt()
        }

        st.dataframe(
            pd.DataFrame(
                metrics.items(),
                columns=["Metric", "Value"]
            ),
            hide_index=True,
            use_container_width=True
        )

        # Histogram
        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
            nbins=30,
            marginal="box"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        # Categorical feature analysis
        st.write(f"### Frequency Distribution of {selected_column}")

        counts = df[selected_column].value_counts(
            dropna=False
        )

        if counts.empty:
            st.warning("No values available for this feature.")
            return

        frequency = counts.reset_index()
        frequency.columns = ["Category", "Frequency"]

        frequency["Category"] = (
            frequency["Category"].astype(str)
        )

        frequency["Percentage"] = (
            frequency["Frequency"] / len(df) * 100
        ).round(2)

        # Display top 20 categories
        frequency = frequency.head(20)

        fig = px.bar(
            frequency,
            x="Category",
            y="Frequency",
            title=f"Category Distribution of {selected_column}",
            text="Frequency"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            frequency,
            hide_index=True,
            use_container_width=True
        )

        st.write(
            f"Unique values: {df[selected_column].nunique(dropna=True)}"
        )

        if len(counts) > 20:
            st.info("Showing the top 20 categories only.")
