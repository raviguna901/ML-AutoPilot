
import pandas as pd
import plotly.express as px
import streamlit as st


def render_multivariate_analysis(df):

    st.subheader("Multivariate Analysis")

    # Select numerical columns only
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        st.warning(
            "At least two numerical features are required "
            "for correlation analysis."
        )
        return

    # Calculate Pearson correlation
    correlation_matrix = numerical_df.corr(method="pearson")

    # Remove columns with undefined correlations
    valid_columns = correlation_matrix.columns[
        correlation_matrix.notna().any()
    ]

    correlation_matrix = correlation_matrix.loc[
        valid_columns, valid_columns
    ]

    if correlation_matrix.shape[1] < 2:
        st.warning(
            "Insufficient valid numerical features for correlation analysis."
        )
        return

    # Correlation heatmap
    st.write("### Correlation Heatmap")

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Pearson Correlation Matrix"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Display correlation matrix
    st.write("### Correlation Matrix")

    st.dataframe(
        correlation_matrix.round(3),
        use_container_width=True
    )

    # Correlation threshold
    st.write("### Strong Correlation Analysis")

    threshold = st.slider(
        "Select correlation threshold",
        min_value=0.50,
        max_value=1.00,
        value=0.70,
        step=0.05,
        key="correlation_threshold"
    )

    # Extract unique feature pairs
    strong_positive = []
    strong_negative = []

    columns = correlation_matrix.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):

            correlation = correlation_matrix.iloc[i, j]

            if pd.isna(correlation):
                continue

            if correlation >= threshold:
                strong_positive.append({
                    "Feature 1": columns[i],
                    "Feature 2": columns[j],
                    "Correlation": round(correlation, 3)
                })

            elif correlation <= -threshold:
                strong_negative.append({
                    "Feature 1": columns[i],
                    "Feature 2": columns[j],
                    "Correlation": round(correlation, 3)
                })

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Strong Positive Correlations**")

        if strong_positive:
            st.dataframe(
                pd.DataFrame(strong_positive),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("No strong positive correlations found.")

    with col2:
        st.write("**Strong Negative Correlations**")

        if strong_negative:
            st.dataframe(
                pd.DataFrame(strong_negative),
                hide_index=True,
                use_container_width=True
            )
        else:
            st.info("No strong negative correlations found.")
