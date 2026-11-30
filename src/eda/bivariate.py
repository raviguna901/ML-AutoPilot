
import pandas as pd
import plotly.express as px
import streamlit as st


def render_bivariate_analysis(df, target_column=None):

    st.subheader("Bivariate Analysis")

    columns = df.columns.tolist()

    col1, col2 = st.columns(2)

    with col1:
        x_column = st.selectbox(
            "Select first feature (X)",
            columns,
            key="bivariate_x"
        )

    with col2:
        y_column = st.selectbox(
            "Select second feature (Y)",
            [col for col in columns if col != x_column],
            key="bivariate_y"
        )

    if x_column == y_column:
        st.warning("Select two different columns.")
        return

    # Determine whether columns are numerical or categorical.
    # A low-cardinality numeric target is treated as categorical
    # for visualization, useful for classification targets.
    def is_categorical(column):

        if not pd.api.types.is_numeric_dtype(df[column]):
            return True

        if column == target_column and df[column].nunique() <= 20:
            return True

        return False

    x_is_cat = is_categorical(x_column)
    y_is_cat = is_categorical(y_column)

    plot_df = df[[x_column, y_column]].dropna()

    if plot_df.empty:
        st.warning("No valid observations available for these columns.")
        return

    st.write(f"**Relationship: {x_column} vs {y_column}**")

    # Numerical vs Numerical
    if not x_is_cat and not y_is_cat:

        fig = px.scatter(
            plot_df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        correlation = plot_df[x_column].corr(plot_df[y_column])

        st.metric("Pearson Correlation", round(correlation, 4))

    # Numerical vs Categorical
    elif not x_is_cat and y_is_cat:

        fig = px.box(
            plot_df,
            x=y_column,
            y=x_column,
            title=f"{x_column} across {y_column}",
            points="outliers"
        )

        st.plotly_chart(fig, use_container_width=True)

    elif x_is_cat and not y_is_cat:

        fig = px.box(
            plot_df,
            x=x_column,
            y=y_column,
            title=f"{y_column} across {x_column}",
            points="outliers"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Categorical vs Categorical
    else:

        plot_df = plot_df.copy()

        # Limit high-cardinality charts to the 15 most frequent
        # categories in each selected column.
        for column in [x_column, y_column]:

            top_categories = (
                plot_df[column]
                .value_counts()
                .head(15)
                .index
            )

            plot_df = plot_df[
                plot_df[column].isin(top_categories)
            ]

        if plot_df.empty:
            st.warning("No data available after category filtering.")
            return

        fig = px.histogram(
            plot_df,
            x=x_column,
            color=y_column,
            barmode="group",
            title=f"{x_column} vs {y_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        frequency_table = pd.crosstab(
            plot_df[x_column],
            plot_df[y_column]
        )

        st.write("### Frequency Table")

        st.dataframe(
            frequency_table,
            use_container_width=True
        )
