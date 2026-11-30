
import pandas as pd
import streamlit as st


def handle_data_types(df):
    st.subheader("Data Type Correction")

    cleaned_df = df.copy()

    st.write("### Current Data Types")
    dtype_summary = pd.DataFrame({
        "Column": cleaned_df.columns,
        "Data Type": cleaned_df.dtypes.astype(str).values
    })
    st.dataframe(dtype_summary, use_container_width=True, hide_index=True)

    column = st.selectbox(
        "Select column to convert",
        cleaned_df.columns,
        key="dtype_column"
    )

    target_type = st.selectbox(
        "Select target data type",
        ["Integer", "Float", "String", "Category", "Datetime"],
        key="dtype_target"
    )

    if st.button("Convert Data Type"):
        try:
            if target_type == "Integer":
                converted = pd.to_numeric(
                    cleaned_df[column], errors="raise"
                )

                if converted.dropna().mod(1).ne(0).any():
                    raise ValueError("Column contains decimal values.")

                cleaned_df[column] = converted.astype("Int64")

            elif target_type == "Float":
                cleaned_df[column] = pd.to_numeric(
                    cleaned_df[column], errors="raise"
                ).astype(float)

            elif target_type == "String":
                cleaned_df[column] = cleaned_df[column].astype("string")

            elif target_type == "Category":
                cleaned_df[column] = cleaned_df[column].astype("category")

            elif target_type == "Datetime":
                cleaned_df[column] = pd.to_datetime(
                    cleaned_df[column], errors="raise"
                )

            st.success(
                f"{column} converted to {target_type} successfully."
            )

            st.write("New data type:", str(cleaned_df[column].dtype))

        except (ValueError, TypeError, OverflowError) as error:
            st.error(f"Conversion failed: {error}")

    return cleaned_df
