
import streamlit as st


def handle_duplicates(df):
    st.subheader("Duplicate Value Handling")

    cleaned_df = df.copy()

    duplicate_count = int(cleaned_df.duplicated().sum())

    col1, col2 = st.columns(2)
    col1.metric("Total Rows", len(cleaned_df))
    col2.metric("Duplicate Rows", duplicate_count)

    if duplicate_count == 0:
        st.success("No duplicate rows found.")
        return cleaned_df

    st.write("### Duplicate Removal Strategy")

    keep_option = st.selectbox(
        "Which duplicate record should be retained?",
        ["First", "Last", "Remove All Duplicates"],
        key="duplicate_strategy"
    )

    if keep_option == "First":
        keep_value = "first"
    elif keep_option == "Last":
        keep_value = "last"
    else:
        keep_value = False

    if st.button("Remove Duplicates"):
        cleaned_df = cleaned_df.drop_duplicates(
            keep=keep_value
        )

        st.success("Duplicate rows removed successfully.")

    st.metric("Rows After Cleaning", len(cleaned_df))
    st.metric("Duplicates Remaining", int(cleaned_df.duplicated().sum()))

    return cleaned_df
