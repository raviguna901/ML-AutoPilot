import pandas as pd


def load_csv(uploaded_file):

    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            raise ValueError("The uploaded dataset is empty.")

        if len(df.columns) == 0:
            raise ValueError("No columns found in dataset.")

        return df

    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file contains no data.")

    except pd.errors.ParserError:
        raise ValueError("Invalid CSV format.")

    except UnicodeDecodeError:
        raise ValueError("Unable to decode the CSV file.")