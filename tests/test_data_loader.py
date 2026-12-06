import pytest
import pandas as pd
from io import StringIO

from src.data.loader import load_csv


def test_load_valid_csv():
    csv = StringIO("Name,Age\nRavi,22\nJohn,25")

    df = load_csv(csv)

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["Name", "Age"]


def test_empty_dataset():
    csv = StringIO("")

    with pytest.raises(ValueError, match="CSV file contains no data"):
        load_csv(csv)


def test_invalid_csv():
    csv = StringIO('"Name,Age\nRavi,22')

    with pytest.raises(ValueError, match="Invalid CSV format"):
        load_csv(csv)


def test_empty_dataframe():
    csv = StringIO("Name,Age\n")

    with pytest.raises(ValueError, match="uploaded dataset is empty"):
        load_csv(csv)


def test_single_column_csv():
    csv = StringIO("Name\nRavi\nJohn")

    df = load_csv(csv)

    assert df.shape == (2, 1)
    assert df["Name"].tolist() == ["Ravi", "John"]