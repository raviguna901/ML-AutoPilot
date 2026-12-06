
import pandas as pd
import pytest

from src.eda import univariate


@pytest.fixture
def mock_streamlit(monkeypatch):
    calls = {
        "dataframes": [],
        "warnings": [],
        "infos": [],
        "charts": [],
        "writes": [],
    }

    monkeypatch.setattr(
        univariate.st,
        "subheader",
        lambda *args, **kwargs: None
    )

    monkeypatch.setattr(
        univariate.st,
        "selectbox",
        lambda label, options, key: options[0]
    )

    monkeypatch.setattr(
        univariate.st,
        "write",
        lambda *args, **kwargs: calls["writes"].append(args)
    )

    monkeypatch.setattr(
        univariate.st,
        "dataframe",
        lambda df, **kwargs: calls["dataframes"].append(df)
    )

    monkeypatch.setattr(
        univariate.st,
        "warning",
        lambda msg: calls["warnings"].append(msg)
    )

    monkeypatch.setattr(
        univariate.st,
        "info",
        lambda msg: calls["infos"].append(msg)
    )

    monkeypatch.setattr(
        univariate.st,
        "plotly_chart",
        lambda fig, **kwargs: calls["charts"].append(fig)
    )

    return calls


def test_numeric_feature_analysis(mock_streamlit):
    df = pd.DataFrame({
        "Age": [10, 20, 30, 40, 50]
    })

    univariate.render_univariate_analysis(df)

    result = mock_streamlit["dataframes"][0]

    assert result["Metric"].tolist() == [
        "Mean",
        "Median",
        "Standard Deviation",
        "Skewness",
        "Kurtosis"
    ]

    assert result["Value"].iloc[0] == 30
    assert result["Value"].iloc[1] == 30

    assert len(mock_streamlit["charts"]) == 1
    assert len(mock_streamlit["warnings"]) == 0


def test_numeric_feature_with_missing_values(mock_streamlit):
    df = pd.DataFrame({
        "Age": [10, 20, None, 30]
    })

    univariate.render_univariate_analysis(df)

    result = mock_streamlit["dataframes"][0]

    assert result["Value"].iloc[0] == 20
    assert len(mock_streamlit["charts"]) == 1


def test_numeric_feature_all_missing(mock_streamlit):
    df = pd.DataFrame({
        "Age": pd.Series([None, None, None], dtype="float64")
    })

    univariate.render_univariate_analysis(df)

    assert mock_streamlit["warnings"] == [
        "This feature contains no valid numerical values."
    ]

    assert len(mock_streamlit["charts"]) == 0


def test_categorical_feature_analysis(mock_streamlit):
    df = pd.DataFrame({
        "City": ["Hyderabad", "Delhi", "Hyderabad", "Mumbai"]
    })

    univariate.render_univariate_analysis(df)

    result = mock_streamlit["dataframes"][0]

    assert result.iloc[0]["Category"] == "Hyderabad"
    assert result.iloc[0]["Frequency"] == 2
    assert result.iloc[0]["Percentage"] == 50.0

    assert len(mock_streamlit["charts"]) == 1
    assert len(mock_streamlit["warnings"]) == 0


def test_categorical_feature_with_missing_values(mock_streamlit):
    df = pd.DataFrame({
        "City": ["Delhi", None, "Delhi", "Mumbai"]
    })

    univariate.render_univariate_analysis(df)

    result = mock_streamlit["dataframes"][0]

    assert result["Frequency"].sum() == 4
    assert result["Category"].isna().any()


def test_categorical_top_20_categories(mock_streamlit):
    df = pd.DataFrame({
        "Category": [f"Item{i}" for i in range(25)]
    })

    univariate.render_univariate_analysis(df)

    result = mock_streamlit["dataframes"][0]

    assert len(result) == 20
    assert mock_streamlit["infos"] == [
        "Showing the top 20 categories only."
    ]


def test_categorical_unique_count(mock_streamlit):
    df = pd.DataFrame({
        "City": ["Delhi", "Mumbai", "Delhi", None]
    })

    univariate.render_univariate_analysis(df)

    assert any(
        "Unique values: 2" in str(write)
        for write in mock_streamlit["writes"]
    )
