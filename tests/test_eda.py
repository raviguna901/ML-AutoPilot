
import pandas as pd
import pytest

from src.eda import bivariate, multivariate, outliers, statistical


class MockColumn:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def metric(self, *args, **kwargs):
        pass

    def write(self, *args, **kwargs):
        pass

    def dataframe(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass


@pytest.fixture
def mock_ui(monkeypatch):
    calls = {
        "dataframes": [],
        "warnings": [],
        "infos": [],
        "success": [],
        "charts": [],
        "metrics": [],
        "writes": [],
    }

    def patch_ui(module):
        st = module.st

        monkeypatch.setattr(st, "subheader", lambda *a, **k: None)

        monkeypatch.setattr(
            st, "write",
            lambda *a, **k: calls["writes"].append(a)
        )

        monkeypatch.setattr(
            st, "dataframe",
            lambda df, **k: calls["dataframes"].append(df)
        )

        monkeypatch.setattr(
            st, "warning",
            lambda msg: calls["warnings"].append(msg)
        )

        monkeypatch.setattr(
            st, "info",
            lambda msg: calls["infos"].append(msg)
        )

        monkeypatch.setattr(
            st, "success",
            lambda msg: calls["success"].append(msg)
        )

        monkeypatch.setattr(
            st, "plotly_chart",
            lambda fig, **k: calls["charts"].append(fig)
        )

        monkeypatch.setattr(
            st, "metric",
            lambda *a, **k: calls["metrics"].append(a)
        )

        monkeypatch.setattr(
            st, "columns",
            lambda n: [MockColumn() for _ in range(n)]
        )

    for module in [bivariate, multivariate, outliers, statistical]:
        patch_ui(module)

    return calls


# ---------------- BIVARIATE TESTS ----------------

def test_bivariate_numeric_numeric(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "A": [1, 2, 3, 4],
        "B": [2, 4, 6, 8]
    })

    def selectbox(label, options, key):
        return "A" if key == "bivariate_x" else "B"

    monkeypatch.setattr(bivariate.st, "selectbox", selectbox)

    bivariate.render_bivariate_analysis(df)

    assert len(mock_ui["charts"]) == 1
    assert mock_ui["metrics"][0][0] == "Pearson Correlation"
    assert mock_ui["metrics"][0][1] == 1.0


def test_bivariate_numeric_categorical(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "Score": [10, 20, 30, 40],
        "Group": ["A", "A", "B", "B"]
    })

    monkeypatch.setattr(
        bivariate.st, "selectbox",
        lambda label, options, key:
            "Score" if key == "bivariate_x" else "Group"
    )

    bivariate.render_bivariate_analysis(df)

    assert len(mock_ui["charts"]) == 1
    assert mock_ui["metrics"] == []


def test_bivariate_categorical_categorical(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "City": ["A", "A", "B", "B"],
        "Type": ["X", "Y", "X", "Y"]
    })

    monkeypatch.setattr(
        bivariate.st, "selectbox",
        lambda label, options, key:
            "City" if key == "bivariate_x" else "Type"
    )

    bivariate.render_bivariate_analysis(df)

    assert len(mock_ui["charts"]) == 1
    assert len(mock_ui["dataframes"]) == 1
    assert mock_ui["dataframes"][0].values.sum() == 4


def test_bivariate_no_valid_observations(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "A": [None, None],
        "B": [None, None]
    })

    monkeypatch.setattr(
        bivariate.st, "selectbox",
        lambda label, options, key:
            "A" if key == "bivariate_x" else "B"
    )

    bivariate.render_bivariate_analysis(df)

    assert "No valid observations available for these columns." in (
        mock_ui["warnings"]
    )


# ---------------- MULTIVARIATE TESTS ----------------

def test_multivariate_correlation_matrix(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "A": [1, 2, 3, 4],
        "B": [2, 4, 6, 8],
        "C": [4, 3, 2, 1]
    })

    monkeypatch.setattr(
        multivariate.st, "slider",
        lambda *a, **k: 0.70
    )

    multivariate.render_multivariate_analysis(df)

    assert len(mock_ui["charts"]) == 1
    assert len(mock_ui["dataframes"]) == 3

    matrix = mock_ui["dataframes"][0]

    assert matrix.loc["A", "B"] == 1.0
    assert matrix.loc["A", "C"] == -1.0


def test_multivariate_insufficient_numeric_columns(mock_ui):
    df = pd.DataFrame({
        "Name": ["A", "B"],
        "Age": [20, 30]
    })

    multivariate.render_multivariate_analysis(df)

    assert any(
        "At least two numerical features are required"
        in warning
        for warning in mock_ui["warnings"]
    )


# ---------------- OUTLIER TESTS ----------------

def test_outlier_detection(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "Value": [10, 11, 12, 13, 14, 100]
    })

    monkeypatch.setattr(
        outliers.st, "slider",
        lambda *a, **k: 1.5
    )

    monkeypatch.setattr(
        outliers.st, "selectbox",
        lambda label, options, key: options[0]
    )

    outliers.render_outlier_analysis(df)

    summary = mock_ui["dataframes"][0]

    assert summary.iloc[0]["Outlier Count"] == 1
    assert summary.iloc[0]["Feature"] == "Value"
    assert len(mock_ui["charts"]) == 1


def test_outlier_no_numeric_columns(mock_ui):
    df = pd.DataFrame({
        "Name": ["A", "B", "C"]
    })

    outliers.render_outlier_analysis(df)

    assert "No numerical columns available for outlier analysis." in (
        mock_ui["warnings"]
    )


def test_outlier_all_numeric_values_missing(mock_ui, monkeypatch):
    df = pd.DataFrame({
        "Value": pd.Series([None, None], dtype="float64")
    })

    monkeypatch.setattr(
        outliers.st, "slider",
        lambda *a, **k: 1.5
    )

    outliers.render_outlier_analysis(df)

    assert "No valid numerical observations found." in (
        mock_ui["warnings"]
    )


# ---------------- STATISTICAL TESTS ----------------

def test_statistical_summary(mock_ui):
    df = pd.DataFrame({
        "Age": [20, 30, 40],
        "City": ["Delhi", "Mumbai", "Delhi"]
    })

    statistical.render_statistical_analysis(df)

    assert len(mock_ui["dataframes"]) == 2

    numerical = mock_ui["dataframes"][0]
    categorical = mock_ui["dataframes"][1]

    assert numerical.loc["Age", "Median"] == 30
    assert categorical.loc["City", "Mode"] == "Delhi"
    assert categorical.loc["City", "Mode Frequency"] == 2


def test_statistical_missing_value_summary(mock_ui):
    df = pd.DataFrame({
        "Age": [20, None, 40],
        "City": ["Delhi", None, "Mumbai"]
    })

    statistical.render_statistical_analysis(df)

    missing_summary = mock_ui["dataframes"][2]

    assert missing_summary["Missing Values"].sum() == 2
    assert "Age" in missing_summary["Column"].values
    assert "City" in missing_summary["Column"].values


def test_statistical_no_missing_values(mock_ui):
    df = pd.DataFrame({
        "Age": [20, 30, 40],
        "City": ["Delhi", "Mumbai", "Chennai"]
    })

    statistical.render_statistical_analysis(df)

    assert "No missing values found in the dataset." in (
        mock_ui["success"]
    )


def test_statistical_no_numeric_columns(mock_ui):
    df = pd.DataFrame({
        "City": ["Delhi", "Mumbai", "Chennai"]
    })

    statistical.render_statistical_analysis(df)

    assert "No numerical columns available." in (
        mock_ui["infos"]
    )


def test_statistical_mode_empty_series():
    result = statistical.get_mode(
        pd.Series([None, None], dtype="object")
    )

    assert result is None
