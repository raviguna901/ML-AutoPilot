
from io import BytesIO
from datetime import datetime
import json
import math

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def safe_value(value):
    """Convert values into readable report-friendly text."""

    if value is None:
        return "Not available"

    try:
        if pd.isna(value):
            return "Not available"
    except (TypeError, ValueError):
        pass

    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return "Not available"
        return round(value, 4)

    return str(value)


def get_state(state, key, default=None):
    """Safely retrieve Streamlit session-state values."""
    return state.get(key, default)


def dataframe_to_table(df, max_rows=15):
    """Convert a DataFrame into ReportLab table data."""

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return [["No data available"]]

    df = df.copy().head(max_rows)

    data = [[str(col) for col in df.columns]]

    for _, row in df.iterrows():
        data.append([safe_value(value) for value in row])

    return data


def create_table(data, widths=None):
    """Create a styled professional table."""

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D9E2F3")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#F3F6FA"),
            ]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )

    return table


def explain_metric(metric, value, task_type):
    """Plain-English explanations for common ML metrics."""

    metric = str(metric).lower()
    value = safe_value(value)

    if task_type == "Classification":

        if metric in ["accuracy", "accuracy_score"]:
            return (
                f"Accuracy of {value} means the model correctly classified "
                "that proportion of evaluated records. Accuracy can be misleading "
                "when the classes are imbalanced."
            )

        if metric in ["precision", "precision_score"]:
            return (
                f"Precision of {value} indicates how many records predicted "
                "as positive were actually positive."
            )

        if metric in ["recall", "recall_score"]:
            return (
                f"Recall of {value} indicates how many actual positive cases "
                "the model successfully identified."
            )

        if metric in ["f1", "f1_score", "f1-score"]:
            return (
                f"F1-score of {value} balances precision and recall. "
                "A higher value generally indicates a better balance between "
                "finding positive cases and avoiding false alarms."
            )

        if metric in ["roc_auc", "auc", "roc-auc"]:
            return (
                f"ROC-AUC of {value} measures how well the model separates "
                "positive and negative classes across decision thresholds. "
                "A value closer to 1 indicates stronger separation."
            )

    if task_type == "Regression":

        if metric in ["r2", "r2_score"]:
            return (
                f"R² of {value} describes how much target variation is explained "
                "by the model. A value near 1 is strong; 0 means no improvement "
                "over predicting the target mean, and a negative value indicates "
                "worse performance than that baseline."
            )

        if metric in ["mae", "mean_absolute_error"]:
            return (
                f"MAE of {value} is the average absolute difference between "
                "predicted and actual values, in the target's original units."
            )

        if metric in ["rmse", "root_mean_squared_error"]:
            return (
                f"RMSE of {value} measures typical prediction error while "
                "penalizing larger errors more strongly. Lower values are better."
            )

    return f"{metric}: {value}"


def compare_regression_models(automl_cv_rmse, baseline_cv_rmse):
    """Compare AutoML and baseline regression models using CV RMSE."""
    automl_rounded = round(float(automl_cv_rmse), 4)
    baseline_rounded = round(float(baseline_cv_rmse), 4)
    signed_diff = baseline_rounded - automl_rounded
    difference = abs(automl_rounded - baseline_rounded)

    if signed_diff > 0:
        winner = "AutoML"
    elif signed_diff < 0:
        winner = "Baseline"
    else:
        winner = "Tie"

    if difference < 0.01:
        interpretation = (
            "The CV RMSE difference is very small. "
            "The models have nearly identical cross-validation "
            "performance. This does not establish that one "
            "model is significantly better."
        )
    else:
        interpretation = (
            f"{winner} achieved the lower CV RMSE. "
            "Final model suitability should also be evaluated "
            "using held-out test performance."
        )

    return {
        "winner": winner,
        "difference": difference,
        "interpretation": interpretation,
    }


def _extract_regression_cv_rmse(
    state,
    phase6_results,
    phase6_best_model_name,
    phase10_results,
):
    """Extract AutoML and baseline CV RMSE values from session state."""
    automl_cv_rmse = get_state(state, "automl_cv_rmse")
    baseline_cv_rmse = get_state(state, "baseline_cv_rmse")

    if automl_cv_rmse is None:
        phase9_study = get_state(state, "phase9_study")
        if phase9_study is not None and getattr(phase9_study, "best_value", None) is not None:
            automl_cv_rmse = float(-phase9_study.best_value)
        elif isinstance(phase10_results, pd.DataFrame) and not phase10_results.empty:
            if "Model" in phase10_results.columns and "CV Mean RMSE" in phase10_results.columns:
                automl_rows = phase10_results[phase10_results["Model"] == "Leakage-Safe AutoML"]
                if not automl_rows.empty:
                    val = pd.to_numeric(automl_rows.iloc[0]["CV Mean RMSE"], errors="coerce")
                    if pd.notna(val):
                        automl_cv_rmse = float(val)

    if baseline_cv_rmse is None and isinstance(phase6_results, pd.DataFrame) and not phase6_results.empty:
        if "CV Mean RMSE" in phase6_results.columns:
            cv_series = pd.to_numeric(phase6_results["CV Mean RMSE"], errors="coerce")
            if "Model" in phase6_results.columns and phase6_best_model_name:
                best_rows = phase6_results[phase6_results["Model"] == phase6_best_model_name]
                if not best_rows.empty:
                    val = pd.to_numeric(best_rows.iloc[0]["CV Mean RMSE"], errors="coerce")
                    if pd.notna(val):
                        baseline_cv_rmse = float(val)
            if baseline_cv_rmse is None and cv_series.notna().any():
                baseline_cv_rmse = float(cv_series.min())

    return automl_cv_rmse, baseline_cv_rmse


# --------------------------------------------------
# REPORT GENERATOR
# --------------------------------------------------

def generate_automl_report(state):
    """
    Generate a professional AutoML PDF using existing
    Streamlit session-state results.

    No models are retrained.
    """

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=55,
        bottomMargin=45,
        title="ML AutoPilot - Automated Machine Learning Report",
        author="ML AutoPilot",
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=25,
        leading=32,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=20,
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading1"],
        fontSize=15,
        leading=20,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=14,
        spaceAfter=10,
    ))

    styles.add(ParagraphStyle(
        name="SubHeading",
        parent=styles["Heading2"],
        fontSize=11,
        leading=15,
        textColor=colors.HexColor("#2F5597"),
        spaceBefore=10,
        spaceAfter=6,
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        spaceAfter=8,
    ))

    story = []

    # --------------------------------------------------
    # COLLECT PROJECT DATA
    # --------------------------------------------------

    dataset = get_state(state, "df")
    task_type = get_state(state, "phase6_task", "Classification")

    phase6_results = get_state(state, "phase6_results")
    phase6_best_model_name = get_state(
        state, "phase6_best_model_name", "Not selected"
    )

    phase6_best_metric = get_state(
        state, "phase6_best_metric", "Not available"
    )

    phase7_metrics = get_state(state, "phase7_metrics", {})
    phase7_best_params = get_state(state, "phase7_best_params", {})

    phase9_metrics = get_state(state, "phase9_metrics", {})
    phase9_best_model_name = get_state(
        state, "phase9_best_model_name", "Not available"
    )

    phase10_results = get_state(state, "phase10_results")

    preprocessor = get_state(state, "preprocessor")

    X_train = get_state(state, "X_train")
    X_test = get_state(state, "X_test")
    y_train = get_state(state, "y_train")
    y_test = get_state(state, "y_test")

    cleaned_df = get_state(state, "cleaned_df")
    raw_df = get_state(state, "df")

    automl_cv_rmse, baseline_cv_rmse = (
        _extract_regression_cv_rmse(
            state,
            phase6_results,
            phase6_best_model_name,
            phase10_results,
        )
        if task_type == "Regression"
        else (None, None)
    )
    regression_comparison = (
        compare_regression_models(automl_cv_rmse, baseline_cv_rmse)
        if automl_cv_rmse is not None and baseline_cv_rmse is not None
        else None
    )

    # --------------------------------------------------
    # COVER PAGE
    # --------------------------------------------------

    story.append(Spacer(1, 0.8 * inch))

    story.append(Paragraph(
        "ML AutoPilot",
        styles["ReportTitle"],
    ))

    story.append(Paragraph(
        "Automated Machine Learning Analysis Report",
        styles["Heading2"],
    ))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "This report summarizes the dataset analysis, preparation, "
        "model training, optimization, and evaluation performed using "
        "the ML AutoPilot application.",
        styles["ReportBody"],
    ))

    story.append(Spacer(1, 20))

    cover_data = [
        ["Report Date", datetime.now().strftime("%d %B %Y")],
        ["Machine Learning Task", safe_value(task_type)],
        ["Dataset Rows", safe_value(len(dataset) if dataset is not None else "N/A")],
        ["Dataset Columns", safe_value(dataset.shape[1] if dataset is not None else "N/A")],
        ["Baseline Best Model", safe_value(phase6_best_model_name)],
        ["AutoML Selected Model", safe_value(phase9_best_model_name)],
    ]

    story.append(create_table(cover_data, widths=[150, 300]))

    story.append(Spacer(1, 25))

    story.append(Paragraph(
        "Report Purpose",
        styles["SectionHeading"],
    ))

    story.append(Paragraph(
        "The purpose of this report is to communicate machine learning "
        "results in a clear and understandable way. It includes both "
        "technical evaluation metrics and practical explanations of what "
        "those metrics mean. Results should be interpreted in the context "
        "of the dataset and the problem being solved.",
        styles["ReportBody"],
    ))

    story.append(PageBreak())

    # --------------------------------------------------
    # EXECUTIVE SUMMARY
    # --------------------------------------------------

    story.append(Paragraph(
        "1. Executive Summary",
        styles["SectionHeading"],
    ))

    if regression_comparison is not None:
        executive_summary = (
            f"The best baseline model was <b>{safe_value(phase6_best_model_name)}</b>. "
            f"The AutoML workflow selected <b>{safe_value(phase9_best_model_name)}</b>. "
            f"AutoML CV RMSE was {automl_cv_rmse:.4f}, compared with "
            f"{baseline_cv_rmse:.4f} for the baseline model. "
            f"{regression_comparison['interpretation']} "
            "Held-out test metrics are reported separately "
            "to describe final predictive performance."
        )
    else:
        executive_summary = (
            f"The project used a {safe_value(task_type).lower()} workflow "
            "to analyze the dataset and build predictive models. "
            f"The best baseline model recorded by Phase 6 was "
            f"<b>{safe_value(phase6_best_model_name)}</b>. "
            f"The model or pipeline selected by the AutoML workflow was "
            f"<b>{safe_value(phase9_best_model_name)}</b>."
        )

    story.append(Paragraph(
        executive_summary,
        styles["ReportBody"],
    ))

    story.append(Paragraph(
        "The final model should be selected based on its evaluation "
        "performance, suitability for the problem, and reliability on "
        "unseen data. A strong metric alone does not guarantee successful "
        "real-world deployment.",
        styles["ReportBody"],
    ))

    # --------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------

    story.append(Paragraph(
        "2. Dataset Overview",
        styles["SectionHeading"],
    ))

    if isinstance(dataset, pd.DataFrame):

        story.append(Paragraph(
            f"The dataset contains <b>{dataset.shape[0]}</b> records "
            f"and <b>{dataset.shape[1]}</b> columns. Each record represents "
            "one observation, while columns contain input features and "
            "possibly the target value to be predicted.",
            styles["ReportBody"],
        ))

        dataset_info = [
            ["Dataset Property", "Value"],
            ["Number of Rows", str(dataset.shape[0])],
            ["Number of Columns", str(dataset.shape[1])],
            ["Duplicate Rows", str(dataset.duplicated().sum())],
            ["Missing Cells", str(dataset.isna().sum().sum())],
            ["Numeric Columns", str(dataset.select_dtypes(include="number").shape[1])],
            ["Categorical / Other Columns", str(dataset.select_dtypes(exclude="number").shape[1])],
        ]

        story.append(create_table(dataset_info, widths=[220, 180]))

        story.append(Paragraph(
            "Dataset Columns",
            styles["SubHeading"],
        ))

        columns_data = [["Column Name", "Data Type", "Missing Values"]]

        for column in dataset.columns:
            columns_data.append([
                str(column),
                str(dataset[column].dtype),
                str(dataset[column].isna().sum()),
            ])

        story.append(create_table(columns_data, widths=[200, 100, 100]))

    else:
        story.append(Paragraph(
            "Dataset details were not available in the current session.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------

    story.append(Paragraph(
        "3. Data Quality and Preparation",
        styles["SectionHeading"],
    ))

    if isinstance(dataset, pd.DataFrame):

        missing = int(dataset.isna().sum().sum())
        duplicates = int(dataset.duplicated().sum())

        story.append(Paragraph(
            f"The dataset contains <b>{missing}</b> missing cells and "
            f"<b>{duplicates}</b> duplicate rows. These values describe "
            "the available dataset at report generation time.",
            styles["ReportBody"],
        ))

        if missing > 0:
            story.append(Paragraph(
                "Missing values may affect model training. Their treatment "
                "should be checked in the data-cleaning and preprocessing "
                "steps before interpreting the results.",
                styles["ReportBody"],
            ))
        else:
            story.append(Paragraph(
                "No missing cells were detected in the dataset currently "
                "stored in the session.",
                styles["ReportBody"],
            ))

        if duplicates > 0:
            story.append(Paragraph(
                "Duplicate rows were detected. Their removal or retention "
                "should depend on whether they represent repeated records "
                "or valid repeated observations.",
                styles["ReportBody"],
            ))

    story.append(Paragraph(
        "Preprocessing",
        styles["SubHeading"],
    ))

    if preprocessor is not None:
        story.append(Paragraph(
            "A preprocessing object is available in the session. "
            "The pipeline may include numerical scaling, categorical "
            "encoding, or other transformations. The exact transformations "
            "depend on the configured preprocessing workflow.",
            styles["ReportBody"],
        ))
    else:
        story.append(Paragraph(
            "No fitted preprocessing object was found in the session.",
            styles["ReportBody"],
        ))

    if X_train is not None and X_test is not None:
        story.append(Paragraph(
            f"Training feature matrix shape: {getattr(X_train, 'shape', 'N/A')}. "
            f"Testing feature matrix shape: {getattr(X_test, 'shape', 'N/A')}. "
            "The training set is used to fit the model, while the testing "
            "set is used to estimate performance on unseen records.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # BASELINE MODEL COMPARISON
    # --------------------------------------------------

    story.append(Paragraph(
        "4. Baseline Model Training and Comparison",
        styles["SectionHeading"],
    ))

    if isinstance(phase6_results, pd.DataFrame) and not phase6_results.empty:

        story.append(Paragraph(
            "Multiple baseline algorithms were evaluated using the "
            "configured training workflow. The following table summarizes "
            "the recorded comparison results.",
            styles["ReportBody"],
        ))

        story.append(create_table(
            dataframe_to_table(phase6_results),
        ))

        story.append(Paragraph(
            f"The best baseline model recorded by the application was "
            f"<b>{safe_value(phase6_best_model_name)}</b>. "
            "This selection follows the metric and ranking logic "
            "implemented in the existing training phase.",
            styles["ReportBody"],
        ))

    else:
        story.append(Paragraph(
            "Baseline model comparison results were not found. "
            "Run Phase 6 before generating a complete report.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # OPTUNA
    # --------------------------------------------------

    story.append(Paragraph(
        "5. Hyperparameter Optimization",
        styles["SectionHeading"],
    ))

    if phase7_metrics:

        story.append(Paragraph(
            "Hyperparameter optimization was performed using the recorded "
            "Phase 7 results. The goal of optimization is to identify "
            "parameter configurations that improve the model's performance "
            "during the optimization process.",
            styles["ReportBody"],
        ))

        if isinstance(phase7_metrics, dict):
            tuning_data = [["Metric", "Value"]]

            for key, value in phase7_metrics.items():
                tuning_data.append([str(key), safe_value(value)])

            story.append(create_table(tuning_data, widths=[220, 180]))

        if phase7_best_params:
            story.append(Paragraph(
                "Best Parameters",
                styles["SubHeading"],
            ))

            story.append(Paragraph(
                safe_value(json.dumps(phase7_best_params, indent=2, default=str)),
                styles["ReportBody"],
            ))

    else:
        story.append(Paragraph(
            "Optuna results were not found in the current session. "
            "This section can be completed after Phase 7 is run.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # AUTOML RESULTS
    # --------------------------------------------------

    story.append(Paragraph(
        "6. Automated Model Selection",
        styles["SectionHeading"],
    ))

    story.append(Paragraph(
        f"The AutoML workflow selected "
        f"<b>{safe_value(phase9_best_model_name)}</b> based on the "
        "configured model selection and evaluation process.",
        styles["ReportBody"],
    ))

    if isinstance(phase9_metrics, dict) and phase9_metrics:

        automl_data = [["Metric", "Value", "Interpretation"]]

        for key, value in phase9_metrics.items():
            automl_data.append([
                str(key),
                safe_value(value),
                explain_metric(key, value, task_type),
            ])

        story.append(create_table(automl_data))

    else:
        story.append(Paragraph(
            "Detailed AutoML evaluation metrics were not available "
            "in the current session.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # MODEL RANKING
    # --------------------------------------------------

    story.append(Paragraph(
        "7. Final Model Ranking",
        styles["SectionHeading"],
    ))

    if isinstance(phase10_results, pd.DataFrame) and not phase10_results.empty:

        story.append(Paragraph(
            "The following table contains the model ranking recorded "
            "by Phase 10. Ranking is based on the metrics and selection "
            "rules configured in the application.",
            styles["ReportBody"],
        ))

        story.append(create_table(
            dataframe_to_table(phase10_results),
        ))

    else:
        story.append(Paragraph(
            "Final model ranking results were not available.",
            styles["ReportBody"],
        ))

    if regression_comparison is not None:
        story.append(Paragraph(
            "Model Performance Comparison",
            styles["SubHeading"],
        ))

        story.append(Paragraph(
            f"AutoML CV RMSE: {automl_cv_rmse:.4f}",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            f"Baseline CV RMSE: {baseline_cv_rmse:.4f}",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            f"CV RMSE Difference: {regression_comparison['difference']:.4f}",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            regression_comparison["interpretation"],
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # INTERPRETATION
    # --------------------------------------------------

    story.append(Paragraph(
        "8. Understanding the Results",
        styles["SectionHeading"],
    ))

    if task_type == "Classification":

        story.append(Paragraph(
            "Classification predicts a category or class. For example, "
            "a model might predict whether a customer will leave a service "
            "or whether an email is spam.",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            "Accuracy measures overall correct predictions. Precision "
            "measures how reliable positive predictions are. Recall "
            "measures how many actual positive cases are detected. "
            "F1-score balances precision and recall. ROC-AUC measures "
            "how well the model separates classes across thresholds.",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            "When classes are imbalanced, accuracy alone may give a "
            "misleading impression. Precision, recall, F1-score, the "
            "confusion matrix, and class-specific performance should "
            "also be reviewed.",
            styles["ReportBody"],
        ))

    else:

        story.append(Paragraph(
            "Regression predicts a numerical value. Examples include "
            "predicting sales, prices, demand, or measured quantities.",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            "MAE measures the average absolute prediction error. RMSE "
            "penalizes large errors more strongly. R² describes how much "
            "target variation is explained by the model relative to a "
            "simple mean-prediction baseline.",
            styles["ReportBody"],
        ))

        story.append(Paragraph(
            "Lower MAE and RMSE are generally preferable. Higher R² is "
            "generally preferable, but negative R² means the model "
            "performed worse than predicting the mean on the evaluation set.",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # LIMITATIONS
    # --------------------------------------------------

    story.append(Paragraph(
        "9. Limitations and Reliability",
        styles["SectionHeading"],
    ))

    limitations = [
        "Evaluation metrics describe the available evaluation dataset "
        "and may not represent future real-world performance.",

        "Model performance can change when incoming data differs from "
        "the training dataset.",

        "A strong score does not establish causation or prove that the "
        "model is suitable for every operational use.",

        "Data leakage, poor data quality, class imbalance, and "
        "inappropriate evaluation methods can produce misleading results.",

        "The model should be validated against the actual business or "
        "scientific objective before deployment.",
    ]

    for item in limitations:
        story.append(Paragraph(
            f"• {item}",
            styles["ReportBody"],
        ))

    # --------------------------------------------------
    # CONCLUSION
    # --------------------------------------------------

    story.append(Paragraph(
        "10. Conclusion and Recommendations",
        styles["SectionHeading"],
    ))

    story.append(Paragraph(
        "ML AutoPilot provides a structured workflow for data analysis, "
        "preprocessing, model training, optimization, evaluation, and "
        "model selection. The results in this report summarize the "
        "workflow completed during the current session.",
        styles["ReportBody"],
    ))

    recommendations = [
        "Review the selected model's errors and performance across relevant groups.",
        "Validate the model on additional unseen data where possible.",
        "Confirm that the evaluation metric matches the real problem objective.",
        "Document the data source, target definition, and any assumptions.",
        "Monitor the model after deployment for data drift and performance changes.",
    ]

    for item in recommendations:
        story.append(Paragraph(
            f"• {item}",
            styles["ReportBody"],
        ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "Generated automatically by ML AutoPilot",
        styles["Italic"],
    ))

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    def add_footer(canvas, doc):
        canvas.saveState()

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))

        canvas.drawString(
            45,
            25,
            "ML AutoPilot | Automated Machine Learning Report",
        )

        canvas.drawRightString(
            A4[0] - 45,
            25,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=add_footer,
        onLaterPages=add_footer,
    )

    buffer.seek(0)

    return buffer
