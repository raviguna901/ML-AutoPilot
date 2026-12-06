<div align="center">

# 🚀 ML AutoPilot

### An End-to-End Automated Machine Learning Platform

**Turn raw tabular data into evaluated, tuned, and deployable machine-learning pipelines — through an interactive Streamlit workflow.**

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Optuna](https://img.shields.io/badge/Tuning-Optuna-2496ED)](https://optuna.org/)
[![Status](https://img.shields.io/badge/Status-Portfolio%20Project-informational)]()

[🌐 Live Demo](https://ml-autopilot-bkgbpdj2yk-raviguna901.streamlit.app/) · [💻 GitHub Repository](https://github.com/raviguna901/ML-AutoPilot.git)

</div>

---

## 📌 Overview

**ML AutoPilot** is an interactive, end-to-end machine-learning application designed to simplify the workflow of building models from tabular datasets. Instead of manually running disconnected scripts for data exploration, cleaning, preprocessing, model training, and evaluation, users can move through a structured workflow in one application.

The platform helps users understand their data, prepare it for modeling, compare machine-learning algorithms, tune selected models, evaluate results, and export a reusable prediction pipeline.

> **Project goal:** make a repeatable ML workflow easier to execute and understand—while keeping the user involved in key data and modeling decisions.

## ✨ Key Features

- **Dataset ingestion:** Upload a tabular CSV dataset and inspect its structure.
- **Data validation:** Review dataset quality and column information before modeling.
- **Exploratory Data Analysis (EDA):** Univariate, bivariate, multivariate, outlier, and statistical analysis.
- **Data cleaning:** Handle missing values, duplicate records, data types, and outliers.
- **Preprocessing workflow:** Identify feature types, encode categorical columns, scale numeric features, and split data into training and testing sets.
- **Baseline model comparison:** Train and compare supported classification or regression algorithms.
- **Hyperparameter optimization:** Use Optuna-based search with cross-validation to explore model configurations.
- **Detailed evaluation:** Review task-appropriate metrics, classification reports, confusion matrices, ROC analysis, and regression diagnostic plots.
- **Leakage-aware AutoML pipeline:** Keep preprocessing and model fitting together in a pipeline so transformations can be fitted within training folds.
- **Model ranking:** Compare model results and identify high-performing candidates.
- **Model export and prediction:** Save the trained preprocessing-plus-model pipeline, upload unseen data, generate predictions, and download the results.

## 🧭 ML Workflow: From Data to Predictions

The application is organized into 11 phases. Follow them in order for a complete workflow, or revisit earlier phases when you need to make changes.

| Phase | What happens | Why it matters |
|---|---|---|
| **1. Dataset Upload** | Upload your dataset and inspect its contents | Start with the data you want to analyze |
| **2. Data Validation** | Check dataset structure and basic data quality | Catch potential issues before analysis |
| **3. Exploratory Data Analysis** | Explore distributions, relationships, outliers, and statistics | Understand patterns and potential data problems |
| **4. Data Cleaning** | Address missing values, duplicates, data types, and outliers | Improve consistency and prepare usable data |
| **5. Preprocessing** | Identify features/target, encode, scale, and split data | Convert raw data into model-ready inputs |
| **6. Baseline Training** | Train several candidate models and compare metrics | Establish a benchmark before tuning |
| **7. Optuna Tuning** | Search for better hyperparameter combinations using cross-validation | Improve candidate model performance |
| **8. Model Evaluation** | Inspect metrics and diagnostic visualizations | Understand model quality beyond a single score |
| **9. AutoML Pipeline** | Build and evaluate a complete preprocessing-and-model pipeline | Reduce preprocessing/model mismatch and support reuse |
| **10. Model Ranking** | Compare candidates and rank them using the selected task metric | Make model selection easier and more transparent |
| **11. Save & Predict** | Export the pipeline, upload unseen records, and download predictions | Apply the trained workflow to new data |

### Typical workflow

```mermaid
flowchart TD
    A[Upload Dataset] --> B[Validate Data]
    B --> C[Explore Data: EDA]
    C --> D[Clean Data]
    D --> E[Preprocess & Split]
    E --> F[Baseline Model Comparison]
    F --> G[Optuna Hyperparameter Tuning]
    G --> H[Detailed Evaluation]
    H --> I[Leakage-Aware AutoML Pipeline]
    I --> J[Model Ranking]
    J --> K[Export Pipeline]
    K --> L[Upload Unseen Data]
    L --> M[Generate & Download Predictions]
```

## 🛠️ Technology Stack

| Technology | Role |
|---|---|
| **Python** | Core language for data processing and machine learning |
| **Streamlit** | Interactive web application and workflow interface |
| **Pandas / NumPy** | Data manipulation and numerical operations |
| **Scikit-learn** | Preprocessing, model training, pipelines, cross-validation, and evaluation |
| **Optuna** | Hyperparameter optimization |
| **Plotly** | Interactive charts and visualizations |
| **Joblib / Pickle** | Model pipeline serialization and export |

## 🧠 Modeling & Evaluation

The platform supports common supervised-learning workflows and compares multiple model families.

**Classification examples**
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Support Vector Classifier (SVC)
- K-Nearest Neighbors (KNN)

**Regression examples**
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- Support Vector Regression (SVR)
- K-Nearest Neighbors Regressor

**Metrics depend on the task:**

| Classification | Regression |
|---|---|
| Accuracy | R² |
| Weighted Precision | MAE |
| Weighted Recall | RMSE |
| Weighted F1-score |  |
| ROC-AUC (where applicable) |  |

The best metric depends on the dataset and business objective. For imbalanced classification, accuracy alone can be misleading; precision, recall, F1, and ROC-AUC should also be considered.

## 🔬 Important Engineering Decisions

### 1. Separate training and testing data
The workflow splits the dataset so the model can be evaluated on data it did not train on.

### 2. Fit preprocessing on training data
In the preprocessing workflow, transformations are fitted on the training set and then applied to the test set. This helps prevent information from the test set influencing the preprocessing fit.

### 3. Use a complete pipeline for reusable predictions
The AutoML workflow combines preprocessing and the estimator into a single pipeline. This is important because new data must receive the same transformations used during training.

### 4. Use cross-validation during tuning
Hyperparameter search evaluates candidate configurations across folds rather than relying on a single training score. Final performance should still be judged on held-out data.

> **Important:** A high test score does not automatically mean a model will perform equally well in production. Dataset quality, leakage, class imbalance, distribution changes, and the choice of evaluation metric all affect reliability.

## 🖥️ Run Locally

### Prerequisites

- Python **3.12** recommended for the development environment
- Git
- A terminal / command prompt
- A modern web browser

### Step 1 — Clone the repository

```bash
git clone https://github.com/raviguna901/ML-AutoPilot.git
cd ML-AutoPilot
```

### Step 2 — Create a virtual environment

**macOS / Linux**
```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Windows**
```powershell
py -3.12 -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Launch the Streamlit application

Run this command from the repository root:

```bash
PYTHONPATH=. streamlit run app/app.py
```

If your shell or operating system does not support the `PYTHONPATH=.` syntax, use:

```bash
python -m streamlit run app/app.py
```

### Step 5 — Open the application

Streamlit will display a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open the URL in your browser, upload a dataset, and begin the workflow.

## 📂 Project Structure

```text
ML-AutoPilot/
│
├── app/
│   └── app.py                     # Streamlit application entry point
│
├── src/
│   ├── data/
│   │   └── loader.py              # Dataset loading and validation helpers
│   │
│   ├── eda/
│   │   ├── univariate.py           # Single-variable analysis
│   │   ├── bivariate.py             # Two-variable analysis
│   │   ├── multivariate.py           # Multi-variable exploration
│   │   ├── outliers.py               # Outlier analysis
│   │   └── statistical.py             # Statistical summaries/tests
│   │
│   ├── cleaning/                   # Data-cleaning modules
│   │
│   └── training/
│       ├── model_trainer.py          # Baseline model training/comparison
│       ├── optuna_tuning.py          # Hyperparameter optimization
│       └── automl_pipeline.py        # End-to-end ML pipeline
│
├── tests/                           # Automated tests
├── requirements.txt                 # Python dependencies
├── .streamlit/                      # Streamlit configuration (if present)
└── README.md                         # Project documentation
```

*The structure above highlights the main modules. Additional files and folders may exist in the repository.*

## 🌐 Live Application

Try the deployed version:

**[Launch ML AutoPilot on Streamlit Cloud →](https://ml-autopilot-bkgbpdj2yk-raviguna901.streamlit.app/)**

For best results, use a clean CSV dataset with a clearly identified target column and enough rows to support a meaningful train/test split and cross-validation.

## 📸 Screenshots & Demo

Add screenshots or a short GIF here to help visitors quickly understand the application.

Suggested screenshots:
1. Main dashboard and 11-phase workflow
2. EDA visualization panel
3. Baseline model comparison table
4. Optuna tuning results
5. AutoML pipeline evaluation
6. Prediction output and download controls

Example repository layout for screenshots:

```text
assets/
└── screenshots/
    ├── dashboard.png
    ├── eda.png
    ├── model-comparison.png
    ├── automl-results.png
    └── predictions.png
```

Then embed them in this README using relative paths, for example:

```markdown
![ML AutoPilot Dashboard](assets/screenshots/dashboard.png)
```

## 🎯 What This Project Demonstrates

- Designing a multi-step data science application rather than a single training script
- Building modular Python code for data loading, EDA, cleaning, preprocessing, and training
- Comparing multiple machine-learning algorithms using task-specific metrics
- Applying hyperparameter optimization with cross-validation
- Using Scikit-learn pipelines to make preprocessing and prediction reproducible
- Creating an interactive ML interface with Streamlit
- Exporting a complete trained pipeline for inference on unseen data
- Deploying a Python application to Streamlit Cloud

## 🔭 Future Improvements

Potential next steps:
- Add dataset and model experiment history
- Improve runtime controls for large datasets and expensive tuning jobs
- Add explainability tools such as SHAP or permutation importance
- Add stronger data-drift and prediction monitoring
- Expand automated tests and model validation checks
- Add downloadable experiment reports and model cards

## 👨‍💻 Author

**Ravi Guna**

- GitHub: [@raviguna901](https://github.com/raviguna901)
- Project Repository: [ML-AutoPilot](https://github.com/raviguna901/ML-AutoPilot)
- Live Demo: [Streamlit Cloud](https://ml-autopilot-bkgbpdj2yk-raviguna901.streamlit.app/)

## 📄 License

No license is specified here. Add a `LICENSE` file to the repository before presenting the project as open source. Without a license, users should not assume they have permission to reuse, modify, or redistribute the code.

---

<div align="center">

**Built to make the machine-learning workflow more structured, understandable, and reusable.**

⭐ If you find this project useful, consider starring the repository.

</div>
