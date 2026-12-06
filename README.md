# ML AutoPilot – Automated Machine Learning Platform

An interactive AutoML platform built with Python and Streamlit that automates the machine learning workflow, from dataset upload and exploratory analysis to model training, hyperparameter optimization, evaluation, ranking, and prediction.

## Features

- CSV dataset upload and validation
- Exploratory Data Analysis (EDA)
  - Univariate analysis
  - Bivariate analysis
  - Multivariate analysis
  - Outlier detection
  - Statistical analysis
- Data cleaning
  - Missing value handling
  - Duplicate removal
  - Data type correction
  - Outlier treatment
- Data preprocessing
  - Numerical and categorical feature identification
  - Encoding and scaling
  - Train-test split
- Baseline model comparison
- Optuna hyperparameter tuning
- Model evaluation and visualization
- Leakage-safe AutoML pipeline
- Automatic model ranking
- Model and pipeline export
- CSV-based prediction interface
- Downloadable prediction results

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Optuna
- Joblib

## Installation

Clone the repository:

```bash
git clone https://github.com/raviguna901/ML-AutoPilot.git
cd ML-AutoPilot
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
PYTHONPATH=. streamlit run app/app.py
```

## Workflow

1. Upload and validate a dataset.
2. Explore the dataset using EDA.
3. Clean and prepare the data.
4. Perform preprocessing and train-test split.
5. Compare baseline machine learning models.
6. Tune model hyperparameters using Optuna.
7. Evaluate model performance.
8. Run the leakage-safe AutoML pipeline.
9. Rank model results.
10. Download the trained pipeline.
11. Upload new data and generate predictions.

## Project Status

Development completed through Phase 11.

End-to-end testing and final validation are pending.

## Author

Ravikiran

GitHub: https://github.com/raviguna901
