# Project 3: Scholarship Eligibility Prediction

## Objective
Predict whether a student is eligible for a merit-based scholarship using
academic, financial, and extracurricular features with PySpark and a
Decision Tree classifier.

## Dataset
`dataset/students.csv` contains the uploaded 1,500-row dataset.

Columns:
- `student_id`: student identifier (not used as a model feature)
- `age`
- `gender`
- `family_income`
- `gpa`
- `attendance`
- `extracurriculars`
- `volunteer_hours`
- `entrance_score`
- `eligibility`: target label (`Yes` / `No`)

The dataset is synthetic educational data. It is not real student data or an
official scholarship policy.

## Tasks implemented
The Spark training workflow in `src/scholarship_prediction.py`:
1. Reads CSV data into a Spark DataFrame.
2. Inspects and imputes missing numeric values (including GPA).
3. Encodes `gender` and `extracurriculars`.
4. Standardizes numeric features.
5. Trains a Decision Tree classifier.
6. Evaluates accuracy, precision, and recall. Precision/recall are reported
   specifically for the positive class `eligibility = Yes`.
7. Prints the learned tree and saves the complete Spark ML pipeline.

The Streamlit dashboard loads the separately provided scikit-learn fallback
model (`output/scholarship_decision_tree_sklearn.joblib`) and its saved
holdout metrics. It provides the validation dashboard, individual predictions,
batch CSV scoring, and dataset exploration. It does **not** load or run the
Spark model. The two model artifacts must not be described as the same model.

## Run the Streamlit app
Use Python 3.11 or newer, install the dashboard dependencies, and launch from
this project directory:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

For Streamlit Community Cloud, publish this project to a GitHub repository,
then select `streamlit_app.py` as the app's entry point. The root
`requirements.txt` contains the dashboard dependencies. Keep the `dataset/`
and `output/` files alongside the app.

## Windows setup (PowerShell)
Use Python 3.10 or 3.11 for a straightforward PySpark setup.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-spark.txt
python src\scholarship_prediction.py
```

If Python 3.11 is not installed, install it first or use another supported
Python version compatible with your installed PySpark release.

## Output
The trained model pipeline is saved to:
`output/scholarship_decision_tree`

The script prints the dataset schema, missing-value counts, sample predictions,
accuracy, eligible-class precision/recall, confusion matrix, and tree structure.
The checked-in scikit-learn fallback metrics are in
`output/training_metrics.json`; they are not Spark evaluation results.
