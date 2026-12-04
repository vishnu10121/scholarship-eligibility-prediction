"""Streamlit dashboard for the scholarship eligibility demonstration model."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "students.csv"
MODEL_PATH = PROJECT_ROOT / "output" / "scholarship_decision_tree_sklearn.joblib"
METRICS_PATH = PROJECT_ROOT / "output" / "training_metrics.json"

NUMERIC_FEATURES = (
    "age",
    "family_income",
    "gpa",
    "attendance",
    "volunteer_hours",
    "entrance_score",
)
CATEGORICAL_FEATURES = ("gender", "extracurriculars")
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

st.set_page_config(
    page_title="Scholarship Eligibility",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def load_students() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def show_asset_error(path: Path) -> None:
    st.error(f"Required project file not found: `{path}`.")
    st.info("Restore the project's dataset, model, and metrics files, then reload.")
    st.stop()


for asset_path in (DATA_PATH, MODEL_PATH, METRICS_PATH):
    if not asset_path.is_file():
        show_asset_error(asset_path)

students = load_students()
metrics = load_metrics()
model = load_model()

missing_features = [name for name in FEATURES if name not in students.columns]
if missing_features:
    st.error(f"The student dataset is missing required features: {missing_features}")
    st.stop()

st.title("🎓 Scholarship Eligibility Prediction")
st.markdown(
    "Explore the student dataset, review model validation, and estimate "
    "scholarship eligibility from academic, financial, and activity features."
)
st.warning(
    "Educational demonstration only. This app loads the bundled "
    "**scikit-learn** model and its saved holdout metrics. It is not an official "
    "scholarship policy or decision tool; the separate Spark training script "
    "is not used by this dashboard."
)

with st.sidebar:
    st.subheader("Project 3")
    st.caption("Scholarship Eligibility Prediction")
    st.caption(f"Dataset: {len(students):,} student records")
    st.caption("Model: Decision Tree classifier")

dashboard_tab, predict_tab, batch_tab, data_tab = st.tabs(
    ["Overview", "Predict a student", "Batch predictions", "Explore data"]
)

with dashboard_tab:
    st.subheader("Model validation")
    st.caption(
        f"Saved test-set results · {metrics['train_rows']:,} training rows · "
        f"{metrics['test_rows']:,} holdout rows"
    )

    with st.container(horizontal=True):
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}", border=True)
        st.metric(
            "Precision · eligible",
            f"{metrics['precision_eligible_yes']:.1%}",
            border=True,
        )
        st.metric(
            "Recall · eligible",
            f"{metrics['recall_eligible_yes']:.1%}",
            border=True,
        )
        st.metric("Students in dataset", f"{len(students):,}", border=True)

    chart_column, summary_column = st.columns(2)
    labels = metrics["confusion_matrix_labels"]
    matrix = metrics["confusion_matrix"]
    confusion = pd.DataFrame(
        matrix,
        index=[f"Actual: {label}" for label in labels],
        columns=[f"Predicted: {label}" for label in labels],
    )

    with chart_column:
        with st.container(border=True):
            st.markdown("**Predicted vs. actual awards**")
            st.caption("Holdout student counts, grouped by actual outcome.")
            st.bar_chart(confusion, x_label="Actual outcome", y_label="Students")

    with summary_column:
        with st.container(border=True):
            st.markdown("**Confusion matrix**")
            st.caption("Rows are actual outcomes; columns are model predictions.")
            st.dataframe(confusion, hide_index=False)

    st.subheader("Dataset at a glance")
    eligible_count = int((students["eligibility"] == "Yes").sum())
    ineligible_count = int((students["eligibility"] == "No").sum())
    with st.container(horizontal=True):
        st.metric("Eligible in dataset", f"{eligible_count:,}", border=True)
        st.metric("Not eligible in dataset", f"{ineligible_count:,}", border=True)
        st.metric("Features used", len(FEATURES), border=True)

with predict_tab:
    st.subheader("Estimate an individual student's eligibility")
    st.caption("Enter the student's profile. Missing feature values are imputed by the model pipeline.")

    with st.form("student_prediction_form"):
        first_row, second_row = st.columns(2)
        with first_row:
            age = st.number_input("Age", min_value=14, max_value=100, value=19)
            family_income = st.number_input(
                "Family income",
                min_value=0.0,
                value=float(students["family_income"].median()),
                step=1000.0,
                format="%.0f",
            )
            gpa = st.number_input(
                "GPA",
                min_value=0.0,
                max_value=10.0,
                value=float(students["gpa"].median()),
                step=0.01,
            )
            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(students["attendance"].median()),
                step=0.1,
            )
        with second_row:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            extracurriculars = st.selectbox("Extracurricular participation", ["Yes", "No"])
            volunteer_hours = st.number_input(
                "Volunteer hours",
                min_value=0.0,
                value=float(students["volunteer_hours"].median()),
                step=1.0,
            )
            entrance_score = st.number_input(
                "Entrance score",
                min_value=0.0,
                max_value=100.0,
                value=float(students["entrance_score"].median()),
                step=0.1,
            )
        submitted = st.form_submit_button(
            "Predict eligibility",
            type="primary",
            icon=":material/school:",
        )

    if submitted:
        student = pd.DataFrame(
            [
                {
                    "age": age,
                    "family_income": family_income,
                    "gpa": gpa,
                    "attendance": attendance,
                    "volunteer_hours": volunteer_hours,
                    "entrance_score": entrance_score,
                    "gender": gender,
                    "extracurriculars": extracurriculars,
                }
            ],
            columns=FEATURES,
        )
        prediction = model.predict(student)[0]
        probabilities = model.predict_proba(student)[0]
        eligible_index = list(model.classes_).index("Yes")

        if prediction == "Yes":
            st.success("Model estimate: **Eligible**")
        else:
            st.info("Model estimate: **Not eligible**")
        st.metric("Estimated eligible probability", f"{probabilities[eligible_index]:.1%}")
        st.caption("Probability is a model score, not a guarantee of an award.")

with batch_tab:
    st.subheader("Score a CSV of students")
    st.markdown(
        "Upload a CSV with the model's eight input columns. A `student_id` column "
        "is optional; an `eligibility` column, if present, is ignored."
    )
    st.code(", ".join(FEATURES), language="text")
    uploaded_file = st.file_uploader(
        "Choose a student CSV",
        type=["csv"],
        help="The uploaded file is processed in memory and is not saved by this app.",
    )

    if uploaded_file is not None:
        try:
            batch = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read the uploaded CSV: {error}")
        else:
            missing_columns = [name for name in FEATURES if name not in batch.columns]
            if missing_columns:
                st.error(f"CSV is missing required columns: {missing_columns}")
            elif batch.empty:
                st.error("The uploaded CSV contains no student rows.")
            else:
                batch_features = batch[FEATURES].copy()
                invalid_numeric = []
                for column in NUMERIC_FEATURES:
                    original = batch_features[column]
                    converted = pd.to_numeric(original, errors="coerce")
                    invalid_values = original.notna() & converted.isna()
                    if invalid_values.any():
                        invalid_numeric.append(column)
                    batch_features[column] = converted

                if invalid_numeric:
                    st.error(
                        "These numeric columns contain non-numeric values: "
                        f"{invalid_numeric}"
                    )
                else:
                    results = batch.copy()
                    results["predicted_eligibility"] = model.predict(batch_features)
                    probabilities = model.predict_proba(batch_features)
                    eligible_index = list(model.classes_).index("Yes")
                    results["eligible_probability"] = probabilities[:, eligible_index]

                    eligible_predictions = int((results["predicted_eligibility"] == "Yes").sum())
                    st.metric("Rows scored", f"{len(results):,}")
                    st.metric("Predicted eligible", f"{eligible_predictions:,}")
                    st.dataframe(results, hide_index=True)
                    st.download_button(
                        "Download predictions",
                        data=results.to_csv(index=False).encode("utf-8"),
                        file_name="scholarship_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )

with data_tab:
    st.subheader("Student dataset")
    target_filter = st.selectbox(
        "Filter by actual eligibility",
        ["All students", "Eligible", "Not eligible"],
    )
    filtered_students = students
    if target_filter == "Eligible":
        filtered_students = students[students["eligibility"] == "Yes"]
    elif target_filter == "Not eligible":
        filtered_students = students[students["eligibility"] == "No"]

    st.dataframe(filtered_students, hide_index=True)

    missing_values = students.isna().sum().rename("Missing values")
    missing_values = missing_values[missing_values > 0].to_frame()
    if missing_values.empty:
        st.success("No missing values in the dataset.")
    else:
        st.markdown("**Missing values before preprocessing**")
        st.dataframe(missing_values)

    with st.expander("Model preprocessing and limitations"):
        st.markdown(
            """
            - Numeric inputs are median-imputed and standardized.
            - Gender and extracurricular participation are imputed and one-hot encoded.
            - `student_id` is not used as a model feature.
            - The decision tree predicts the illustrative `eligibility` label.
            - Validation metrics shown on the Overview tab come from the saved 300-row
              holdout evaluation; they are not recalculated against the displayed dataset.
            - This bundled model was trained with scikit-learn. The separate
              `src/scholarship_prediction.py` implements the Apache Spark training workflow.
            - The dataset and labels are synthetic. Do not use this app to make actual
              scholarship or financial-aid decisions.
            """
        )
