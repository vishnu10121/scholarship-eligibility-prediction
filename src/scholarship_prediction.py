"""
Project 3: Scholarship Eligibility Prediction
Apache Spark (PySpark) + Decision Tree Classifier

Run from the project root:
    python src/scholarship_prediction.py

The dataset is synthetic educational data. Predictions are for demonstration,
not official scholarship decisions.
"""

from pathlib import Path
import sys

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, sum as spark_sum
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
)
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "students.csv"
MODEL_PATH = PROJECT_ROOT / "output" / "scholarship_decision_tree"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place students.csv inside the dataset folder."
        )

    spark = (
        SparkSession.builder
        .appName("ScholarshipEligibilityPrediction")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # TASK 1: Import student performance data into a Spark DataFrame.
        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(str(DATA_PATH))
        )

        print("\n========== 1. DATASET ==========")
        print(f"Rows: {df.count()} | Columns: {len(df.columns)}")
        df.printSchema()
        df.show(10, truncate=False)

        print("\n========== 2. MISSING VALUES ==========")
        for name in df.columns:
            missing = df.filter(col(name).isNull()).count()
            if missing:
                print(f"{name}: {missing} missing values")

        print("\nTarget distribution:")
        df.groupBy("eligibility").count().orderBy("eligibility").show()

        # Use all numeric student attributes from the uploaded CSV.
        # student_id is an identifier, not a predictive feature.
        numeric_cols = [
            "age",
            "family_income",
            "gpa",
            "attendance",
            "volunteer_hours",
            "entrance_score",
        ]

        categorical_cols = ["gender", "extracurriculars"]

        required_cols = numeric_cols + categorical_cols + ["eligibility"]
        missing_columns = [c for c in required_cols if c not in df.columns]
        if missing_columns:
            raise ValueError(f"Dataset is missing required columns: {missing_columns}")

        # TASK 2: Handle missing grades and standardize numeric fields.
        # Median imputation is fitted on training data inside the Pipeline.
        imputer = Imputer(
            inputCols=numeric_cols,
            outputCols=[f"{c}_imputed" for c in numeric_cols],
            strategy="median",
        )

        # TASK 3: Encode family-independent categorical fields.
        # family_income is numeric and is retained as a numeric feature.
        # Gender and extracurricular participation are indexed + one-hot encoded.
        gender_indexer = StringIndexer(
            inputCol="gender",
            outputCol="gender_index",
            handleInvalid="keep",
        )
        extracurricular_indexer = StringIndexer(
            inputCol="extracurriculars",
            outputCol="extracurricular_index",
            handleInvalid="keep",
        )

        encoder = OneHotEncoder(
            inputCols=["gender_index", "extracurricular_index"],
            outputCols=["gender_vector", "extracurricular_vector"],
            handleInvalid="keep",
        )

        numeric_assembler = VectorAssembler(
            inputCols=[f"{c}_imputed" for c in numeric_cols],
            outputCol="numeric_features",
            handleInvalid="keep",
        )

        scaler = StandardScaler(
            inputCol="numeric_features",
            outputCol="scaled_numeric_features",
            withMean=True,
            withStd=True,
        )

        feature_assembler = VectorAssembler(
            inputCols=[
                "scaled_numeric_features",
                "gender_vector",
                "extracurricular_vector",
            ],
            outputCol="features",
            handleInvalid="keep",
        )

        # Explicit target mapping: Yes = 1 (positive class), No = 0.
        # This makes precision and recall clearly refer to eligible students.
        prepared = df.withColumn(
            "label",
            when(col("eligibility") == "Yes", 1.0)
            .when(col("eligibility") == "No", 0.0)
            .otherwise(None),
        ).filter(col("label").isNotNull())

        # Split before fitting imputer/indexers/scaler to prevent test leakage.
        train_data, test_data = prepared.randomSplit([0.8, 0.2], seed=42)

        print("\n========== 3. TRAIN / TEST SPLIT ==========")
        print(f"Training rows: {train_data.count()}")
        print(f"Testing rows:  {test_data.count()}")

        # TASK 4: Build Decision Tree classifier.
        decision_tree = DecisionTreeClassifier(
            labelCol="label",
            featuresCol="features",
            maxDepth=5,
            minInstancesPerNode=5,
            seed=42,
        )

        pipeline = Pipeline(
            stages=[
                imputer,
                gender_indexer,
                extracurricular_indexer,
                encoder,
                numeric_assembler,
                scaler,
                feature_assembler,
                decision_tree,
            ]
        )

        print("\n========== 4. MODEL TRAINING ==========")
        model = pipeline.fit(train_data)
        print("Decision Tree training completed.")

        # TASK 5: Predict and evaluate.
        predictions = model.transform(test_data).cache()

        print("\n========== 5. SAMPLE PREDICTIONS ==========")
        predictions.select(
            "student_id",
            "eligibility",
            "prediction",
            "probability",
        ).show(15, truncate=False)

        accuracy_evaluator = MulticlassClassificationEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName="accuracy",
        )
        accuracy = accuracy_evaluator.evaluate(predictions)

        # Positive class is eligibility = Yes (label 1).
        counts = predictions.agg(
            # TP: actual Yes, predicted Yes
            spark_sum(
                when((col("label") == 1.0) & (col("prediction") == 1.0), 1).otherwise(0)
            ).alias("tp"),
            # FP: actual No, predicted Yes
            spark_sum(
                when((col("label") == 0.0) & (col("prediction") == 1.0), 1).otherwise(0)
            ).alias("fp"),
            # FN: actual Yes, predicted No
            spark_sum(
                when((col("label") == 1.0) & (col("prediction") == 0.0), 1).otherwise(0)
            ).alias("fn"),
            # TN: actual No, predicted No
            spark_sum(
                when((col("label") == 0.0) & (col("prediction") == 0.0), 1).otherwise(0)
            ).alias("tn"),
        ).first()

        tp = counts["tp"] or 0
        fp = counts["fp"] or 0
        fn = counts["fn"] or 0
        tn = counts["tn"] or 0

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        print("\n========== 6. MODEL EVALUATION ==========")
        print(f"Accuracy (overall):          {accuracy:.4f}")
        print(f"Precision (eligible = Yes):  {precision:.4f}")
        print(f"Recall (eligible = Yes):     {recall:.4f}")
        print("\nConfusion matrix counts:")
        print(f"True Positives (Yes -> Yes): {tp}")
        print(f"False Positives (No -> Yes): {fp}")
        print(f"False Negatives (Yes -> No): {fn}")
        print(f"True Negatives (No -> No):   {tn}")

        print("\n========== 7. DECISION TREE ==========")
        tree_model = model.stages[-1]
        print(tree_model.toDebugString)

        # Save the complete preprocessing + model pipeline.
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.write().overwrite().save(str(MODEL_PATH))
        print(f"\nSaved trained pipeline to: {MODEL_PATH}")

        predictions.unpersist()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
