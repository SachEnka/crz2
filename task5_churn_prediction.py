from spark_setup import get_spark
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator


def main() -> None:
    spark = get_spark("ChurnPredictionTask")

    data = [
        (1, 45, "Month-to-month", 75.5, 1),
        (2, 60, "One year", 105.2, 0),
        (3, 22, "Month-to-month", 55.0, 1),
        (4, 30, "Two year", 20.5, 0),
        (5, 55, "One year", 90.0, 0),
        (6, 40, "Month-to-month", 85.5, 1),
        (7, 28, "Two year", 25.0, 0),
        (8, 65, "Month-to-month", 100.5, 1),
        (9, 50, "One year", 60.5, 0),
        (10, 35, "Two year", 30.0, 0),
        (11, 42, "Month-to-month", 80.0, 1),
        (12, 58, "One year", 95.0, 0),
        (13, 25, "Month-to-month", 50.0, 1),
        (14, 32, "Two year", 22.5, 0),
        (15, 52, "One year", 88.0, 0),
        (16, 38, "Month-to-month", 82.0, 1),
        (17, 29, "Two year", 26.0, 0),
        (18, 62, "Month-to-month", 98.0, 1),
        (19, 48, "One year", 65.0, 0),
        (20, 36, "Two year", 32.0, 0),
    ]
    columns = ["client_id", "age", "contract_type", "monthly_charges", "churn"]
    df_churn = spark.createDataFrame(data, columns)

    train_df, test_df = df_churn.randomSplit([0.7, 0.3], seed=42)

    print("=== Train ===")
    train_df.show()
    print("=== Test ===")
    test_df.show()

    indexer = StringIndexer(inputCol="contract_type", outputCol="contract_type_idx")
    assembler = VectorAssembler(
        inputCols=["age", "contract_type_idx", "monthly_charges"],
        outputCol="features",
    )

    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="churn",
        maxIter=10,
        seed=42,
    )
    pipeline = Pipeline(stages=[indexer, assembler, gbt])
    pipeline_model = pipeline.fit(train_df)

    predictions = pipeline_model.transform(test_df)

    print("=== Предсказания: client_id, probability, prediction ===")
    predictions.select("client_id", "probability", "prediction").show(truncate=False)

    evaluator = BinaryClassificationEvaluator(
        labelCol="churn",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    roc_auc = evaluator.evaluate(predictions)
    print(f"ROC AUC: {roc_auc}")

    spark.stop()


if __name__ == "__main__":
    main()
