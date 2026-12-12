from spark_setup import get_spark
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator


def main() -> None:
    spark = get_spark("Task3_CreditApproval")

    data = [
        (1, 50000, 700, "Employed", 1),
        (2, 20000, 600, "Unemployed", 0),
        (3, 80000, 750, "Employed", 1),
        (4, 30000, 620, "Employed", 0),
        (5, 120000, 800, "Employed", 1),
        (6, 15000, 550, "Unemployed", 0),
        (7, 45000, 680, "Employed", 1),
        (8, 25000, 590, "Unemployed", 0),
        (9, 60000, 720, "Employed", 1),
        (10, 35000, 640, "Employed", 0),
    ]
    columns = ["client_id", "income", "credit_score", "status", "approved"]
    df_credit = spark.createDataFrame(data, columns)

    train_df, test_df = df_credit.randomSplit([0.7, 0.3], seed=42)

    print("=== Train ===")
    train_df.show()
    print("=== Test ===")
    test_df.show()

    indexer = StringIndexer(inputCol="status", outputCol="status_idx")
    assembler = VectorAssembler(
        inputCols=["income", "credit_score", "status_idx"],
        outputCol="features",
    )
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="approved",
        maxIter=10,
    )

    pipeline = Pipeline(stages=[indexer, assembler, lr])
    pipeline_model = pipeline.fit(train_df)

    predictions = pipeline_model.transform(test_df)

    print("=== Предсказания (колонки предсказаний) ===")
    predictions.select(
        "client_id",
        "income",
        "credit_score",
        "status",
        "approved",
        "probability",
        "prediction",
    ).show(truncate=False)

    evaluator = BinaryClassificationEvaluator(
        labelCol="approved",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    roc_auc = evaluator.evaluate(predictions)
    print(f"ROC AUC: {roc_auc}")

    spark.stop()


if __name__ == "__main__":
    main()
