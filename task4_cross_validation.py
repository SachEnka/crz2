from spark_setup import get_spark
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.evaluation import BinaryClassificationEvaluator


def main() -> None:
    spark = get_spark("Task4_CrossValidation")

    data = [
        (1, 7.4, 0.70, 0.0, 9.4, 0),
        (2, 7.8, 0.88, 0.0, 9.8, 0),
        (3, 7.8, 0.76, 0.04, 9.8, 1),
        (4, 11.2, 0.28, 0.56, 9.8, 1),
        (5, 7.4, 0.70, 0.0, 9.4, 0),
        (6, 7.4, 0.66, 0.0, 9.4, 0),
        (7, 7.9, 0.60, 0.06, 9.4, 1),
        (8, 7.3, 0.65, 0.0, 10.0, 1),
        (9, 7.8, 0.58, 0.02, 9.5, 1),
        (10, 7.5, 0.50, 0.36, 10.5, 1),
        (11, 6.7, 0.58, 0.08, 9.2, 0),
        (12, 7.5, 0.50, 0.36, 10.5, 1),
    ]
    columns = ["id", "acidity", "volatile_acidity", "citric_acid", "alcohol", "quality"]
    df_wine = spark.createDataFrame(data, columns)

    train_df, test_df = df_wine.randomSplit([0.7, 0.3], seed=42)

    print("=== Train ===")
    train_df.show()
    print("=== Test ===")
    test_df.show()

    assembler = VectorAssembler(
        inputCols=["acidity", "volatile_acidity", "citric_acid", "alcohol"],
        outputCol="features",
    )
    train_vec = assembler.transform(train_df)
    test_vec = assembler.transform(test_df)

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="quality",
        seed=42,
    )
    param_grid = (
        ParamGridBuilder()
        .addGrid(rf.maxDepth, [2, 4])
        .addGrid(rf.numTrees, [5, 10])
        .build()
    )

    evaluator = BinaryClassificationEvaluator(
        labelCol="quality",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=2,
        seed=42,
    )
    cv_model = cv.fit(train_vec)

    best_model = cv_model.bestModel
    print("=== Лучшие параметры ===")
    print(f"numTrees (getNumTrees): {best_model.getNumTrees}")
    print(f"maxDepth (getOrDefault): {best_model.getOrDefault('maxDepth')}")

    predictions = best_model.transform(test_vec)
    test_auc = evaluator.evaluate(predictions)
    print(f"ROC AUC на test: {test_auc}")
    predictions.select("id", "quality", "probability", "prediction").show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
