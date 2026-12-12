from spark_setup import get_spark
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


def main() -> None:
    spark = get_spark("Task2_LinearRegression")

    data = [
        (1, 2010, 150000, 1.6, 5000),
        (2, 2015, 80000, 2.0, 12000),
        (3, 2018, 40000, 1.5, 18000),
        (4, 2020, 15000, 2.5, 30000),
        (5, 2012, 120000, 1.6, 7500),
        (6, 2022, 5000, 3.0, 50000),
        (7, 2016, 60000, 2.0, 15000),
        (8, 2019, 30000, 2.5, 25000),
    ]
    columns = ["id", "year", "mileage", "engine_vol", "price"]
    df_reg = spark.createDataFrame(data, columns)

    train_df, test_df = df_reg.randomSplit([0.7, 0.3], seed=42)

    print("=== Train ===")
    train_df.show()
    print("=== Test ===")
    test_df.show()

    assembler = VectorAssembler(
        inputCols=["year", "mileage", "engine_vol"],
        outputCol="features",
    )
    train_vec = assembler.transform(train_df)
    test_vec = assembler.transform(test_df)

    lr = LinearRegression(featuresCol="features", labelCol="price")
    model = lr.fit(train_vec)

    print("=== Параметры модели ===")
    print(f"coefficients (year, mileage, engine_vol): {model.coefficients}")
    print(f"intercept: {model.intercept}")

    predictions = model.transform(test_vec)
    print("=== Предсказания на test ===")
    predictions.select("id", "price", "prediction").show()

    evaluator = RegressionEvaluator(
        labelCol="price",
        predictionCol="prediction",
        metricName="r2",
    )
    r2 = evaluator.evaluate(predictions)
    print(f"R² на тестовой выборке: {r2}")

    spark.stop()


if __name__ == "__main__":
    main()
