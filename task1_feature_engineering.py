from spark_setup import get_spark
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler


def main() -> None:
    spark = get_spark("Task1_FeatureEngineering")

    data = [
        (1, "Toyota", 2015, 12000, 1.6),
        (2, "Ford", 2018, 45000, 2.0),
        (3, "Toyota", 2020, 80000, 2.5),
        (4, "Nissan", 2012, 8000, 1.5),
        (5, "Ford", 2019, 50000, 2.0),
        (6, "BMW", 2021, 150000, 3.0),
        (7, "Nissan", 2016, 20000, 1.6),
    ]
    columns = ["id", "brand", "year", "price", "engine_vol"]
    df_cars = spark.createDataFrame(data, columns)

    print("=== Исходные данные ===")
    df_cars.show()

    indexer = StringIndexer(inputCol="brand", outputCol="brand_idx")
    df_indexed = indexer.fit(df_cars).transform(df_cars)

    print("=== После StringIndexer (brand_idx) ===")
    df_indexed.select("id", "brand", "brand_idx", "year", "engine_vol", "price").show()

    assembler = VectorAssembler(
        inputCols=["brand_idx", "year", "engine_vol"],
        outputCol="raw_features",
    )
    df_assembled = assembler.transform(df_indexed)

    print("=== После VectorAssembler (raw_features) ===")
    df_assembled.select("id", "raw_features", "price").show(truncate=False)

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True,
    )
    df_scaled = scaler.fit(df_assembled).transform(df_assembled)

    print("=== Итог: id, price, scaled_features ===")
    df_scaled.select("id", "price", "scaled_features").show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
