# Spark MLlib — самостоятельная работа

Решение пяти заданий по **Apache Spark MLlib**: подготовка признаков, регрессия, классификация, подбор гиперпараметров и прогноз оттока.

## Содержание

| № | Файл | Тема |
|---|------|------|
| 1 | [`task1_feature_engineering.py`](task1_feature_engineering.py) | StringIndexer, VectorAssembler, StandardScaler |
| 2 | [`task2_linear_regression.py`](task2_linear_regression.py) | LinearRegression, RegressionEvaluator (R²) |
| 3 | [`task3_credit_approval.py`](task3_credit_approval.py) | Pipeline, LogisticRegression, ROC AUC |
| 4 | [`task4_cross_validation.py`](task4_cross_validation.py) | RandomForestClassifier, ParamGridBuilder, CrossValidator |
| 5 | [`task5_churn_prediction.py`](task5_churn_prediction.py) | GBTClassifier, Pipeline, ROC AUC |

## Требования

- Python 3.10+
- Java 11+ (JDK)
- PySpark 3.5.5

```bash
pip install -r requirements.txt
```

## Запуск

Все задания подряд:

```bash
python run_all.py
```

Отдельно:

```bash
python task1_feature_engineering.py
python task2_linear_regression.py
python task3_credit_approval.py
python task4_cross_validation.py
python task5_churn_prediction.py
```

## Структура проекта

```
crz2/
├── spark_setup.py
├── task1_feature_engineering.py
├── task2_linear_regression.py
├── task3_credit_approval.py
├── task4_cross_validation.py
├── task5_churn_prediction.py
├── run_all.py
├── screenshots/
├── requirements.txt
└── README.md
```

## Скриншоты (Windows 10)

Вывод в консоли PowerShell, без верхней панели окна.

### Задание 1 — признаки и масштабирование

![Задание 1](screenshots/01_task1_features.png)

### Задание 2 — линейная регрессия

![Задание 2](screenshots/02_task2_regression.png)

### Задание 3 — одобрение кредита

![Задание 3](screenshots/03_task3_credit.png)

### Задание 4 — Cross-Validation

![Задание 4](screenshots/04_task4_cv.png)

### Задание 5 — отток абонентов

![Задание 5](screenshots/05_task5_churn.png)

## Кратко по заданиям

### 1. Векторизация и масштабирование
Кодирование `brand` → сборка `brand_idx`, `year`, `engine_vol` → стандартизация (`withStd=True`, `withMean=True`).

### 2. Линейная регрессия
Прогноз `price` по `year`, `mileage`, `engine_vol`. Разбиение 70/30 (`seed=42`), вывод коэффициентов, intercept и R².

### 3. Одобрение кредита
Единый `Pipeline`: StringIndexer → VectorAssembler → LogisticRegression (`maxIter=10`). Метрика — ROC AUC.

### 4. Cross-Validation
`RandomForestClassifier` + сетка `maxDepth ∈ {2, 4}`, `numTrees ∈ {5, 10}`. `CrossValidator` (`numFolds=2`, `seed=42`), вывод лучших параметров.

### 5. Отток абонентов
`Pipeline` с GBTClassifier (`maxIter=10`, `seed=42`). Вывод `client_id`, `probability`, `prediction` и ROC AUC.

## Результаты прогона

| Задание | Результат |
|---------|-----------|
| №2 | R² ≈ 0.75 |
| №3 | ROC AUC = 1.0 |
| №4 | `numTrees=5`, `maxDepth=2` |
| №5 | ROC AUC = 1.0 |

> Метрики на малых синтетических выборках из задания; на реальных данных значения будут другими.
