from task1_feature_engineering import main as task1
from task2_linear_regression import main as task2
from task3_credit_approval import main as task3
from task4_cross_validation import main as task4
from task5_churn_prediction import main as task5


def main() -> None:
    tasks = [
        ("Задание №1: Векторизация и масштабирование", task1),
        ("Задание №2: Линейная регрессия", task2),
        ("Задание №3: Одобрение кредита", task3),
        ("Задание №4: Cross-Validation / RandomForest", task4),
        ("Задание №5: Отток абонентов (GBT)", task5),
    ]
    for title, fn in tasks:
        print("\n" + "=" * 70)
        print(title)
        print("=" * 70 + "\n")
        fn()


if __name__ == "__main__":
    main()
