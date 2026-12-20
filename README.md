# Missing Data Imputation

Сравнительный анализ методов восстановления пропущенных данных
в задачах машинного обучения.

Учебная практика СПбГУ, 2026.
Автор: Кочкин Максим Николаевич.

## Исследование

- 10 открытых наборов данных
- 10 методов восстановления
- MCAR, MAR и MNAR
- 7 уровней пропусков: от 5% до 70%
- 6300 основных экспериментальных прогонов
- Анализ качества классификации и регрессии
- Масштабируемость до 500 000 объектов
- Проверка устойчивости автоэнкодера
- Анализ чувствительности к гиперпараметрам

## Методы

Mean, Median, Random Sample, KNN, Bayesian Ridge,
Random Forest, Extra Trees, CatBoost, SoftImpute,
Denoising Autoencoder.

## Основные результаты

| Метод | Средняя NRMSE |
|---|---:|
| Extra Trees | 0.7737 |
| CatBoost | 0.7896 |
| Random Forest | 0.7915 |
| Bayesian Ridge | 0.8561 |
| Mean | 1.1639 |

Дополнительный эксперимент показал, что ограничение выходных
значений автоэнкодера на Adult снизило среднюю NRMSE
с 1.9983 до 1.1540.

![Рейтинг методов](figures/overall_ranking.png)

## Структура проекта

- notebooks/ — последовательность экспериментов
- results/ — сохранённые результаты
- figures/ — графики
- imputers.py — реализация методов
- missingness.py — генерация пропусков
- scalability_worker.py — масштабируемость на Covertype
- scalability_superconductivity.py — масштабируемость на Superconductivity

## Воспроизведение

Python 3.12.10.

Создание окружения в Windows:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m jupyterlab

Исходные датасеты в репозиторий не включены.
Подготовка данных выполняется в notebooks/01_Data.ipynb.

Ноутбуки запускаются в порядке нумерации.
Для просмотра итогов без повторного обучения доступны CSV-файлы
в results/ и графики в figures/.

## Результаты экспериментов

- main_results.csv — основное сравнение
- statistical_tests.csv — статистические тесты
- adult_dae_clipping.csv — проверка ограничения оценок DAE
- hyperparameter_sensitivity.csv — чувствительность к параметрам
- scalability_results.csv — масштабируемость на Covertype
- scalability_superconductivity.csv — время и точность на Superconductivity
- superconductivity_memory.csv — исправленные замеры памяти на 16000 объектах

Первоначальный столбец памяти в scalability_superconductivity.csv
содержит некорректные данные. Для анализа памяти следует использовать
superconductivity_memory.csv.
