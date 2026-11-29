# ML-контейнер: логистическая регрессия на Iris

[![CI](https://github.com/Romaxa55/pa14-ml-container/actions/workflows/ci.yml/badge.svg)](https://github.com/Romaxa55/pa14-ml-container/actions/workflows/ci.yml)

Промежуточная работа №14 курса «Инженер-архитектор в сфере искусственного интеллекта» (Университет Иннополис).

Задача: собрать Docker-образ, который берёт подготовленный CSV из папки `data/`, обучает классическую модель (логистическую регрессию), печатает метрики и складывает обученную модель и метрики в `out/`. Папки `data` и `out` подключаются к контейнеру отдельно, поэтому `train.py` внутри образа ничем не перезаписывается.

Репозиторий: https://github.com/Romaxa55/pa14-ml-container

## Как это устроено

```mermaid
flowchart LR
    subgraph host["Хост"]
        D["data/iris.csv"]
        O["out/"]
    end
    subgraph container["Контейнер ml-trainer"]
        T["/app/train.py"]
        L["чтение CSV и проверка колонки target"]
        S["train/test 80/20 со стратификацией"]
        P["StandardScaler + LogisticRegression"]
        M["accuracy, precision, recall, f1,<br/>confusion matrix, report"]
    end
    D -- "монтируется :ro" --> L
    T --> L --> S --> P --> M
    M -- "печать в консоль" --> C(["stdout"])
    M -- "model.joblib, metrics.json" --> O
```

`train.py` лежит в `/app`, данные монтируются в `/app/data`, результат пишется в `/app/out`. Так как это разные подпапки, монтирование не затирает код: CI это проверяет отдельно, сравнивая хеш `train.py` в образе с файлом в репозитории.

## Что сделано

1. **Датасет.** `data/iris.csv` сделан из `sklearn.datasets.load_iris` скриптом `scripts/prepare_data.py`. Там 150 цветков, 4 признака (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`) и колонка `target` с названием вида: `setosa`, `versicolor`, `virginica`. Названия вместо 0/1/2 оставил, чтобы отчёт читался без расшифровки.
2. **Модель.** Пайплайн `StandardScaler` → `LogisticRegression(max_iter=1000)`. Скейлер стоит внутри пайплайна, поэтому в `model.joblib` сохраняется вместе с моделью, и при загрузке ничего не нужно масштабировать руками.
3. **Разбиение.** 80/20 со стратификацией и фиксированным `random_state=42`, в тесте ровно по 10 цветков каждого вида. На 30 объектах одна ошибка стоит 3,3 % accuracy, поэтому дополнительно считаю 5-фолдовую кросс-валидацию на train: она показывает, насколько метрике можно верить.
4. **Метрики.** accuracy, precision, recall, f1 (macro, классы равные), confusion matrix и classification report. Всё печатается в консоль и пишется в `out/metrics.json` вместе с параметрами запуска, версией scikit-learn и временем.
5. **Ошибки.** Если `data` не смонтирована или в CSV нет колонки `target`, скрипт пишет понятное сообщение и выходит с кодом 1, без простыни traceback.
6. **Docker.** Образ `python:3.12-slim`, версии зависимостей закреплены, зависимости ставятся отдельным слоем (пересборка после правки кода занимает секунды). Обучение идёт не от root (подробности ниже).
7. **Тесты и CI.** 32 теста на pytest, покрытие 100 %. GitHub Actions на каждый push гоняет ruff и тесты, потом собирает образ, запускает его командой из задания и проверяет, что артефакты появились и `metrics.json` валиден.

## Результаты

Вывод контейнера (команда из задания, запуск на macOS + colima):

```text
============================================================
 Логистическая регрессия на iris.csv
============================================================
данные:      строк 150, признаков 4, классы: setosa, versicolor, virginica
train/test:  120 / 30 (test_size=0.2, random_state=42)
cv accuracy: 0.9583 ± 0.0264 (5 фолдов на train)

метрики на тесте (precision/recall/f1 - macro):
  accuracy   0.9333
  precision  0.9333
  recall     0.9333
  f1         0.9333

confusion matrix (строки - истина, столбцы - прогноз):
                 pred setosa  pred versicolor  pred virginica
true setosa               10                0               0
true versicolor            0                9               1
true virginica             0                1               9

classification report:
              precision    recall  f1-score   support

      setosa      1.000     1.000     1.000        10
  versicolor      0.900     0.900     0.900        10
   virginica      0.900     0.900     0.900        10

    accuracy                          0.933        30
   macro avg      0.933     0.933     0.933        30
weighted avg      0.933     0.933     0.933        30

модель сохранена:  /app/out/model.joblib
метрики сохранены: /app/out/metrics.json
============================================================
```

| метрика | значение |
|---|---|
| accuracy | 0.9333 |
| precision (macro) | 0.9333 |
| recall (macro) | 0.9333 |
| f1 (macro) | 0.9333 |
| accuracy на кросс-валидации | 0.958 ± 0.026 |

![confusion matrix](figures/confusion_matrix.png)

Setosa отделяется идеально, а две ошибки приходятся на пару versicolor и virginica: по одному цветку каждого вида модель приняла за соседа. Это ожидаемо, если посмотреть на сами данные. На графике лепестков setosa стоит отдельным облаком, а versicolor и virginica заходят друг на друга: длина лепестка у них пересекается в диапазоне 4,5–5,1 см.

![лепестки iris](figures/iris_petals.png)

![метрики](figures/metrics.png)

Кросс-валидация (0.958 ± 0.026) чуть выше теста (0.933). Разница укладывается в одну-две ошибки на 30 объектах, то есть модель не переобучена, а тестовая выборка просто маленькая.

## Как запустить

Нужен Docker (Docker Desktop, colima или обычный Docker на Linux).

```bash
git clone https://github.com/Romaxa55/pa14-ml-container.git
cd pa14-ml-container

# собрать образ
docker build -t ml-trainer .

# запустить одной строкой
docker run --rm -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" ml-trainer
```

> В PDF с заданием во второй команде перед вторым `v` стоит типографский минус `−v` (U+2212), а не обычный дефис. Если скопировать команду оттуда, Docker примет `−v` за имя образа и упадёт. Команду выше можно копировать как есть.

После запуска в `out/` появятся `model.joblib` и `metrics.json`.

То же через Makefile: `make build`, `make run`, `make test`.

Параметры можно поменять через переменные окружения, пересобирать образ не нужно:

| переменная | по умолчанию | что это |
|---|---|---|
| `DATA_PATH` | `/app/data/iris.csv` | путь к CSV с колонкой `target` |
| `OUT_DIR` | `/app/out` | куда класть артефакты |
| `TEST_SIZE` | `0.2` | доля теста |
| `RANDOM_STATE` | `42` | сид для разбиения и модели |

```bash
docker run --rm -e TEST_SIZE=0.3 -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" ml-trainer
```

Готовую модель можно использовать так (`joblib` внутри работает через pickle, поэтому загружать стоит только свои модели, а не скачанные из непроверенного источника):

```python
import joblib, pandas as pd

model = joblib.load("out/model.joblib")
flower = pd.DataFrame([[5.9, 3.0, 5.1, 1.8]],
                      columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
print(model.predict(flower))  # ['virginica']
```

### Без Docker и тесты

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

DATA_PATH=data/iris.csv OUT_DIR=out python train.py
pytest          # тесты + отчёт о покрытии, порог 100 %
ruff check .
python scripts/plot_metrics.py   # перерисовать графики в figures/
```

## Кто пишет в out/

С правами на смонтированную папку есть нюанс. На macOS и Windows Docker Desktop (и colima) пускает в неё любого пользователя контейнера. На Linux папка `out/` принадлежит пользователю хоста: если контейнер работает от root, файлы получатся root-овые, а если от фиксированного uid, запись может не пройти (например, на GitHub Actions uid раннера 1001). Поэтому в образе есть небольшой `docker-entrypoint.sh`, который выбирает пользователя так:

```mermaid
flowchart TD
    A["docker run"] --> B{"запущен<br/>с флагом --user?"}
    B -- да --> R1["работаем от этого пользователя"]
    B -- нет --> C{"appuser может писать в /app/out?"}
    C -- "да: Docker Desktop, colima, без монтирования" --> R2["работаем от appuser uid 1000"]
    C -- нет --> E{"владелец /app/out не root?"}
    E -- "да: Linux, uid хоста" --> R3["работаем от uid владельца,<br/>файлы остаются его"]
    E -- "нет: папку создал docker" --> R4["root, иначе записать некуда"]
```

Все четыре ветки я проверил руками: colima (пишет `appuser`, на хосте файлы принадлежат моему пользователю), том с владельцем 1001 и правами 755 (пишет uid 1001), том с владельцем root, запуск с `--user 4321:4321`.

## CI

```mermaid
flowchart LR
    P["push / PR"] --> T["tests:<br/>ruff + pytest, покрытие 100 %"]
    T --> D["docker:<br/>build, run командой из задания"]
    D --> C["проверка: model.joblib не пустой,<br/>metrics.json валиден, accuracy > 0.9,<br/>train.py в образе не изменён"]
```

## Структура проекта

```text
pa14-ml-container/
├── Dockerfile               # образ python:3.12-slim
├── docker-entrypoint.sh     # выбор пользователя для записи в out/
├── requirements.txt         # scikit-learn, joblib, numpy, pandas (закреплённые версии)
├── requirements-dev.txt     # + pytest, pytest-cov, ruff, matplotlib
├── train.py                 # обучение, метрики, сохранение артефактов
├── data/
│   └── iris.csv             # подготовленный датасет с колонкой target
├── out/                     # сюда контейнер пишет model.joblib и metrics.json
├── scripts/
│   ├── prepare_data.py      # как получен iris.csv
│   └── plot_metrics.py      # графики для README
├── tests/                   # pytest, 100 % покрытия
├── figures/                 # картинки для README
├── docs/
│   └── presentation_script.md
├── Makefile
├── pyproject.toml           # настройки pytest, coverage, ruff
└── .github/workflows/ci.yml
```

## Видеопрезентация

<!-- VIDEO -->
