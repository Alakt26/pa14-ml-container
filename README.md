# ML-контейнер: логистическая регрессия на Iris

[![CI](https://github.com/Romaxa55/pa14-ml-container/actions/workflows/ci.yml/badge.svg)](https://github.com/Romaxa55/pa14-ml-container/actions/workflows/ci.yml)

Промежуточная работа №14 курса «Инженер-архитектор в сфере искусственного интеллекта» (Университет Иннополис).

По заданию нужен Docker-образ, который берёт подготовленный CSV из папки `data/`, обучает классическую модель (у меня это логистическая регрессия), печатает метрики и складывает модель с метриками в `out/`. Папки `data` и `out` подключаются к контейнеру отдельно, так что `train.py` внутри образа они не трогают.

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

`train.py` лежит в `/app`, данные монтируются в `/app/data`, результат пишется в `/app/out`. Подпапки разные, поэтому монтирование код не затирает. Чтобы не верить себе на слово, я добавил в CI отдельную проверку: хеш `train.py` в образе сравнивается с файлом в репозитории.

## Что сделано

1. Датасет `data/iris.csv` я собрал из `sklearn.datasets.load_iris` скриптом `scripts/prepare_data.py`. В нём 150 цветков, 4 признака (`sepal_length`, `sepal_width`, `petal_length`, `petal_width`) и колонка `target` с названием вида: `setosa`, `versicolor`, `virginica`. Названия вместо 0/1/2 оставил специально, так отчёт читается без расшифровки.
2. Модель: пайплайн `StandardScaler` → `LogisticRegression(max_iter=1000)`. Скейлер сохраняется в `model.joblib` вместе с регрессией, поэтому после загрузки руками ничего масштабировать не надо.
3. Данные делю 80/20 со стратификацией и фиксированным `random_state=42`, в тесте ровно по 10 цветков каждого вида. Тест маленький: на 30 объектах одна ошибка стоит 3,3 % accuracy. Поэтому на train я ещё считаю 5-фолдовую кросс-валидацию, по ней видно, насколько можно верить цифре с теста.
4. Считаются accuracy, precision, recall и f1 (macro, классы одинакового размера), плюс confusion matrix и classification report. Всё это печатается в консоль и пишется в `out/metrics.json` вместе с параметрами запуска, версией scikit-learn и временем.
5. Если `data` не смонтирована или в CSV нет колонки `target`, скрипт пишет понятное сообщение и выходит с кодом 1, без простыни traceback.
6. Образ собран на `python:3.12-slim`, версии зависимостей закреплены. Зависимости ставятся отдельным слоем, и после правки кода пересборка занимает секунды. Обучение идёт не от root, подробнее об этом в разделе «Кто пишет в out/».
7. Тестов на pytest 34, покрытие 100 %. GitHub Actions на каждый push гоняет ruff и тесты, потом собирает образ, запускает его командой из задания и проверяет, что артефакты появились и `metrics.json` валиден.

## Результаты

Вот что печатает контейнер (команда из задания, запускал на macOS с colima):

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

Setosa модель отделяет без единой ошибки. Обе ошибки пришлись на пару versicolor и virginica: по одному цветку каждого вида она приняла за соседний. Если посмотреть на сами данные, удивляться тут нечему. На графике лепестков setosa стоит отдельным облаком, а versicolor и virginica заходят друг на друга: длина лепестка у них пересекается в диапазоне 4,5–5,1 см.

![лепестки iris](figures/iris_petals.png)

![метрики](figures/metrics.png)

Кросс-валидация (0.958 ± 0.026) вышла чуть выше теста (0.933). Разница меньше одной ошибки на 30 объектах. Переобучения я здесь не вижу, для такого маленького теста это обычный разброс.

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

> Здесь я сам споткнулся: в PDF с заданием во второй команде перед вторым `v` стоит типографский минус `−v` (U+2212) вместо обычного дефиса. Если скопировать команду оттуда, Docker примет `−v` за имя образа и упадёт. Команду выше можно копировать как есть.

После запуска в `out/` появятся `model.joblib` и `metrics.json`.

Те же шаги есть в Makefile: `make build`, `make run`, `make test`.

Параметры можно поменять через переменные окружения, пересобирать образ не нужно:

| переменная | по умолчанию | что это |
|---|---|---|
| `DATA_PATH` | `/app/data/iris.csv` | путь к CSV с колонкой `target` |
| `OUT_DIR` | `/app/out` | куда класть артефакты (entrypoint проверяет права именно на эту папку) |
| `TEST_SIZE` | `0.2` | доля теста |
| `RANDOM_STATE` | `42` | сид для разбиения train/test и фолдов CV |

```bash
docker run --rm -e TEST_SIZE=0.3 -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" ml-trainer
```

Пример, как пользоваться готовой моделью. Одна оговорка: `joblib` внутри работает через pickle, поэтому так стоит загружать только свои файлы, а не скачанные непонятно откуда.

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

С правами на смонтированную папку пришлось повозиться. На macOS и Windows (если проект лежит на диске Windows, а не внутри WSL2) Docker Desktop и colima пускают в неё любого пользователя контейнера, там проблем нет. На Linux папка `out/` принадлежит пользователю хоста. Если контейнер работает от root, файлы получатся root-овые, а если от фиксированного uid, запись может вообще не пройти: на GitHub Actions, например, uid раннера 1001. Я добавил в образ небольшой `docker-entrypoint.sh`, который выбирает пользователя по такой схеме:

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

[![Видеопрезентация: нажмите, чтобы открыть плеер](docs/presentation_cover.jpg)](https://romaxa55.github.io/pa14-ml-container/)

Две с половиной минуты с озвучкой: что требовалось, как устроен контейнер, результаты и проверки. Плеер с субтитрами открывается по картинке. Если GitHub Pages недоступен, файл лежит здесь: [docs/presentation.mp4](docs/presentation.mp4), субтитры: [docs/presentation.vtt](docs/presentation.vtt).
