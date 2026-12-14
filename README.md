# Байесовский выходной слой для оценки энергопотребления зданий

Курсовая работа по глубокому обучению, вариант 9. Прогноз тепловой нагрузки здания (`Heating Load`, `Y1`) с аналитической оценкой неопределённости выходных весов: MLP-энкодер обучается по MSE и замораживается, а поверх его признаков строится байесовская линейная регрессия. Теория, результаты прогона и анализ: [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md). Подробный разбор кода с примерами: [`docs/CODE_GUIDE.md`](docs/CODE_GUIDE.md). Отчёт: `Отчет.docx`. Объяснение каждого графика: раздел 7.1 в `docs/DOCUMENTATION.md`; подробный разбор графиков трёх прогонов: `docs/GRAPH_ANALYSIS.md`.

## Структура репозитория

```
bayes_energy_project/
├── README.md
├── requirements.txt          версии зависимостей
├── src/                      код
│   ├── bayes_energy.py       данные, обучение, байесовский слой, метрики, графики
│   ├── predict.py            применение сохранённой модели к новым зданиям
│   ├── compare_runs.py       попарное сравнение двух прогонов
│   ├── shift_detection.py    замечает ли модель сдвиг
│   └── diagnose_uncertainty.py  диагностика предсказательного std и сравнение сценариев (без torch)
├── configs/                  конфигурации запусков
│   ├── default.json          полный эксперимент (5 seed, 200 эпох, 3 объёма, d ∈ {16,32,64})
│   ├── quick.json            быстрая проверка (2 seed, 40 эпох)
│   ├── long.json             эксперимент с большим числом эпох (1000, терпение 100)
│   └── holdouts.json         другие классы переноса (X7:min, X6:5, X1:min/max, X5:max)
├── data/                     ENB2012_data.xlsx
├── results/                  создаётся запуском (см. ниже)
└── docs/                     документация, руководство по коду, черновик отчёта, графики
```

## Установка

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Версии `torch`, `numpy` и `python` взяты из `config.json` выполненного прогона (CPU, Windows 11). Версии `pandas`, `scipy`, `matplotlib` в первом прогоне не записывались; теперь `config.json` каждого запуска сохраняет их, а также модель процессора, число потоков и версии.

## Данные и веса

* **Данные:** UCI Energy Efficiency (ENB2012), 768 зданий, 8 признаков, цели `Y1` (Heating Load) и `Y2` (Cooling Load; в модель не подаётся): <https://archive.ics.uci.edu/dataset/242/energy+efficiency>. Скачайте `ENB2012_data.xlsx` в `data/`. Если файла нет, скрипт загрузит данные через `ucimlrepo` (нужен интернет). Проверка размера: должно быть ровно 768 записей.
* **Веса:** предобученные веса не используются, энкодер обучается с нуля. Обученные веса сохраняются в `results/weights/`.
* **Разбиения:** индексы train/val/test сохраняются в `results/split_indices.json`; разбиение фиксировано (`SPLIT_SEED=42`).

## Команды

Обучение и оценка (полный эксперимент):

```bash
python src/bayes_energy.py --config configs/default.json --data data/ENB2012_data.xlsx --out results
```

Быстрая проверка без данных и без ожидания (синтетика):

```bash
python src/bayes_energy.py --config configs/quick.json --synthetic --out results_test
```

Пересчёт таблиц и графиков из готовых результатов (без обучения):

```bash
python src/bayes_energy.py --out results --summary-only    # tables/summary.csv
python src/bayes_energy.py --out results --plots-only      # figures/*.png
```

Диагностика неопределённости (почему предсказательное std почти постоянно, сравнение сценариев; `torch` не нужен):

```bash
python src/diagnose_uncertainty.py --results results
```

Дополнительные эксперименты (нужен отдельный `--out`):

```bash
# больше эпох: лимит 1000, терпение 100
python src/bayes_energy.py --config configs/long.json --data data/ENB2012_data.xlsx --out results_long
# другие классы для теста переноса (X7:min, X6:5, X1:min, X1:max, X5:max)
python src/bayes_energy.py --config configs/holdouts.json --data data/ENB2012_data.xlsx --out results_holdouts
python src/diagnose_uncertainty.py --results results_holdouts
```

Проверка «замечает ли модель сдвиг» (порог по валидации, доля группы выше порога, AUROC; нужны `torch` и данные):

```bash
python src/shift_detection.py --results results_holdouts --data data/ENB2012_data.xlsx
```

Сравнение двух прогонов (парное, по `run_id`):

```bash
python src/compare_runs.py --a results --b results_long --labels default long
```

При одной доле данных (`configs/holdouts.json`) графики «от объёма» не строятся; вместо них создаются `figures/scenarios_metrics.png` и `figures/scenarios_variance_bias.png` (сравнение сценариев).

Применение модели к новому зданию (прогноз, алеаторная и эпистемическая части, 95 %-й интервал):

```bash
python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
    --x 0.76 661.5 416.5 122.5 7 4 0.25 3
python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
    --csv new_buildings.csv --out-csv predictions.csv       # столбцы X1..X8
```

Параметры командной строки переопределяют значения из `--config`. Основные: `--seeds --epochs --patience --batch --lr --fracs --dims --alphas --ref-d --ref-alpha --transfer`. Параметр `--transfer ПРИЗНАК:ПРАВИЛО ...` задаёт сценарии переноса: тест = здания с `max`/`min`/заданным значением признака (по умолчанию `X7:max`, этот сценарий называется `transfer`; остальные — `transfer_<признак>_<правило>`).

## Что создаётся в `results/` и как это связано с конфигурацией

Каждый запуск обучения имеет идентификатор `run_id = <сценарий>_f<доля>_d<d>_s<seed>` (например `main_f1.0_d32_s0`). Он записан в столбце `run_id` таблицы `runs.csv` и входит в имена файлов весов.

| Файл | Содержимое |
|---|---|
| `config.json` | все аргументы, версии библиотек, процессор, правила оценки σ² и смещения, `SPLIT_SEED` |
| `split_indices.json` | индексы разбиений обоих сценариев |
| `tables/runs.csv` | строка на запуск и метод: метрики, параметры, эпохи, **число обновлений** (`n_updates`), время, `run_id` |
| `tables/summary.csv` | среднее и std по seed |
| `tables/training_logs.csv` | train/val MSE, lr, время по эпохам |
| `tables/predictions_*_ref.csv` | прогнозы эталонного запуска с компонентами std и флагами |
| `weights/<run_id>_encoder.pt` | **лучшие по валидации** веса энкодера и головы |
| `weights/<run_id>_last.pt` | **последнее состояние** и данные для возобновления (ниже) |
| `weights/<run_id>_posterior.npz` | нормализация, апостериор $m,\Sigma_w,\sigma^2$ для каждого α |
| `figures/*.png`, `figures/manifest.json` | графики; манифест указывает, из какой таблицы и с каким фильтром построен каждый график |

**Связь «таблица или график → запуск»:** строка `runs.csv` → `run_id` → файлы весов; параметры запуска в `config.json`; для графиков `figures/manifest.json` называет таблицу и фильтр (эталонная размерность, α, seed).

### Сохранение обучения

В `<run_id>_last.pt` лежат: последнее состояние модели (`model_state`), лучшее по валидации (`best_model_state`), состояние оптимизатора Adam (`optimizer_state`), номер эпохи и шага (`epoch`, `global_step`), состояния генераторов случайных чисел PyTorch, NumPy и Python (`rng`), аргументы запуска. Расписание lr не используется (lr постоянный), поэтому `scheduler_state=None`. Файл содержит состояния NumPy, поэтому загружать его нужно так: `torch.load(path, weights_only=False)`. Автоматического возобновления обучения (`--resume`) нет: сохранены данные, необходимые для него. Веса каждой эпохи не сохраняются (по условию не требуется). Базовой модели для адаптера нет, так как адаптеры не используются.

## Методы

| Метод | Описание |
|---|---|
| `point` | линейная голова, обученная вместе с энкодером; постоянная дисперсия по валидационным остаткам |
| `ridge` | ridge на тех же признаках; λ по валидации; постоянная дисперсия по валидационным остаткам |
| `bayes` | аналитический байесовский выход, σ² по обоснованности (на обучающей части) |
| `bayes_valnoise` | то же апостериорное среднее и $\Sigma_w$, но алеаторная часть берётся из остатков валидации (проверка гипотезы об оптимистичной σ² по обучающей части) |
| `bayes_valsel`, `bayes_valnoise_valsel` | α выбирается по валидационному NLL внутри запуска; выбранное значение в `selected_alpha` |

Пустые `alpha` в таблицах означают, что у метода нет единого фиксированного α (`point`, `ridge`, `*_valsel`).

## Воспроизводимость

* Фиксированы разбиение (`SPLIT_SEED=42`), порядок подвыборок и инициализация по `seed` (0–4). Параметры запуска сохраняются в `config.json`.
* Все повторы идут на CPU в один поток. Полная побитовая воспроизводимость между разными машинами и версиями PyTorch не гарантируется; метрики должны совпадать в пределах разброса по seed.
* Для итоговых сравнений: 5 повторов, среднее и std по seed; число параметров, обновлений, время и оборудование записаны.

## Заимствования, собственные изменения и использование ИИ

* Библиотеки: PyTorch, NumPy, SciPy, pandas, matplotlib. Внешний код не копировался.
* Алгоритмы (байесовская линейная регрессия, итерация MacKay для σ², связь с ridge) реализованы по книге C. Bishop, *Pattern Recognition and Machine Learning*, гл. 3, и работе MacKay (1992).
* Код создавался при помощи Claude (Anthropic); студент отвечает за его корректность и должен уметь объяснить каждый блок.

## Известные ограничения

* Байесовский расчёт условен по замороженному энкодеру: неопределённость самого энкодера не учитывается.
* Интервалы `bayes` в сценарии `main` слишком узкие (покрытие 95 %-интервала 0,81), так как σ² оценивается по обучающей части; `bayes_valnoise` исправляет это (0,91). В `transfer` калибровка сильно нарушена у всех методов (покрытие 0,13–0,22). Подробности: `docs/DOCUMENTATION.md`, `Отчет.docx`.
* Гиперпараметры обучения (lr, batch, patience) не подбирались и фиксированы в `configs/`.
