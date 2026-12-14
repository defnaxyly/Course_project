# Подробное руководство: что сделано, как и для чего

Документ описывает проект «Байесовский выходной слой для оценки энергопотребления зданий» (вариант 9) с точки зрения кода: какая задача решается, как устроен пайплайн, что делает каждая функция и почему она написана именно так. Теория и результаты прогона вынесены в [`DOCUMENTATION.md`](DOCUMENTATION.md), структура репозитория и команды запуска — в [`../README.md`](../README.md). Фрагменты кода ниже взяты из `src/bayes_energy.py` и `src/predict.py` (сокращены только там, где это отмечено).

## Содержание

1. [Зачем всё это нужно](#1-зачем-всё-это-нужно)
2. [Общая схема пайплайна](#2-общая-схема-пайплайна)
3. [Данные и разбиения](#3-данные-и-разбиения)
4. [Энкодер и его обучение](#4-энкодер-и-его-обучение)
5. [Выходные слои: point, ridge, bayes, bayes_valnoise](#5-выходные-слои)
6. [Метрики](#6-метрики)
7. [Организация экспериментов](#7-организация-экспериментов)
8. [Сохранение результатов](#8-сохранение-результатов)
9. [Постобработка, графики, режимы командной строки](#9-постобработка-графики-режимы-командной-строки)
10. [Применение модели: predict.py](#10-применение-модели-predictpy)
11. [Как читать и проверять результаты (рецепты)](#11-как-читать-и-проверять-результаты)
12. [Типичные проблемы](#12-типичные-проблемы)
13. [Что менялось по ходу работы](#13-что-менялось-по-ходу-работы)
14. [Ограничения и идеи развития](#14-ограничения-и-идеи-развития)
15. [Глоссарий](#15-глоссарий)

---

## 1. Зачем всё это нужно

**Практическая задача.** По восьми геометрическим параметрам здания (компактность, площади поверхностей, высота, ориентация, остекление) предсказать тепловую нагрузку `Y1` (Heating Load). Обычная нейросеть выдаёт только число. Для инженера важно ещё знать, **насколько можно доверять этому числу**.

**Идея работы.** Нейросеть разбивается на две части:

1. **энкодер** $\phi(x)$ — несколько слоёв, которые превращают 8 исходных признаков в вектор из $d$ признаков; он обучается обычным способом (по MSE) и затем **замораживается**;
2. **выходной слой** — линейная регрессия поверх $\phi(x)$, для которой неопределённость весов считается **аналитически** (в замкнутом виде, без сэмплирования и без многократного обучения).

Такой подход называют *байесовским последним слоем*. Он дёшев (одна матрица размера $(d+1)\times(d+1)$), а предсказание получает не только среднее, но и дисперсию:

$$s^2(x)=\underbrace{\sigma^2}_{\text{шум данных}}+\underbrace{\phi(x)^\top\Sigma_w\phi(x)}_{\text{неопределённость весов}}.$$

**Что именно проверяет работа.** Хороши ли такие интервалы (калиброваны ли они), как они зависят от объёма данных, размерности признаков и силы приора и что происходит при сдвиге распределения (здания с остеклением, которого не было в обучении). Для сравнения берутся два «не байесовских» выхода на тех же признаках (`point`, `ridge`), чтобы отличить эффект самого байесовского подхода от эффекта признаков.

---

## 2. Общая схема пайплайна

```
ENB2012_data.xlsx
      │
      ▼  load_data → main_split / transfer_split          (раздел 3)
 два сценария: main (70/15/15) и transfer (тест = остекление 0.4)
      │
      ▼  для каждого seed × доля обучения × размерность d   (раздел 7)
 нормализация по обучающей подвыборке
      │
      ▼  train_encoder: MLP 8→64→32→d→1, MSE, ранняя остановка   (раздел 4)
 заморозка энкодера, признаки Φ_train, Φ_val, Φ_test
      │
      ├─► point          обученная голова + постоянная σ² (по val)
      ├─► ridge          ridge на Φ + постоянная σ² (по val)
      ├─► bayes          аналитический апостериор, σ² по обоснованности (α ∈ {0.01, 1, 100})
      └─► bayes_valnoise то же среднее и Σ_w, но σ² по остаткам val        (раздел 5)
      │
      ▼  eval_metrics: RMSE, MAE, NLL, покрытие и ширина 80/95 %, Спирмен  (раздел 6)
 runs.csv, training_logs.csv, веса, апостериор, предсказания эталонного запуска
      │
      ▼  add_valsel → summarize → make_plots                (раздел 9)
 summary.csv, графики, manifest.json
```

Число обучений энкодера в полном прогоне: 2 сценария × 5 seed × 3 доли данных × 3 размерности = **90**. Строки метрик на одно обучение:

* `point` и `ridge` — по 1 строке;
* `bayes` и `bayes_valnoise` — по 3 строки (по числу значений $\alpha$);
* `bayes_valsel` и `bayes_valnoise_valsel` — по 1 строке (появляются при постобработке).

Итого **10 строк на обучение, 900 строк в `runs.csv`** для текущей версии кода. В первом прогоне (до добавления `bayes_valnoise`) было 6 строк на обучение и 540 строк всего: `point`, `ridge`, 3 × `bayes` и `bayes_valsel`.

---

## 3. Данные и разбиения

### 3.1. Загрузка

```python
FEATURES = [f"X{i}" for i in range(1, 9)]
TARGET = "Y1"                      # Heating Load; Y2 (Cooling Load) в вход не попадает

def load_data(path, synthetic):
    ...
    if path and Path(path).exists():
        df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    else:
        from ucimlrepo import fetch_ucirepo      # pip install ucimlrepo (нужен интернет)
        ds = fetch_ucirepo(id=242)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df = df[FEATURES + [TARGET]].dropna().reset_index(drop=True)
    assert len(df) == 768, f"ожидалось 768 записей, получено {len(df)}"
    return df
```

* Из таблицы берутся **только** `X1`–`X8` и `Y1`. Столбец `Y2` отбрасывается этой же строкой `df[FEATURES + [TARGET]]`, то есть вторая целевая переменная физически не может попасть во вход (требование задания).
* `assert len(df) == 768` защищает от случайной загрузки неполного или другого файла.
* Режим `--synthetic` генерирует искусственные данные с теми же именами столбцов и значениями остекления `{0, 0.1, 0.25, 0.4}`. Он нужен **только для проверки, что код работает**, а не для результатов.

### 3.2. Сценарий `main`: случайное разбиение 70/15/15

```python
def main_split(n, seed=SPLIT_SEED):
    p = np.random.RandomState(seed).permutation(n)
    a, b = int(0.70 * n), int(0.85 * n)
    return p[:a], p[a:b], p[b:]
```

Для $n=768$ получается 537 / 115 / 116 объектов. Разбиение **одно и то же для всех запусков** (`SPLIT_SEED=42`), а повторы по seed меняют инициализацию сети и порядок подвыборок. Так отделяется разброс, связанный с обучением, от разброса, связанного с выбором теста.

### 3.3. Сценарий `transfer`: перенос на другое остекление

```python
def transfer_split(x, rule="max", seed=SPLIT_SEED):
    if rule == "max":
        te = np.where(np.isclose(x, x.max()))[0]          # здания с максимальным значением признака
    elif rule == "min":
        te = np.where(np.isclose(x, x.min()))[0]
    else:
        te = np.where(np.isclose(x, float(rule)))[0]       # здания с заданным значением
    assert 0 < len(te) < len(x), f"правило {rule!r}: тестовая часть пуста или совпадает со всеми данными"
    x7 = x
    rest = np.setdiff1d(np.arange(len(x7)), te)
    p = np.random.RandomState(seed).permutation(rest)
    a = int(0.85 * len(p))
    return p[:a], p[a:], te
```

Тестом становятся **все** здания с максимальным значением `X7` (в реальных данных это остекление 0,4, 240 зданий). Обучение и валидация формируются из остальных (448 / 80). Энкодер для этого сценария обучается **с нуля**, поэтому тест действительно «не виден» ни энкодеру, ни выходному слою. Это проверка на **экстраполяцию**: модель видела остекление 0, 0,1 и 0,25, но не 0,4. Функция обобщена: параметр `--transfer ПРИЗНАК:ПРАВИЛО` (например `X1:min`, `X6:5`) выбирает другой признак и значение; сценарий `X7:max` называется `transfer`, остальные — `transfer_<признак>_<правило>`. Если признак в обучении оказывается постоянным (например, `X5:max`), его стандартное отклонение заменяется на 1, чтобы не делить на ноль.

### 3.4. Подвыборки и нормализация

```python
order = np.random.RandomState(1000 + seed).permutation(tr)      # вложенные подвыборки
for frac in args.fracs:
    sub = order[:int(round(frac * len(order)))]
    xm, xs = X[sub].mean(0), X[sub].std(0) + 1e-8               # нормализация - по обучающей части
    ym, ys = y[sub].mean(), y[sub].std()
    fx = lambda idx: (X[idx] - xm) / xs
    fy = lambda idx: (y[idx] - ym) / ys
    Xtr, ytr, Xva, yva, Xte, yte = fx(sub), fy(sub), fx(va), fy(va), fx(te), fy(te)
```

* Для данного seed строится **одна** перестановка обучающих индексов. Подвыборки 25 %, 50 % и 100 % — это первые 25 %, 50 % и 100 % этой перестановки, поэтому они **вложены** друг в друга (меньшая — часть большей). Благодаря этому разница между долями объясняется объёмом, а не случайным составом.
* Среднее и стандартное отклонение признаков и цели считаются **только по обучающей подвыборке** данного запуска и применяются к val и test. Иначе информация о тесте просочилась бы в обучение.
* `1e-8` добавлено к std признаков, чтобы избежать деления на ноль для почти постоянного признака в маленькой подвыборке.
* Цель стандартизуется ($y'=(y-\bar y)/s_y$). Вся внутренняя математика (приор, σ²) работает в этой шкале, а в метриках результат возвращается в исходные единицы через множитель `ys`.

---

## 4. Энкодер и его обучение

### 4.1. Архитектура

```python
class Net(nn.Module):
    def __init__(self, d_in, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, d), nn.Tanh())
        self.head = nn.Linear(d, 1)

    def features(self, x):
        return self.enc(x)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)
```

* Скрытые слои 64 и 32 (по заданию), затем слой признаков размерности $d\in\{16,32,64\}$ с активацией **tanh**. Ограниченные значения $[-1,1]$ делают масштаб признаков предсказуемым, а значит, осмысленным и приор $\alpha$.
* `head` — обычный линейный выход. Он нужен для метода `point` и для обучения: энкодер учится так, чтобы линейная голова давала малую ошибку. Байесовский слой потом **заменяет** эту голову, а энкодер остаётся прежним.
* Число параметров: $d=16$ — 3 201, $d=32$ — 3 745, $d=64$ — 4 833 (например, для $d=32$: $8\cdot64+64 + 64\cdot32+32 + 32\cdot32+32 + 33 = 3745$). Это существенно меньше лимита 20 тысяч.

### 4.2. Цикл обучения

```python
def train_encoder(Xtr, ytr, Xva, yva, d, seed, args, log_rows, tag, ckpt_path=None):
    torch.manual_seed(seed)
    model = Net(Xtr.shape[1], d)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ...
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = mse(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            step += 1
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va = mse(model(Xv), yv).item()
        log_rows.append(dict(**tag, epoch=ep, train_mse=tot / len(Xt), val_mse=va,
                             lr=args.lr, elapsed=time.time() - t0))
        if va < best - 1e-7:
            best, best_state, bad, ep_best = va, copy.deepcopy(model.state_dict()), 0, ep
        else:
            bad += 1
            if bad >= args.patience:
                break
```

Что здесь важно:

* `torch.manual_seed(seed)` задаёт инициализацию весов и порядок батчей — отсюда воспроизводимость по seed.
* Это обычное мини-батчевое обучение Adam (lr $10^{-3}$, батч 32). Расписания lr нет — lr постоянный, поэтому в `last.pt` `scheduler_state=None`.
* **Ранняя остановка** смотрит на валидационный MSE: если за `patience=20` эпох улучшения (больше чем на $10^{-7}$) не было, обучение прекращается. Тест в выборе момента остановки не участвует.
* Лучшее по валидации состояние хранится в `best_state` (глубокая копия, иначе оно изменялось бы вместе с моделью).
* Каждая эпоха пишется в `log_rows` — потом это `training_logs.csv`. Поле `tag` (сценарий, доля, $d$, seed) позволяет отделить кривые разных запусков.
* `step` считает число обновлений весов; в итоговой таблице это `n_updates` (по требованию задания фиксировать число обновлений).

### 4.3. Сохранение последнего состояния и заморозка

```python
if ckpt_path is not None:
    # последнее состояние + всё, что нужно для возобновления обучения
    torch.save(dict(model_state=copy.deepcopy(model.state_dict()),
                    optimizer_state=opt.state_dict(),
                    scheduler_state=None,            # расписание lr не используется (lr постоянный)
                    epoch=ep, global_step=step, best_epoch=ep_best, best_val_mse=best,
                    best_model_state=best_state,
                    rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                             python=random.getstate()),
                    args=vars(args), tag=tag), ckpt_path)
model.load_state_dict(best_state)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)          # энкодер (и голова point) заморожены
```

Порядок важен: сначала в чекпойнт попадает **последнее** состояние (то, на котором обучение остановилось), затем в модель загружается **лучшее по валидации**, и именно оно замораживается и используется дальше. Требование задания «сохранять лучшее и последнее состояния, а для возобновления — оптимизатор, расписание, номер шага и состояния генераторов» этим выполнено. `requires_grad_(False)` буквально гарантирует, что дальнейшие шаги не изменят энкодер.

### 4.4. Извлечение признаков

```python
@torch.no_grad()
def get_features(model, X):
    return model.features(torch.tensor(X, dtype=torch.float32)).double().numpy()
```

Признаки переводятся в `float64` NumPy, потому что байесовская часть считается на NumPy с обращением матриц: двойная точность делает обращение $(P_0+\sigma^{-2}\Phi^\top\Phi)$ заметно устойчивее.

---

## 5. Выходные слои

Все четыре варианта работают на **одних и тех же** замороженных признаках $\Phi$, поэтому различия между ними объясняются только способом построения выхода и дисперсии.

### 5.1. Общие вспомогательные функции

```python
BIAS_PREC = 1e-6                   # фиксированное правило: смещение практически не регуляризуется

def design(Phi):
    return np.hstack([Phi, np.ones((len(Phi), 1))])      # добавляем столбец единиц (смещение)

def prior_prec(p, alpha):
    v = np.full(p, float(alpha))
    v[-1] = BIAS_PREC
    return np.diag(v)                                    # матрица точности приора P0
```

`design` превращает $\Phi\in\mathbb{R}^{n\times d}$ в $A\in\mathbb{R}^{n\times(d+1)}$ с константным столбцом. `prior_prec` строит $P_0=\mathrm{diag}(\alpha,\dots,\alpha,10^{-6})$: веса признаков получают приор силы $\alpha$, а смещение практически не регуляризуется. Правило **одинаково** для ridge и байесовского выхода (требование «правила регуляризации смещения фиксируются»).

### 5.2. `point`: обученная голова

```python
with torch.no_grad():
    mu_va_pt = model(torch.tensor(Xva, dtype=torch.float32)).double().numpy()
    mu_te_pt = model(torch.tensor(Xte, dtype=torch.float32)).double().numpy()
s2_pt = max(float(np.mean((yva - mu_va_pt) ** 2)), 1e-6)
add("point", np.nan, mu_va_pt, s2_pt, mu_te_pt, s2_pt,
    aleatoric_var=s2_pt * ys ** 2, epistemic_var=0.0)
```

Обычный «точечный» прогноз. Чтобы всё же получить вероятностную оценку (NLL, интервалы), используется **постоянная дисперсия** — средний квадрат остатков на валидации. Это «вероятностный контроль» из задания: честная альтернатива, у которой неопределённость одинакова для всех объектов.

### 5.3. `ridge`: регрессия с L2-штрафом на тех же признаках

```python
def fit_ridge(Phi_tr, y_tr, Phi_va, y_va):
    A, Av = design(Phi_tr), design(Phi_va)
    G, b = A.T @ A, A.T @ y_tr
    best = (np.inf, None, None)
    for lam in RIDGE_GRID:
        w = np.linalg.solve(G + prior_prec(A.shape[1], lam), b)
        e = np.mean((y_va - Av @ w) ** 2)
        if e < best[0]:
            best = (e, lam, w)
    return best[2], best[1]
```

Для каждой $\lambda$ из сетки $10^{-4},10^{-3.5},\dots,10^{3}$ решается нормальное уравнение с добавкой $P_0(\lambda)$; выбирается $\lambda$ с минимальным валидационным MSE. Постоянная дисперсия — по валидационным остаткам, как у `point`. `ridge` нужен как «ровно то же самое среднее, что у Байеса, но без вероятностной части» (см. 5.4 об эквивалентности).

### 5.4. `bayes`: аналитический байесовский выход

```python
def fit_bayes(Phi, y, alpha, n_iter=200, tol=1e-8):
    A = design(Phi)
    n, p = A.shape
    P0 = prior_prec(p, alpha)
    G, b = A.T @ A, A.T @ y
    s2 = 0.1
    for _ in range(n_iter):
        Sigma = np.linalg.inv(P0 + G / s2)
        Sigma = 0.5 * (Sigma + Sigma.T)
        m = Sigma @ b / s2
        gamma = p - np.trace(P0 @ Sigma)
        r = y - A @ m
        s2_new = max(float(r @ r) / max(n - gamma, 1e-3), 1e-6)
        done = abs(s2_new - s2) / s2 < tol
        s2 = s2_new
        if done:
            break
    Sigma = np.linalg.inv(P0 + G / s2)
    Sigma = 0.5 * (Sigma + Sigma.T)
    m = Sigma @ b / s2
    return dict(m=m, Sigma=Sigma, s2=s2, alpha=alpha)
```

Разбор по строкам:

| Строка | Смысл |
|---|---|
| `G, b = A.T @ A, A.T @ y` | сумматорные статистики: $\Phi^\top\Phi$ и $\Phi^\top y$ считаются один раз |
| `Sigma = inv(P0 + G / s2)` | ковариация апостериора $\Sigma_w=(P_0+\sigma^{-2}\Phi^\top\Phi)^{-1}$ |
| `Sigma = 0.5 * (Sigma + Sigma.T)` | симметризация: убирает численную асимметрию обращения, чтобы $\Sigma_w$ оставалась симметричной |
| `m = Sigma @ b / s2` | апостериорное среднее весов $m=\sigma^{-2}\Sigma_w\Phi^\top y$ |
| `gamma = p - trace(P0 @ Sigma)` | «эффективное число параметров», реально определённых данными |
| `s2_new = r @ r / (n - gamma)` | обновление шума по обоснованности (MacKay): остаточная сумма квадратов, делённая на число степеней свободы |
| `max(..., 1e-6)` | нижняя граница дисперсии: исключает вырождение при почти точной подгонке |
| условие `done` | останов, когда $\sigma^2$ перестаёт меняться (относительно на $<10^{-8}$) |

Итерации чередуют две вещи: при текущем $\sigma^2$ считаются $m$ и $\Sigma_w$; по ним уточняется $\sigma^2$. Так $\sigma^2$ оценивается **по обучающей выборке без валидации и теста** (требование «шумовая дисперсия выбирается без теста»). После сходимости $\Sigma_w$ и $m$ пересчитываются при финальном $\sigma^2$.

**Предсказание:**

```python
def bayes_predict(post, Phi):
    A = design(Phi)
    mu = A @ post["m"]
    epi = np.einsum("ij,jk,ik->i", A, post["Sigma"], A)      # phi^T Sigma_w phi
    return mu, post["s2"], epi
```

`einsum("ij,jk,ik->i", ...)` — это сразу $\tilde\phi_i^\top\Sigma_w\tilde\phi_i$ для каждого объекта без построения большой матрицы $n\times n$. Возвращаются среднее `mu`, алеаторная дисперсия `s2` (одно число) и эпистемическая `epi` (вектор по объектам). Полная предсказательная дисперсия — их сумма, как в вызове из `run_scenario`:

```python
for alpha in args.alphas:
    post = fit_bayes(Ptr, ytr, alpha)
    mu_va_b, s2b, epi_va = bayes_predict(post, Pva)
    mu_te_b, _, epi_te = bayes_predict(post, Pte)
    add("bayes", alpha, mu_va_b, s2b + epi_va, mu_te_b, s2b + epi_te,
        aleatoric_var=s2b * ys ** 2, epistemic_var=float(np.mean(epi_te)) * ys ** 2,
        sigma2_std=s2b)
```

**Связь с ridge (важная проверка).** Апостериорное среднее равно решению ridge с $\lambda=\alpha\sigma^2$, поэтому у `bayes` и `ridge` точность прогноза должна совпадать. В вашем прогоне так и вышло (RMSE 0,620 у обоих). Это можно проверить самостоятельно (раздел 11.4).

### 5.5. `bayes_valnoise`: калибровка шумовой части по валидации

```python
# то же апостериорное среднее, но алеаторная часть - по валидационным остаткам
s2v = max(float(np.mean((yva - mu_va_b) ** 2)), 1e-6)
add("bayes_valnoise", alpha, mu_va_b, s2v + epi_va, mu_te_b, s2v + epi_te,
    aleatoric_var=s2v * ys ** 2,
    epistemic_var=float(np.mean(epi_te)) * ys ** 2, sigma2_std=s2v)
```

В первом прогоне интервалы `bayes` оказались слишком узкими: $\sigma^2$, оценённая по обучающей части, в 2–9 раз меньше валидационной, потому что энкодер подогнан именно под обучающие объекты. Этот вариант проверяет гипотезу: берём **то же среднее и ту же $\Sigma_w$**, но шумовую часть заменяем средним квадратом остатков на валидации. Если покрытие после этого приблизится к номинальному, значит, проблема была в оптимистичной оценке шума, а не в самой байесовской конструкции. Результаты этого метода появятся после повторного запуска.

### 5.6. Что даёт выбор $\alpha$

`bayes` и `bayes_valnoise` считаются для каждого $\alpha\in\{10^{-2},1,10^2\}$. При $n\gg p$ приор почти не влияет на среднее (данные его «перевешивают»), что и наблюдалось. Дополнительно строятся варианты `*_valsel`: из трёх $\alpha$ в каждом запуске берётся тот, у которого меньше валидационный NLL (см. 9.1).

---

## 6. Метрики

```python
def nll_gauss(y, mu, var):
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (y - mu) ** 2 / var))

def eval_metrics(y, mu, var, ys):
    """y, mu, var - в стандартизованной шкале; результат - в исходных единицах."""
    var = np.broadcast_to(var, y.shape)
    err = y - mu
    sd = np.sqrt(var)
    out = dict(rmse=float(np.sqrt(np.mean(err ** 2)) * ys),
               mae=float(np.mean(np.abs(err)) * ys),
               nll=nll_gauss(y, mu, var) + np.log(ys))
    for lvl, z in Z.items():
        out[f"cov{lvl}"] = float(np.mean(np.abs(err) <= z * sd))
        out[f"width{lvl}"] = float(np.mean(2 * z * sd) * ys)
    out["spearman_err_std"] = (float(stats.spearmanr(np.abs(err), sd)[0])
                               if np.ptp(sd) > 1e-9 else np.nan)
    return out
```

| Метрика | Что показывает | Как читать |
|---|---|---|
| `rmse`, `mae` | точность среднего прогноза в исходных единицах | меньше — лучше |
| `nll` | отрицательное логарифмическое правдоподобие: штрафует и за ошибку, и за неверную уверенность | меньше — лучше; нужна для сравнения вероятностных моделей |
| `cov80`, `cov95` | доля тестовых объектов внутри 80 %- и 95 %-интервала | близко к 0,80 и 0,95 — калибровано; ниже — интервалы слишком узкие (переуверенность) |
| `width80`, `width95` | средняя ширина интервала в исходных единицах | при равном покрытии лучше уже |
| `spearman_err_std` | ранговая корреляция $\lvert\text{ошибка}\rvert$ и предсказательного std | высокая — модель «знает», где ошибается; для постоянной дисперсии не определена (`NaN`) |

Два тонких места:

* **`+ np.log(ys)` в NLL.** Модель работает в стандартизованной шкале. При переходе к исходным единицам плотность меняется на множитель $1/s_y$, то есть к NLL добавляется $\ln s_y$. Без этого NLL, посчитанные в разных шкалах, были бы несравнимы.
* **`np.broadcast_to(var, y.shape)`.** У `point` и `ridge` дисперсия — одно число, а у `bayes` — вектор. Растяжение до формы `y` позволяет считать все методы одним кодом.

---

## 7. Организация экспериментов

Главная функция `run_scenario(name, X, y, tr, va, te, ...)` вызывается дважды (для `main` и `transfer`) и содержит три вложенных цикла (схема, многоточия обозначают пропущенный код):

```python
for seed in range(args.seeds):                 # 5 повторов
    order = ...                                # перестановка обучающих индексов для этого seed
    for frac in args.fracs:                    # 0.25, 0.5, 1.0
        ...нормализация по подвыборке...
        for d in args.dims:                    # 16, 32, 64
            model, info = train_encoder(...)   # 1 обучение
            ...point, ridge, bayes (3 значения alpha), bayes_valnoise...
```

Вспомогательная функция `add(...)` формирует одну строку результатов, объединяя общие поля запуска (`base`) с метриками:

```python
def add(method, alpha, mu_va, var_va, mu_te, var_te, **extra):
    r = dict(**base, method=method, alpha=alpha,
             val_nll=nll_gauss(yva, mu_va, var_va) + np.log(ys),
             **eval_metrics(yte, mu_te, var_te, ys), **extra)
    rows.append(r)
```

`base` содержит `run_id`, параметры запуска, число обучающих/валидационных/тестовых объектов, число параметров (`params_total`, `params_encoder`, `params_head`) и информацию об обучении (`epochs_run`, `best_epoch`, `n_updates`, `train_time`). `val_nll` — валидационный NLL; он нужен только для выбора $\alpha$ в `*_valsel`.

**Идентификатор запуска:**

```python
run_id = f"{name}_f{frac}_d{d}_s{seed}"       # например main_f1.0_d32_s0
```

Он связывает строку `runs.csv` с файлами `weights/<run_id>_*.pt/npz`, поэтому любое число в таблице можно проследить до конкретных весов.

**Эталонный запуск.** Для одного фиксированного режима (seed 0, полный объём, $d=$ `ref_d`, $\alpha=$ `ref_alpha`) дополнительно сохраняются прогнозы по каждому тестовому объекту:

```python
df = pd.DataFrame(dict(idx=te, y_true=yo, y_pred=mo, std_aleatoric=std_a,
                       std_epistemic=std_e, std_total=std_t, abs_err=np.abs(yo - mo)))
df["overconfident"] = df.abs_err > 1.96 * df.std_total
df["low_std_big_err"] = (df.abs_err > 1.96 * df.std_total) & (df.std_total < df.std_total.median())
```

* `overconfident` — объект, ошибка которого вышла за 95 %-интервал.
* `low_std_big_err` — то же самое, но **при малом** предсказательном std (ниже медианы). Это объекты, для которых модель была и уверена, и неправа — как раз то, что просит проанализировать задание.

Именно эти признаки печатаются в консоли как «большая ошибка при малом std: … из …».

---

## 8. Сохранение результатов

```python
np.savez(wdir / f"{run_id}_posterior.npz", xm=xm, xs=xs, ym=ym, ys=ys,
         **{f"m_a{a}": p["m"] for a, p in posts.items()},
         **{f"Sigma_a{a}": p["Sigma"] for a, p in posts.items()},
         **{f"s2_a{a}": p["s2"] for a, p in posts.items()})
torch.save(model.state_dict(), wdir / f"{run_id}_encoder.pt")
```

| Файл | Зачем |
|---|---|
| `<run_id>_encoder.pt` | лучшие по валидации веса энкодера и головы; нужны для получения признаков |
| `<run_id>_posterior.npz` | статистики нормализации и апостериор $(m,\Sigma_w,\sigma^2)$ для каждого $\alpha$; ключи вида `m_a0.01`, `Sigma_a1.0`, `s2_a100.0` |
| `<run_id>_last.pt` | последнее состояние обучения и данные для возобновления (раздел 4.3) |

Вместе `encoder.pt` и `posterior.npz` — это **полная обученная модель**: по ним `predict.py` восстанавливает прогноз без повторного обучения и без исходных данных. Таблицы (`runs.csv`, `training_logs.csv`, `predictions_*_ref.csv`) пишутся через `pandas.to_csv`, а `config.json`, `split_indices.json` и `figures/manifest.json` — в UTF-8.

---

## 9. Постобработка, графики, режимы командной строки

### 9.1. Выбор $\alpha$ по валидации и сводка

```python
def add_valsel(runs):
    parts = [runs]
    for base_m, new_m in (("bayes", "bayes_valsel"), ("bayes_valnoise", "bayes_valnoise_valsel")):
        b = runs[runs.method == base_m]
        if b.empty:
            continue
        idx = b.groupby(["scenario", "frac", "d", "seed"])["val_nll"].idxmin()
        sel = b.loc[idx].copy()
        sel["method"] = new_m
        sel["selected_alpha"] = sel["alpha"]
        sel["alpha"] = np.nan
        parts.append(sel)
    return pd.concat(parts, ignore_index=True)
```

Для каждого запуска `idxmin` выбирает строку с наименьшим `val_nll`, и она копируется как новая «метод»-строка. **Зачем `alpha = NaN`:** сводка `summarize` группирует строки по `alpha`; если оставить выбранное значение, строки `*_valsel` разваливаются на три группы по $\alpha$, в каждой по одному наблюдению, и стандартное отклонение становится `NaN`. Поэтому выбранное значение хранится отдельно в `selected_alpha`. Из-за этого число пустых `alpha` в `runs.csv` выросло с 180 до 270: это ожидаемо.

```python
def summarize(runs):
    metrics = ["rmse", "mae", "nll", "cov80", "width80", "cov95", "width95", "spearman_err_std",
               "aleatoric_var", "epistemic_var", "params_total", "epochs_run", "train_time"]
    g = runs.groupby(["scenario", "frac", "d", "method", "alpha"], dropna=False)[metrics]
    s = g.agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()
```

`dropna=False` сохраняет группы с пустым `alpha` (`point`, `ridge`, `*_valsel`). Столбцы итоговой таблицы называются `<метрика>_mean` и `<метрика>_std` (среднее и разброс по 5 seed).

### 9.2. Графики

`make_plots` строит семь рисунков и файл `manifest.json`:

| Рисунок | Что показывает |
|---|---|
| `rmse_vs_data.png`, `nll_vs_data.png`, `cov95_vs_data.png` | RMSE, NLL и покрытие 95 % в зависимости от объёма данных для всех методов (среднее ± std по seed), по сценариям |
| `variance_decomposition.png` | алеаторная ($\sigma^2$) и эпистемическая ($\phi^\top\Sigma_w\phi$) части для разных $\alpha$ (лог-шкала) |
| `error_vs_uncertainty.png` | $\lvert$ошибка$\rvert$ против предсказательного std для эталонного запуска; красная линия — граница $1{,}96\,s$ |
| `calibration.png` | номинальный уровень интервала против эмпирического покрытия; идеал — диагональ |
| `learning_curves.png` | train и val MSE по эпохам эталонного режима |

```python
manifest = {
    "cov95_vs_data.png": dict(common, table="tables/runs.csv", filter=f"d={d0}, mean±std по seed"),
    ...
}
json.dump(manifest, open(fig_dir / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
```

Манифест записывает для каждого рисунка таблицу-источник, фильтр и эталонный режим (требование «каждая таблица и график связываются с конфигурациями запусков»).

### 9.3. Параметры командной строки и конфигурации

```python
pre, _ = ap.parse_known_args()
if pre.config:
    cfg = json.load(open(pre.config, encoding="utf-8"))
    ap.set_defaults(**{k: v for k, v in cfg.items() if not k.startswith("_")})
return ap.parse_args()
```

Сначала читается только `--config`, значения из JSON становятся **значениями по умолчанию**, и затем разбираются остальные аргументы. Поэтому порядок приоритета такой: аргумент командной строки → значение из конфигурации → значение по умолчанию в коде. Ключи, начинающиеся с `_` (например `_comment`), игнорируются.

```bash
# полный эксперимент
python src/bayes_energy.py --config configs/default.json --data data/ENB2012_data.xlsx --out results
# то же, но три seed вместо пяти
python src/bayes_energy.py --config configs/default.json --data data/ENB2012_data.xlsx --out results3 --seeds 3
```

### 9.4. Режимы без обучения

```python
if args.summary_only:
    runs = pd.read_csv(out / "tables" / "runs.csv")
    ...
    summarize(runs).to_csv(out / "tables" / "summary.csv", index=False)
    return
if args.plots_only:
    saved = json.load(open(out / "config.json", encoding="utf-8"))
    for k in ("fracs", "dims", "alphas", "ref_d", "ref_alpha"):
        setattr(args, k, saved[k])
    ...
    make_plots(runs, logs, preds, out, args)
    return
```

Эти режимы читают готовые таблицы из `--out`, поэтому они выполняются за секунды. `--plots-only` берёт параметры сетки (`fracs`, `dims`, `alphas`, эталонный режим) из сохранённого `config.json` прогона, а не из текущих аргументов, чтобы графики соответствовали тому, как считались данные.

---

## 10. Применение модели: `predict.py`

```python
def load_run(weights_dir, run_id, alpha):
    wdir = Path(weights_dir)
    state = torch.load(wdir / f"{run_id}_encoder.pt", map_location="cpu")
    d = state["enc.4.weight"].shape[0]                     # размерность признаков
    model = Net(len(FEATURES), d)
    model.load_state_dict(state)
    model.eval()
    npz = np.load(wdir / f"{run_id}_posterior.npz")
    a = float(alpha)
    ...
```

* Размерность $d$ определяется **по самим весам**: слой `enc.4` — последний линейный слой энкодера, его число выходов и есть $d$. Так не нужно передавать $d$ вручную.
* Для выбранного `--alpha` берутся ключи `m_a<α>`, `Sigma_a<α>`, `s2_a<α>`; если такого $\alpha$ нет, скрипт сообщает, какие доступны.

```python
def predict(model, post, norm, X_raw, level=95, aleatoric_std=None):
    X = (np.asarray(X_raw, dtype=float) - norm["xm"]) / norm["xs"]       # та же нормализация, что при обучении
    Phi = get_features(model, X)
    A = np.hstack([Phi, np.ones((len(Phi), 1))])
    mu = A @ post["m"]
    epi = np.einsum("ij,jk,ik->i", A, post["Sigma"], A)
    ys = norm["ys"]
    mean = mu * ys + norm["ym"]                                          # обратно в исходные единицы
    std_a = np.full(len(mean), np.sqrt(post["s2"]) * ys if aleatoric_std is None else aleatoric_std)
    std_e = np.sqrt(epi) * ys
    std = np.sqrt(std_a ** 2 + std_e ** 2)
    z = stats.norm.ppf(0.5 + level / 200.0)
    return pd.DataFrame(dict(mean=mean, std_aleatoric=std_a, std_epistemic=std_e, std_total=std,
                             **{f"lo{level}": mean - z * std, f"hi{level}": mean + z * std}))
```

**Примеры вызова:**

```bash
# одно здание: X1..X8 по порядку
python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
    --x 0.76 661.5 416.5 122.5 7 4 0.25 3

# таблица зданий (столбцы X1..X8) -> прогнозы в CSV
python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
    --csv new_buildings.csv --out-csv predictions.csv

# интервал 80 % и своё (например валидационное) алеаторное std
python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
    --x 0.76 661.5 416.5 122.5 7 4 0.25 3 --level 80 --aleatoric-std 0.5
```

Для первого здания тестовой части в прогоне получилось: истина 35,64, прогноз 37,13, $s_a=0{,}35$, $s_e=0{,}07$, 95 %-интервал (36,43; 37,83).

**Практический смысл компонент:** `std_aleatoric` — «шум, который не убрать» (даже при бесконечных данных), `std_epistemic` — «чего модель не знает из-за ограниченных данных»; последняя убывает с ростом выборки. Если для нового здания `std_epistemic` заметно больше, чем в среднем, оно лежит в плохо изученной области.

---

## 11. Как читать и проверять результаты

### 11.1. Загрузка и сравнение методов

```python
import pandas as pd
runs = pd.read_csv("results/tables/runs.csv")
summ = pd.read_csv("results/tables/summary.csv")

# основная таблица: сценарий main, полный объём, d=32
t = summ[(summ.scenario == "main") & (summ.frac == 1.0) & (summ.d == 32)]
print(t[["method", "alpha", "rmse_mean", "rmse_std", "nll_mean", "cov95_mean"]]
      .round(3).to_string(index=False))
```

### 11.2. Недопокрытие: сравнить шум по обучению и по валидации

```python
# в runs.csv у bayes и ridge есть столбец aleatoric_var (шумовая дисперсия в исходных единицах^2)
a = runs[(runs.scenario == "main") & (runs.d == 32) & (runs.method == "bayes") & (runs.alpha == 1.0)]
r = runs[(runs.scenario == "main") & (runs.d == 32) & (runs.method == "ridge")]
print(a.groupby("frac").aleatoric_var.mean(), r.groupby("frac").aleatoric_var.mean())
# если σ² «bayes» (по train) заметно меньше σ² «ridge» (по val), интервалы bayes оказываются узкими
```

После повторного прогона то же можно сделать для `bayes_valnoise` (его `aleatoric_var` берётся из валидации) и сравнить `cov95` у `bayes` и `bayes_valnoise`.

### 11.3. Прослеживание строки таблицы до весов

```python
row = runs[(runs.method == "bayes") & (runs.alpha == 1.0)].iloc[0]
print(row.run_id, row.rmse, row.n_updates)          # например main_f0.25_d16_s0
# файлы этого запуска: results/weights/<run_id>_encoder.pt, _posterior.npz, _last.pt
```

### 11.4. Самопроверка математики (быстро, без обучения сети)

```python
import numpy as np, sys
sys.path.insert(0, "src")
import bayes_energy as be

rng = np.random.RandomState(1); n, d = 400, 8
Phi = np.tanh(rng.randn(n, d)); y = Phi @ rng.randn(d) + 0.3 * rng.randn(n)

post = be.fit_bayes(Phi, y, alpha=1.0)
A = be.design(Phi); P0 = be.prior_prec(d + 1, 1.0)

# 1) апостериорное среднее = ridge с lambda = alpha * sigma^2
m_ridge = np.linalg.solve(A.T @ A + post["s2"] * P0, A.T @ y)
print(np.allclose(post["m"], m_ridge))                        # True

# 2) средняя эпистемическая дисперсия на обучении = sigma^2 * p / n
_, s2, epi = be.bayes_predict(post, Phi)
print(epi.mean(), post["s2"] * (d + 1) / n)                   # совпадают (≈0.0022 в тесте)
print(np.sqrt(post["s2"]))                                    # ≈0.31 при шуме 0.3
```

В тестовом запуске оба равенства выполнились, а восстановленный шум (0,314) близок к истинному (0,3). Это подтверждает корректность формул апостериора, итерации MacKay и разложения дисперсии.

### 11.5. Чтение чекпойнта и апостериора вручную

```python
import torch, numpy as np
ck = torch.load("results/weights/main_f1.0_d32_s0_last.pt", weights_only=False)
print(ck["epoch"], ck["best_epoch"], ck["global_step"], ck["best_val_mse"])
print(ck.keys())      # model_state, optimizer_state, rng, args, ... (см. раздел 4.3)

post = np.load("results/weights/main_f1.0_d32_s0_posterior.npz")
print(post.files)     # xm, xs, ym, ys, m_a0.01, m_a1.0, m_a100.0, Sigma_a..., s2_a...
print(float(post["s2_a1.0"]))
```

`weights_only=False` нужен потому, что чекпойнт содержит состояние генератора NumPy, а `torch.load` в новых версиях по умолчанию загружает только тензоры. Загружайте так только файлы, созданные вами самими.

---

## 12. Типичные проблемы

| Симптом | Причина и решение |
|---|---|
| `UnicodeEncodeError: 'charmap' codec can't encode ...` при записи JSON (Windows) | `open()` без кодировки использует cp1252. Исправлено: все записи идут с `encoding="utf-8"`. Если ошибка осталась, убедитесь, что используете актуальный архив. |
| В `runs.csv` много пустых `alpha` | Ожидаемо: у `point`, `ridge` и `*_valsel` нет единого $\alpha$. Выбранное значение — в `selected_alpha`. |
| `std = NaN` в `summary.csv` у `bayes_valsel` | Была ошибка старой версии (строки делились по $\alpha$). Пересчёт без обучения: `--summary-only`. |
| `spearman_err_std = NaN` у `point`/`ridge` | Корреляция не определена при постоянной дисперсии — ожидаемо. |
| `для alpha=... нет апостериорного` в `predict.py` | В запуске считались другие $\alpha$. Скрипт печатает доступные значения. |
| `FileNotFoundError` для `<run_id>_encoder.pt` | `run_id` записывается с долей как `float`: `main_f1.0_d32_s0`, `main_f0.25_d16_s0` (а не `f1`). |
| `torch.load` ругается на `weights_only` | Для `*_last.pt` укажите `weights_only=False` (раздел 11.5). |
| Результаты немного отличаются между машинами | CPU-обучение не гарантирует побитового совпадения; различия должны быть в пределах разброса по seed. |
| Быстрая проверка выводит странные цифры | Режим `--synthetic` нужен только для проверки работоспособности кода. |
| Больше эпох ничего не изменило | В большинстве запусков остановка идёт по `patience`, а не по лимиту эпох; увеличивайте и терпение (`configs/long.json`). |

---

## 13. Что менялось по ходу работы

1. **Первая версия** — скрипт с полным циклом (данные, обучение, три выхода, метрики, графики).
2. **Первый прогон на реальных данных** — всё отработало; по результатам найдены: ошибка в сводке для `bayes_valsel`, недопокрытие интервалов `bayes` в `main` и сбой калибровки в `transfer`.
3. **Исправление сводки** — выбранный $\alpha$ вынесен в `selected_alpha`; добавлен режим `--summary-only`.
4. **Доработка под требования репозитория** — структура `src/configs/data/docs`, `README`, `requirements.txt`, конфигурации `--config`, чекпойнты `*_last.pt`, `run_id`, `n_updates`, расширенный `config.json`, режим `--plots-only`, манифест графиков, `predict.py`, метод `bayes_valnoise`.
5. **Исправление для Windows** — явная кодировка UTF-8 при записи файлов (найдено при пробном запуске на Windows).

---

## 14. Ограничения и идеи развития

* **Условность по энкодеру.** Неопределённость весов самой нейросети не входит в $s^2(x)$. Из-за этого величина ошибки при экстраполяции (сценарий `transfer`) недооценивается: ошибка там — это в основном смещение, а не дисперсия оценки весов. При этом сам факт сдвига эпистемическая часть отражает: группа сдвига в целом выделяется по эпистемическому std (раздел 16, `shift_detection.py`). Возможное развитие: ансамбль энкодеров или Laplace-аппроксимация всей сети (см. источник *Laplace Redux* в `DOCUMENTATION.md`).
* **Оценка $\sigma^2$.** По обучающей части она оптимистична; `bayes_valnoise` — первый шаг к исправлению. Более строгий вариант — оценивать шум на отложенных (кросс-валидационных) остатках, то есть обучать энкодер по частям.
* **Гомоскедастичность.** Модель предполагает постоянный шум; в данных он может зависеть от остекления. Можно предсказывать дисперсию отдельной головой.
* **Фиксированные гиперпараметры обучения.** lr, батч и patience не подбирались; для малых долей данных предел 200 эпох может быть недостаточным.
* **Данные.** 768 симулированных зданий и 8 признаков — это учебный масштаб, выводы нельзя переносить на реальные измерения.

---

## 15. Глоссарий

| Термин | Значение |
|---|---|
| **Энкодер** $\phi(x)$ | часть сети от входа до слоя признаков; после обучения заморожен |
| **Апостериор** | распределение весов выходного слоя после учёта данных: $\mathcal N(m,\Sigma_w)$ |
| **Приор** $\alpha$ | точность априорного распределения весов; большее $\alpha$ — сильнее притяжение весов к нулю |
| **Алеаторная неопределённость** | шум самих данных ($\sigma^2$); не уменьшается с ростом выборки |
| **Эпистемическая неопределённость** | неопределённость из-за нехватки данных ($\phi^\top\Sigma_w\phi$); убывает с ростом выборки |
| **Обоснованность (evidence)** | вероятность данных при данных гиперпараметрах; максимизация даёт оценку $\sigma^2$ |
| **NLL** | отрицательное логарифмическое правдоподобие тестовых значений |
| **Покрытие** | доля тестовых объектов внутри предсказательного интервала; для 95 %-интервала идеал 0,95 |
| **Калибровка** | соответствие номинального и фактического покрытия интервалов |
| **Экстраполяция / сдвиг** | тестовые объекты вне области обучающих значений (сценарий `transfer`) |
| **seed** | число, фиксирующее случайность (инициализацию, порядок батчей, состав подвыборки) |
| **run_id** | идентификатор одного обучения энкодера, например `main_f1.0_d32_s0` |

---

## 16. Дополнение: диагностика неопределённости и дополнительные эксперименты

Скрипт `src/diagnose_uncertainty.py` (нужны только NumPy, pandas, SciPy и matplotlib) читает готовые результаты и отвечает на вопрос, почему предсказательное std почти постоянно.

```python
def std_table(preds):
    ...
        rows.append(dict(
            scenario=sc, n_test=len(p), std_aleatoric=sa.iloc[0],
            std_total_min=st.min(), std_total_mean=st.mean(), std_total_max=st.max(),
            std_total_range_pct=100 * (st.max() - st.min()) / st.mean(), std_total_cv_pct=100 * st.std() / st.mean(),
            epi_share_of_var=float((se ** 2).mean() / (st ** 2).mean()),
            err_range_over_std_range=(p.abs_err.max() - p.abs_err.min()) / max(st.max() - st.min(), 1e-12),
            spearman_err_std_total=spearman(p.abs_err, st), spearman_err_std_epi=spearman(p.abs_err, se), ...))
```

Ключевые показатели: `std_total_range_pct` (размах std в процентах от среднего), `epi_share_of_var` (доля эпистемической части в дисперсии), `err_range_over_std_range` (во сколько раз размах ошибки больше размаха std) и корреляции Спирмена. Скрипт также строит `figures/std_diagnostics.png` и сохраняет `tables/scenario_comparison.csv` (сравнение методов по сценариям). Для `results` из полного прогона получается: размах std 9 % от среднего в `main` и 26 % в `transfer`, при размахе ошибки в 152 и 58 раз больше размаха std. Запуск:

```bash
python src/diagnose_uncertainty.py --results results
```

Конфигурации `configs/long.json` (1000 эпох, терпение 100) и `configs/holdouts.json` (другие признаки и значения для теста переноса) описаны в `docs/DOCUMENTATION.md`, раздел 7.2.

Скрипт `src/shift_detection.py` (нужны `torch` и исходные данные) проверяет, **замечает ли модель сдвиг**: порог выбирается как 95-й процентиль эпистемического std на валидации той же модели, затем считаются доля тестовых зданий выше порога, ложные тревоги на привычных зданиях (порог по половине валидации, оценка по другой), AUROC, корреляции Спирмена внутри группы и по объединению, покрытие и отношение реальной MSE к предсказанной дисперсии. Сценарий `main` служит контролем.

```bash
python src/shift_detection.py --results results_holdouts --data data/ENB2012_data.xlsx
```

Разбор того, почему слабая корреляция внутри группы не противоречит высокому обнаружению, приведён в `docs/DOCUMENTATION.md`, раздел 7.3.
