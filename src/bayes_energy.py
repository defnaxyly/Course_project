#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Курсовая работа, вариант 9: байесовский выходной слой для оценки
энергопотребления зданий (UCI Energy Efficiency, цель Y1 = Heating Load).

Что делает скрипт
-----------------
1. Загружает данные (локальный файл .xlsx/.csv, либо ucimlrepo, либо --synthetic для проверки).
2. Два сценария:
     main     - случайное разбиение 70/15/15 (фиксированный split-seed, индексы сохраняются);
     transfer - тест = здания с максимальной долей остекления (X7), модель обучается заново
                на остальных данных (85/15 train/val).
3. Для каждого (объём обучения, d, seed):
     - MLP 8 -> 64 -> 32 -> d (tanh) -> 1, обучение MSE до 200 эпох с ранней остановкой;
     - энкодер phi(x) замораживается;
     - три выхода на замороженных признаках:
         point  : обученная линейная голова (+ постоянная дисперсия по валидационным остаткам),
         ridge  : ridge на тех же признаках (lambda по валидации; + постоянная дисперсия по вал. остаткам),
         bayes  : аналитическая байесовская линейная регрессия, приор N(0, alpha^-1 I),
                  alpha in {1e-2, 1, 1e2}; шумовая дисперсия sigma^2 оценивается по обучающей
                  выборке (максимизация обоснованности, MacKay) при фиксированном alpha - без теста.
   bayes_valnoise: то же апостериорное среднее и Sigma_w, но алеаторная часть - по остаткам валидации.
4. Метрики: RMSE, MAE, NLL, покрытие и ширина 80%/95% интервалов, связь |ошибка| и std,
   разложение s^2(x) = sigma^2 + phi(x)^T Sigma_w phi(x).
5. Сохраняет: config.json, split-индексы, журналы обучения, веса энкодера, апостериор,
   runs.csv, summary.csv, предсказания эталонного запуска, графики.

Запуск:
    python src/bayes_energy.py --config configs/default.json --data data/ENB2012_data.xlsx --out results
    python src/bayes_energy.py --config configs/quick.json --synthetic --out results_test   # быстрая проверка
    python src/bayes_energy.py --out results --summary-only      # пересчитать summary.csv
    python src/bayes_energy.py --out results --plots-only        # перестроить графики
"""
import argparse
import copy
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import scipy
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURES = [f"X{i}" for i in range(1, 9)]
TARGET = "Y1"                      # Heating Load; Y2 (Cooling Load) в вход не попадает
Z = {80: stats.norm.ppf(0.90), 95: stats.norm.ppf(0.975)}
BIAS_PREC = 1e-6                   # фиксированное правило: смещение практически не регуляризуется
SPLIT_SEED = 42
RIDGE_GRID = 10.0 ** np.arange(-4, 3.5, 0.5)


# --------------------------------------------------------------------------- данные
def load_data(path, synthetic):
    if synthetic:
        rng = np.random.RandomState(0)
        n = 768
        X = np.column_stack([
            rng.uniform(0.6, 1.0, n), rng.uniform(500, 820, n), rng.uniform(250, 420, n),
            rng.uniform(110, 220, n), rng.choice([3.5, 7.0], n), rng.randint(2, 6, n),
            rng.choice([0.0, 0.1, 0.25, 0.4], n), rng.randint(0, 6, n)])
        y = (30 * X[:, 0] + 0.02 * X[:, 3] + 15 * X[:, 6] + 4 * X[:, 4] * X[:, 6]
             + rng.randn(n) * (0.5 + 3 * X[:, 6]))
        df = pd.DataFrame(X, columns=FEATURES)
        df[TARGET] = y
        return df
    if path and Path(path).exists():
        df = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    else:
        from ucimlrepo import fetch_ucirepo      # pip install ucimlrepo (нужен интернет)
        ds = fetch_ucirepo(id=242)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df = df[FEATURES + [TARGET]].dropna().reset_index(drop=True)
    assert len(df) == 768, f"ожидалось 768 записей, получено {len(df)}"
    return df


def main_split(n, seed=SPLIT_SEED):
    p = np.random.RandomState(seed).permutation(n)
    a, b = int(0.70 * n), int(0.85 * n)
    return p[:a], p[a:b], p[b:]


def transfer_split(x, rule="max", seed=SPLIT_SEED):
    """Тест = здания, у которых признак x принимает экстремальное (max/min) или заданное значение.
    Остальные здания делятся на train/val (85/15); модель обучается заново."""
    if rule == "max":
        te = np.where(np.isclose(x, x.max()))[0]
    elif rule == "min":
        te = np.where(np.isclose(x, x.min()))[0]
    else:
        te = np.where(np.isclose(x, float(rule)))[0]
    assert 0 < len(te) < len(x), f"правило {rule!r}: тестовая часть пуста или совпадает со всеми данными"
    x7 = x
    rest = np.setdiff1d(np.arange(len(x7)), te)
    p = np.random.RandomState(seed).permutation(rest)
    a = int(0.85 * len(p))
    return p[:a], p[a:], te


# --------------------------------------------------------------------------- модель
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


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train_encoder(Xtr, ytr, Xva, yva, d, seed, args, log_rows, tag, ckpt_path=None):
    torch.manual_seed(seed)
    model = Net(Xtr.shape[1], d)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    mse = nn.MSELoss()
    best, best_state, bad, t0, ep_best = np.inf, None, 0, time.time(), 0
    steps_per_epoch = math.ceil(len(Xt) / args.batch)
    step = 0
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
    return model, dict(epochs_run=ep, best_epoch=ep_best, n_updates=step,
                       best_update=ep_best * steps_per_epoch, train_time=time.time() - t0)


@torch.no_grad()
def get_features(model, X):
    return model.features(torch.tensor(X, dtype=torch.float32)).double().numpy()


# --------------------------------------------------------------------------- выходные слои
def design(Phi):
    return np.hstack([Phi, np.ones((len(Phi), 1))])


def prior_prec(p, alpha):
    v = np.full(p, float(alpha))
    v[-1] = BIAS_PREC
    return np.diag(v)


def fit_bayes(Phi, y, alpha, n_iter=200, tol=1e-8):
    """w ~ N(0, alpha^-1 I), y = A w + eps, eps ~ N(0, s2).
    Апостериор: Sigma = (P0 + A^T A / s2)^-1, m = Sigma A^T y / s2.
    s2 - по обоснованности (MacKay) при фиксированном alpha: s2 = ||y - A m||^2 / (n - gamma)."""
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


def bayes_predict(post, Phi):
    A = design(Phi)
    mu = A @ post["m"]
    epi = np.einsum("ij,jk,ik->i", A, post["Sigma"], A)      # phi^T Sigma_w phi
    return mu, post["s2"], epi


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


# --------------------------------------------------------------------------- метрики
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


# --------------------------------------------------------------------------- сценарий
def run_scenario(name, X, y, tr, va, te, args, out, rows, logs, preds, refs):
    wdir = out / "weights"
    for seed in range(args.seeds):
        order = np.random.RandomState(1000 + seed).permutation(tr)      # вложенные подвыборки
        for frac in args.fracs:
            sub = order[:int(round(frac * len(order)))]
            xm, xs = X[sub].mean(0), X[sub].std(0)                      # нормализация - по обучающей части
            xs = np.where(xs < 1e-8, 1.0, xs)                           # признак, постоянный в обучении
            ym, ys = y[sub].mean(), y[sub].std()
            fx = lambda idx: (X[idx] - xm) / xs
            fy = lambda idx: (y[idx] - ym) / ys
            Xtr, ytr, Xva, yva, Xte, yte = fx(sub), fy(sub), fx(va), fy(va), fx(te), fy(te)
            for d in args.dims:
                tag = dict(scenario=name, frac=frac, d=d, seed=seed)
                run_id = f"{name}_f{frac}_d{d}_s{seed}"       # связывает строки таблиц с файлами весов
                model, info = train_encoder(Xtr, ytr, Xva, yva, d, seed, args, logs, tag,
                                            ckpt_path=wdir / f"{run_id}_last.pt")
                Ptr, Pva, Pte = (get_features(model, Z_) for Z_ in (Xtr, Xva, Xte))
                base = dict(run_id=run_id, **tag, n_train=len(sub), n_val=len(va), n_test=len(te),
                            params_total=n_params(model), params_encoder=n_params(model.enc),
                            params_head=n_params(model.head), **info)

                def add(method, alpha, mu_va, var_va, mu_te, var_te, **extra):
                    r = dict(**base, method=method, alpha=alpha,
                             val_nll=nll_gauss(yva, mu_va, var_va) + np.log(ys),
                             **eval_metrics(yte, mu_te, var_te, ys), **extra)
                    rows.append(r)

                # --- point: обученная голова + постоянная дисперсия по валидационным остаткам
                with torch.no_grad():
                    mu_va_pt = model(torch.tensor(Xva, dtype=torch.float32)).double().numpy()
                    mu_te_pt = model(torch.tensor(Xte, dtype=torch.float32)).double().numpy()
                s2_pt = max(float(np.mean((yva - mu_va_pt) ** 2)), 1e-6)
                add("point", np.nan, mu_va_pt, s2_pt, mu_te_pt, s2_pt,
                    aleatoric_var=s2_pt * ys ** 2, epistemic_var=0.0)

                # --- ridge на тех же признаках
                w, lam = fit_ridge(Ptr, ytr, Pva, yva)
                mu_va_r, mu_te_r = design(Pva) @ w, design(Pte) @ w
                s2_r = max(float(np.mean((yva - mu_va_r) ** 2)), 1e-6)
                add("ridge", np.nan, mu_va_r, s2_r, mu_te_r, s2_r,
                    aleatoric_var=s2_r * ys ** 2, epistemic_var=0.0, ridge_lambda=lam)

                # --- аналитический байесовский выход
                posts = {}
                for alpha in args.alphas:
                    post = fit_bayes(Ptr, ytr, alpha)
                    posts[alpha] = post
                    mu_va_b, s2b, epi_va = bayes_predict(post, Pva)
                    mu_te_b, _, epi_te = bayes_predict(post, Pte)
                    add("bayes", alpha, mu_va_b, s2b + epi_va, mu_te_b, s2b + epi_te,
                        aleatoric_var=s2b * ys ** 2, epistemic_var=float(np.mean(epi_te)) * ys ** 2,
                        sigma2_std=s2b)
                    # то же апостериорное среднее, но алеаторная часть - по валидационным остаткам
                    s2v = max(float(np.mean((yva - mu_va_b) ** 2)), 1e-6)
                    add("bayes_valnoise", alpha, mu_va_b, s2v + epi_va, mu_te_b, s2v + epi_te,
                        aleatoric_var=s2v * ys ** 2,
                        epistemic_var=float(np.mean(epi_te)) * ys ** 2, sigma2_std=s2v)
                    if (seed == 0 and frac == args.fracs[-1] and d == args.ref_d
                            and np.isclose(alpha, args.ref_alpha)):
                        yo, mo = yte * ys + ym, mu_te_b * ys + ym
                        std_a = np.sqrt(s2b) * ys
                        std_e = np.sqrt(epi_te) * ys
                        std_t = np.sqrt(s2b + epi_te) * ys
                        df = pd.DataFrame(dict(idx=te, y_true=yo, y_pred=mo, std_aleatoric=std_a,
                                               std_epistemic=std_e, std_total=std_t,
                                               abs_err=np.abs(yo - mo)))
                        df["overconfident"] = df.abs_err > 1.96 * df.std_total
                        df["low_std_big_err"] = (df.abs_err > 1.96 * df.std_total) & \
                                                (df.std_total < df.std_total.median())
                        preds[name] = df
                        refs[name] = dict(model=model, post=post, xm=xm, xs=xs, ym=ym, ys=ys)

                np.savez(wdir / f"{run_id}_posterior.npz", xm=xm, xs=xs, ym=ym, ys=ys,
                         **{f"m_a{a}": p["m"] for a, p in posts.items()},
                         **{f"Sigma_a{a}": p["Sigma"] for a, p in posts.items()},
                         **{f"s2_a{a}": p["s2"] for a, p in posts.items()})
                torch.save(model.state_dict(), wdir / f"{run_id}_encoder.pt")
            print(f"[{name}] seed={seed} frac={frac} готово", flush=True)


# --------------------------------------------------------------------------- пост-обработка
def add_valsel(runs):
    """alpha выбирается по валидационному NLL внутри каждого запуска (для bayes и bayes_valnoise).
    Выбранное значение хранится в selected_alpha, а alpha=NaN, иначе сводка делится по alpha."""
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


def summarize(runs):
    metrics = ["rmse", "mae", "nll", "cov80", "width80", "cov95", "width95", "spearman_err_std",
               "aleatoric_var", "epistemic_var", "params_total", "epochs_run", "train_time"]
    g = runs.groupby(["scenario", "frac", "d", "method", "alpha"], dropna=False)[metrics]
    s = g.agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    return s.reset_index()


# --------------------------------------------------------------------------- графики
def grid(n, w=5.5, h=4.0, ncols=3):
    """Сетка осей для n панелей; лишние оси скрываются. Возвращает fig и плоский список осей."""
    nc = min(n, ncols)
    nr = int(math.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False)
    flat = list(axs.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat


def scen_label(sc):
    if sc == "transfer":
        return "X7:max"
    if sc.startswith("transfer_"):
        feat, rule = sc[len("transfer_"):].split("_", 1)
        return f"{feat}:{rule}"
    return sc


def make_scenario_plots(runs, preds, out, args):
    """Сравнение сценариев (main и переносы) при эталонной размерности и последней доле данных."""
    fig_dir = out / "figures"
    d0, a0, f0 = args.ref_d, args.ref_alpha, args.fracs[-1]
    scs = list(runs.scenario.unique())
    R = runs[(runs.d == d0) & (runs.frac == f0)]
    methods = [("point", "point (const σ²)"), ("ridge", "ridge (const σ²)"),
               ("bayes", f"Bayes α={a0:g}"), ("bayes_valnoise", f"Bayes, σ² по val, α={a0:g}")]

    def pick(m):
        x = R[R.method == m]
        return x if m in ("point", "ridge") else x[np.isclose(x.alpha, a0)]

    xs = np.arange(len(scs))
    labels = [scen_label(sc) for sc in scs]
    # --- 1. метрики по сценариям
    fig, axs = plt.subplots(2, 2, figsize=(max(10, 1.5 * len(scs) + 5), 8.5))
    w = 0.8 / len(methods)
    for ax, (col, ttl) in zip(axs.ravel(), [("rmse", "RMSE (лог. шкала)"), ("nll", "NLL (symlog)"),
                                            ("cov95", "Покрытие 95%-интервала"), ("width95", "Средняя ширина 95%-интервала")]):
        for k, (m, lab) in enumerate(methods):
            g = pick(m).groupby("scenario")[col].agg(["mean", "std"]).reindex(scs)
            ax.bar(xs - 0.4 + w / 2 + k * w, g["mean"], w, yerr=g["std"].fillna(0), capsize=2, label=lab)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title(ttl)
        if col == "rmse":
            ax.set_yscale("log")
        if col == "nll":
            ax.set_yscale("symlog", linthresh=1)
            ax.set_ylim(bottom=0)
        if col == "cov95":
            ax.axhline(0.95, color="k", ls=":")
            ax.set_ylim(0, 1.05)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Сравнение сценариев: d={d0}, доля данных {f0:g}, среднее ± std по seed")
    fig.tight_layout()
    fig.savefig(fig_dir / "scenarios_metrics.png", dpi=150)
    plt.close(fig)

    # --- 2. дисперсия, смещение и разброс std по сценариям
    B = pick("bayes").groupby("scenario")[["aleatoric_var", "epistemic_var", "rmse"]].mean().reindex(scs)
    fig, axs = plt.subplots(1, 3, figsize=(max(15, 2.2 * len(scs) + 6), 4.8))
    ax = axs[0]
    ax.bar(xs - 0.2, B.aleatoric_var, 0.4, label="σ² (алеаторная)")
    ax.bar(xs + 0.2, B.epistemic_var, 0.4, label="φᵀΣφ (эпистемическая)")
    ax.scatter(xs, B.rmse ** 2, marker="D", color="k", zorder=3, label="реальная MSE на тесте")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Предсказанная дисперсия и реальная ошибка")
    ax.set_ylabel("исх. единицы²")
    ax.legend(fontsize=7)
    ax = axs[1]
    bias = [float((preds[sc].y_pred - preds[sc].y_true).mean()) if sc in preds else np.nan for sc in scs]
    ax.bar(xs, bias, color=["C3" if b < 0 else "C0" for b in bias])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Среднее смещение прогноза (эталонный запуск)")
    ax.set_ylabel("прогноз − истина")
    ax = axs[2]
    for i, sc in enumerate(scs):
        if sc in preds:
            st = preds[sc].std_total
            ax.vlines(i, st.min(), st.max(), color="C0", lw=6, alpha=.6)
            ax.scatter(i, preds[sc].std_aleatoric.iloc[0], marker="_", s=300, color="k", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title("Диапазон std_total (синяя полоса) и σ (чёрная черта)")
    ax.set_ylabel("предсказательное std")
    fig.tight_layout()
    fig.savefig(fig_dir / "scenarios_variance_bias.png", dpi=150)
    plt.close(fig)


def make_plots(runs, logs, preds, out, args):
    fig_dir = out / "figures"
    scenarios = list(runs.scenario.unique())
    d0, a0 = args.ref_d, args.ref_alpha

    def line(ax, df, col, label, **kw):
        if df.empty:
            return
        g = df.groupby("frac")[col].agg(["mean", "std"]).fillna(0)
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=label, **kw)

    if len(args.fracs) > 1:      # при одной доле данных линии «от объёма» вырождаются в точки
        # 1. RMSE / NLL / покрытие 95% от объёма данных
        for col, ttl in [("rmse", "RMSE"), ("nll", "NLL"), ("cov95", "Покрытие 95% интервала")]:
            fig, axs = grid(len(scenarios))
            for ax, sc in zip(axs, scenarios):
                R = runs[(runs.scenario == sc) & (runs.d == d0)]
                line(ax, R[R.method == "point"], col, "point (const σ²)")
                line(ax, R[R.method == "ridge"], col, "ridge (const σ²)")
                for a in args.alphas:
                    line(ax, R[(R.method == "bayes") & np.isclose(R.alpha, a)], col, f"Bayes α={a:g}")
                line(ax, R[(R.method == "bayes_valnoise") & np.isclose(R.alpha, a0)], col,
                     f"Bayes, σ² по val, α={a0:g}", ls="--", color="k")
                if col == "cov95":
                    ax.axhline(0.95, color="k", ls=":")
                ax.set_xscale("log")
                ax.minorticks_off()
                ax.set_xticks(args.fracs)
                ax.set_xticklabels([f"{int(f * 100)}%" for f in args.fracs])
                ax.set_title(f"{sc}, d={d0}")
                ax.set_xlabel("объём обучения")
                ax.set_ylabel(ttl)
                ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{col}_vs_data.png", dpi=150)
            plt.close(fig)

        # 2. Разложение дисперсии: алеаторная и эпистемическая
        fig, axs = grid(len(scenarios))
        for ax, sc in zip(axs, scenarios):
            R = runs[(runs.scenario == sc) & (runs.d == d0) & (runs.method == "bayes")]
            for a in args.alphas:
                Ra = R[np.isclose(R.alpha, a)]
                line(ax, Ra, "aleatoric_var", f"σ², α={a:g}", ls="-")
                line(ax, Ra, "epistemic_var", f"φᵀΣφ, α={a:g}", ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.minorticks_off()
            ax.set_xticks(args.fracs)
            ax.set_xticklabels([f"{int(f * 100)}%" for f in args.fracs])
            ax.set_title(f"{sc}: разложение s²(x), d={d0}")
            ax.set_xlabel("объём обучения")
            ax.set_ylabel("средняя дисперсия (исх. единицы²)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / "variance_decomposition.png", dpi=150)
        plt.close(fig)

    # 3. Ошибка и неопределённость, 4. калибровка (эталонный запуск)
    if preds:
        fig, axs = grid(len(preds), h=4.5)
        fig2, axs2 = plt.subplots(1, 1, figsize=(5, 4.5))
        for ax, (sc, df) in zip(axs, preds.items()):
            ax.scatter(df.std_total, df.abs_err, s=10, alpha=.6)
            xmax = df.std_total.max() * 1.6
            ax.set_xlim(0, xmax)
            ax.set_ylim(0, df.abs_err.max() * 1.1)
            ax.plot([0, xmax], [0, 1.96 * xmax], "r--", lw=1, label="|err| = 1.96·std")
            ax.set_xlabel("предсказательное std")
            ax.set_ylabel("|ошибка|")
            ax.set_title(f"{sc} (α={a0:g}, d={d0})")
            ax.legend(fontsize=8)
            levels = np.linspace(0.05, 0.99, 20)
            cov = [np.mean(df.abs_err <= stats.norm.ppf(0.5 + l / 2) * df.std_total) for l in levels]
            axs2.plot(levels, cov, marker=".", label=sc)
        axs2.plot([0, 1], [0, 1], "k:")
        axs2.set_xlabel("номинальный уровень")
        axs2.set_ylabel("эмпирическое покрытие")
        axs2.set_title("Калибровка интервалов")
        axs2.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "error_vs_uncertainty.png", dpi=150)
        fig2.tight_layout()
        fig2.savefig(fig_dir / "calibration.png", dpi=150)
        plt.close(fig)
        plt.close(fig2)

    # 5. Кривые обучения эталонного запуска
    L = logs[(logs.d == d0) & (logs.seed == 0) & (logs.frac == args.fracs[-1])]
    fig, axs = grid(len(scenarios))
    for ax, sc in zip(axs, scenarios):
        l = L[L.scenario == sc]
        ax.plot(l.epoch, l.train_mse, label="train MSE")
        ax.plot(l.epoch, l.val_mse, label="val MSE")
        ax.set_yscale("log")
        ax.set_title(sc)
        ax.set_xlabel("эпоха")
        ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curves.png", dpi=150)
    plt.close(fig)

    # манифест: какому графику какие таблицы и конфигурация соответствуют
    common = dict(config="config.json", runs="tables/runs.csv (run_id -> weights/<run_id>_*.pt/npz)",
                  reference=dict(d=d0, alpha=a0, seed=0, frac=args.fracs[-1]))
    manifest = {
        "rmse_vs_data.png": dict(common, table="tables/runs.csv", filter=f"d={d0}, mean±std по seed"),
        "nll_vs_data.png": dict(common, table="tables/runs.csv", filter=f"d={d0}, mean±std по seed"),
        "cov95_vs_data.png": dict(common, table="tables/runs.csv", filter=f"d={d0}, mean±std по seed"),
        "variance_decomposition.png": dict(common, table="tables/runs.csv", filter=f"method=bayes, d={d0}"),
        "error_vs_uncertainty.png": dict(common, table="tables/predictions_<scenario>_ref.csv"),
        "calibration.png": dict(common, table="tables/predictions_<scenario>_ref.csv"),
        "learning_curves.png": dict(common, table="tables/training_logs.csv", filter=f"d={d0}, seed=0"),
    }
    if len(scenarios) > 1:
        make_scenario_plots(runs, preds, out, args)
        manifest["scenarios_metrics.png"] = dict(common, table="tables/runs.csv", filter=f"d={d0}, доля данных {args.fracs[-1]:g}, mean±std по seed")
        manifest["scenarios_variance_bias.png"] = dict(common, table="tables/runs.csv и tables/predictions_<scenario>_ref.csv")
    manifest = {k: v for k, v in manifest.items() if (fig_dir / k).exists()}
    json.dump(manifest, open(fig_dir / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- пример применения
def predict_with_interval(model, post, xm, xs, ym, ys, x_raw, level=95):
    """Пример применения: сырые признаки (8,) -> среднее, std компонент и интервал в исходных единицах."""
    x = ((np.asarray(x_raw, dtype=float) - xm) / xs)[None, :]
    phi = get_features(model, x)
    mu, s2, epi = bayes_predict(post, phi)
    mean = mu[0] * ys + ym
    std_a, std_e = np.sqrt(s2) * ys, np.sqrt(epi[0]) * ys
    std = np.sqrt(std_a ** 2 + std_e ** 2)
    z = Z[level]
    return dict(mean=mean, std_aleatoric=std_a, std_epistemic=std_e, std_total=std,
                interval=(mean - z * std, mean + z * std))


# --------------------------------------------------------------------------- main
def cpu_name():
    try:
        for line in open('/proc/cpuinfo', encoding='utf-8'):
            if line.lower().startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="JSON с значениями параметров по умолчанию (configs/*.json)")
    ap.add_argument("--data", default="ENB2012_data.xlsx")
    ap.add_argument("--synthetic", action="store_true", help="синтетические данные для проверки кода")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--alphas", type=float, nargs="+", default=[1e-2, 1.0, 1e2])
    ap.add_argument("--transfer", nargs="+", default=["X7:max"], metavar="ПРИЗНАК:ПРАВИЛО",
                    help="сценарии переноса: тест = здания с max / min / заданным значением признака, "
                         "например X7:max (по умолчанию), X7:min, X6:5, X1:min; сценарий X7:max называется transfer")
    ap.add_argument("--ref-d", type=int, default=32)
    ap.add_argument("--ref-alpha", type=float, default=1.0)
    ap.add_argument("--summary-only", action="store_true",
                    help="пересчитать summary.csv из готового runs.csv (без обучения)")
    ap.add_argument("--plots-only", action="store_true",
                    help="перестроить графики из готовых таблиц в --out (без обучения)")
    pre, _ = ap.parse_known_args()
    if pre.config:
        cfg = json.load(open(pre.config, encoding="utf-8"))
        ap.set_defaults(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    return ap.parse_args()


def main():
    args = parse()
    out = Path(args.out)
    if args.summary_only:
        runs = pd.read_csv(out / "tables" / "runs.csv")
        m = runs.method == "bayes_valsel"
        if "selected_alpha" not in runs:                       # runs.csv старого формата
            runs["selected_alpha"] = np.where(m, runs["alpha"], np.nan)
            runs.loc[m, "alpha"] = np.nan
        runs.to_csv(out / "tables" / "runs.csv", index=False)
        summarize(runs).to_csv(out / "tables" / "summary.csv", index=False)
        print("summary.csv пересчитан")
        return
    if args.plots_only:
        saved = json.load(open(out / "config.json", encoding="utf-8"))
        for k in ("fracs", "dims", "alphas", "ref_d", "ref_alpha"):
            setattr(args, k, saved[k])
        (out / "figures").mkdir(exist_ok=True)
        runs = pd.read_csv(out / "tables" / "runs.csv")
        logs = pd.read_csv(out / "tables" / "training_logs.csv")
        preds = {sc: pd.read_csv(out / "tables" / f"predictions_{sc}_ref.csv")
                 for sc in runs.scenario.unique() if (out / "tables" / f"predictions_{sc}_ref.csv").exists()}
        make_plots(runs, logs, preds, out, args)
        print("графики перестроены")
        return
    for sub in ("weights", "figures", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    df = load_data(args.data, args.synthetic)
    X, y = df[FEATURES].values.astype(float), df[TARGET].values.astype(float)

    splits = {"main": main_split(len(df))}
    for spec in args.transfer:                      # например X7:max, X1:min, X6:5
        feat, rule = spec.split(":")
        name = "transfer" if (feat, rule) == ("X7", "max") else f"transfer_{feat}_{rule}"
        splits[name] = transfer_split(X[:, FEATURES.index(feat)], rule)
    json.dump({k: dict(train=v[0].tolist(), val=v[1].tolist(), test=v[2].tolist())
               for k, v in splits.items()}, open(out / "split_indices.json", "w", encoding="utf-8"))
    json.dump(dict(vars(args), split_seed=SPLIT_SEED, bias_prior_precision=BIAS_PREC,
                   ridge_grid=RIDGE_GRID.tolist(), torch=torch.__version__, numpy=np.__version__,
                   pandas=pd.__version__, scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                   python=platform.python_version(), device="cpu", cpu=cpu_name(),
                   platform=platform.platform(), torch_threads=1,
                   lr_schedule="constant (scheduler is not used)",
                   updates="per run: n_updates = epochs_run * ceil(n_train / batch), see runs.csv",
                   noise_variance_valnoise="bayes_valnoise: posterior mean/Sigma_w as in bayes, aleatoric part = mean squared validation residual",
                   noise_variance="evidence maximisation (MacKay) on train, fixed alpha; no test data",
                   encoder="8-64-32-d, ReLU, tanh features; head Linear(d,1)"),
              open(out / "config.json", "w", encoding="utf-8"), indent=2)

    rows, logs, preds, refs = [], [], {}, {}
    for name, (tr, va, te) in splits.items():
        print(f"== сценарий {name}: train={len(tr)} val={len(va)} test={len(te)}")
        run_scenario(name, X, y, tr, va, te, args, out, rows, logs, preds, refs)

    runs = add_valsel(pd.DataFrame(rows))
    logs = pd.DataFrame(logs)
    runs.to_csv(out / "tables" / "runs.csv", index=False)
    logs.to_csv(out / "tables" / "training_logs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / "tables" / "summary.csv", index=False)
    for sc, p in preds.items():
        p.to_csv(out / "tables" / f"predictions_{sc}_ref.csv", index=False)
        n_bad = int(p.low_std_big_err.sum())
        print(f"[{sc}] большая ошибка при малом std: {n_bad} из {len(p)} объектов "
              f"(доля вне 95% интервала: {p.overconfident.mean():.3f})")
    make_plots(runs, logs, preds, out, args)

    # пример применения модели
    if "main" in refs:
        r = refs["main"]
        te = splits["main"][2]
        res = predict_with_interval(r["model"], r["post"], r["xm"], r["xs"], r["ym"], r["ys"], X[te[0]])
        print("\nПример применения (первое здание тестовой части):")
        print(f"  признаки: {X[te[0]]}\n  истина: {y[te[0]]:.2f}")
        print(f"  прогноз: {res['mean']:.2f}, std алеаторная={res['std_aleatoric']:.2f}, "
              f"эпистемическая={res['std_epistemic']:.2f}, 95% интервал="
              f"({res['interval'][0]:.2f}, {res['interval'][1]:.2f})")

    show = summary[(summary.d == args.ref_d) & (summary.frac == args.fracs[-1])]
    cols = ["scenario", "method", "alpha", "rmse_mean", "rmse_std", "nll_mean", "cov95_mean", "width95_mean"]
    print("\nИтог (эталонная размерность, полный объём данных):")
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
