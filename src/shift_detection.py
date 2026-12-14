#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Замечает ли модель сдвиг? Проверка «порог неопределённости по валидации» (нужны torch и исходные данные).

Для каждого запуска (сценарий, seed) с сохранёнными весами:
  1. считается эпистемическое std  s_e(x) = sqrt(phi^T Sigma_w phi)  (в исходных единицах Y1) на валидации и на тесте;
     итоговое std при постоянной sigma^2 монотонно зависит от s_e внутри одной модели, поэтому ранжирование то же;
  2. порог = квантиль q (по умолчанию 0.95) от s_e на ВАЛИДАЦИИ (привычные здания этой же модели);
  3. измеряется доля тестовых зданий выше порога («необычные»), ложные тревоги на привычных зданиях,
     AUROC (отличает ли s_e валидацию от теста), корреляции Спирмена внутри группы и по объединению групп;
  4. отдельно: покрытие 95%-интервала и во сколько раз реальная MSE больше предсказанной дисперсии.

Сценарий main служит контролем (тест из того же распределения): доля выше порога около 1-q, AUROC около 0.5.

    python src/shift_detection.py --results results_holdouts --data data/ENB2012_data.xlsx
    python src/shift_detection.py --results results --synthetic       # проверка на синтетике (веса должны быть от такого же запуска)

Создаёт: tables/shift_detection_runs.csv, tables/shift_detection.csv, figures/shift_detection.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes_energy import FEATURES, TARGET, get_features, load_data   # noqa: E402
from predict import load_run                                          # noqa: E402


def auroc(neg, pos):
    """Вероятность того, что случайный объект из pos имеет больший счёт, чем из neg."""
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def false_alarm_halves(score_val, q, n_rep=200, seed=0):
    """Порог по случайной половине валидации, доля тревог на другой половине (честная оценка ложных тревог)."""
    rng = np.random.RandomState(seed)
    rates = []
    for _ in range(n_rep):
        p = rng.permutation(len(score_val))
        a, b = p[:len(p) // 2], p[len(p) // 2:]
        rates.append(np.mean(score_val[b] > np.quantile(score_val[a], q)))
    return float(np.mean(rates))


def scores(model, post, norm, X_raw, y_raw):
    """Прогноз, эпистемическое и итоговое std, модуль ошибки (исходные единицы)."""
    X = (np.asarray(X_raw, dtype=float) - norm["xm"]) / norm["xs"]
    Phi = get_features(model, X)
    A = np.hstack([Phi, np.ones((len(Phi), 1))])
    mu = A @ post["m"]
    epi = np.einsum("ij,jk,ik->i", A, post["Sigma"], A)
    ys = norm["ys"]
    mean = mu * ys + norm["ym"]
    s_e = np.sqrt(epi) * ys
    s_t = np.sqrt(post["s2"] * ys ** 2 + s_e ** 2)
    return dict(mean=mean, s_e=s_e, s_t=s_t, abs_err=np.abs(y_raw - mean))


def run_metrics(val, test, q):
    thr = float(np.quantile(val["s_e"], q))
    flag = test["s_e"] > thr
    pooled_err = np.concatenate([val["abs_err"], test["abs_err"]])
    pooled_s = np.concatenate([val["s_e"], test["s_e"]])
    return dict(
        threshold=thr,
        flag_test=float(flag.mean()),                         # доля «необычных» среди тестовых
        flag_val=float((val["s_e"] > thr).mean()),            # по построению около 1-q
        false_alarm_halves=false_alarm_halves(val["s_e"], q),
        auroc=auroc(val["s_e"], test["s_e"]),
        s_e_val_median=float(np.median(val["s_e"])), s_e_test_median=float(np.median(test["s_e"])),
        err_val_mean=float(val["abs_err"].mean()), err_test_mean=float(test["abs_err"].mean()),
        spearman_within_test=float(stats.spearmanr(test["abs_err"], test["s_e"])[0]),
        spearman_pooled=float(stats.spearmanr(pooled_err, pooled_s)[0]),
        err_flagged=float(test["abs_err"][flag].mean()) if flag.any() else np.nan,
        err_not_flagged=float(test["abs_err"][~flag].mean()) if (~flag).any() else np.nan,
        cov95_test=float((test["abs_err"] <= 1.96 * test["s_t"]).mean()),
        mse_over_pred_var=float((test["abs_err"] ** 2).mean() / (test["s_t"] ** 2).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/ENB2012_data.xlsx")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--quantile", type=float, default=0.95)
    args = ap.parse_args()
    res = Path(args.results)
    cfg = json.load(open(res / "config.json", encoding="utf-8"))
    frac = cfg["fracs"][-1]                                   # полный объём: нормализация и обучение по всей обучающей части
    splits = json.load(open(res / "split_indices.json", encoding="utf-8"))
    df = load_data(args.data, args.synthetic)
    X, y = df[FEATURES].values.astype(float), df[TARGET].values.astype(float)

    runs = pd.read_csv(res / "tables" / "runs.csv")
    sel = runs[(runs.method == "bayes") & np.isclose(runs.alpha, args.alpha) & (runs.d == args.d) & (runs.frac == frac)]
    rows, keep = [], {}
    for _, r in sel.sort_values(["scenario", "seed"]).iterrows():
        model, post, norm = load_run(res / "weights", r.run_id, args.alpha)
        sp = splits[r.scenario]
        val = scores(model, post, norm, X[sp["val"]], y[sp["val"]])
        test = scores(model, post, norm, X[sp["test"]], y[sp["test"]])
        m = run_metrics(val, test, args.quantile)
        rows.append(dict(scenario=r.scenario, seed=int(r.seed), run_id=r.run_id, n_val=len(sp["val"]), n_test=len(sp["test"]), **m))
        if int(r.seed) == 0:
            keep[r.scenario] = (val["s_e"], test["s_e"], m["threshold"])
    R = pd.DataFrame(rows)
    (res / "tables").mkdir(exist_ok=True)
    (res / "figures").mkdir(exist_ok=True)
    R.to_csv(res / "tables" / "shift_detection_runs.csv", index=False)
    cols = [c for c in R.columns if c not in ("scenario", "seed", "run_id")]
    g = R.groupby("scenario", sort=False)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    g = g.reset_index()
    g.to_csv(res / "tables" / "shift_detection.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = ["scenario", "n_test_mean", "flag_test_mean", "flag_test_std", "false_alarm_halves_mean", "auroc_mean",
            "spearman_within_test_mean", "spearman_pooled_mean", "cov95_test_mean", "mse_over_pred_var_mean"]
    g["n_test_mean"] = R.groupby("scenario", sort=False).n_test.mean().values
    print(f"== Обнаружение сдвига: порог = квантиль {args.quantile} эпистемического std на валидации (d={args.d}, alpha={args.alpha}), seed: {R.seed.nunique()}")
    print(g[show].round(3).to_string(index=False))
    print("\nflag_test — доля тестовых зданий выше порога; false_alarm_halves — ложные тревоги на привычных зданиях "
          "(порог по половине валидации, оценка по другой);\nauroc — различает ли s_e валидацию и тест (0.5 = нет, 1 = идеально); "
          "spearman_within_test — внутри тестовой группы; spearman_pooled — по объединению val+test;\n"
          "mse_over_pred_var — во сколько раз реальная MSE больше предсказанной дисперсии на тесте.")

    n = len(keep)
    fig, axs = plt.subplots(int(np.ceil(n / 3)), min(n, 3), figsize=(5.5 * min(n, 3), 3.8 * int(np.ceil(n / 3))), squeeze=False)
    for ax, (sc, (sv, st, thr)) in zip(axs.ravel(), keep.items()):
        top = np.quantile(np.concatenate([sv, st]), 0.995)
        bins = np.linspace(0, top, 30)
        ax.hist(sv, bins=bins, alpha=.6, density=True, label="валидация (привычные)")
        ax.hist(st, bins=bins, alpha=.6, density=True, label="тест (группа сдвига)")
        ax.axvline(thr, color="k", ls="--", label=f"порог q{args.quantile:g}")
        ax.set_title(f"{sc}: выше порога {np.mean(st > thr):.0%} теста")
        ax.set_xlabel("эпистемическое std")
        ax.legend(fontsize=7)
    for ax in axs.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(res / "figures" / "shift_detection.png", dpi=140)
    plt.close(fig)
    print("\nсохранено: tables/shift_detection_runs.csv, tables/shift_detection.csv, figures/shift_detection.png")


if __name__ == "__main__":
    main()
