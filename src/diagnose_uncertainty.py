#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Диагностика предсказательной неопределённости по готовым результатам (torch не нужен).

Отвечает на вопросы: почему предсказательное std почти одинаково для всех зданий, откуда оно складывается
(алеаторная и эпистемическая части), связано ли оно с ошибкой и как это выглядит в разных сценариях переноса.

    python src/diagnose_uncertainty.py --results results
    python src/diagnose_uncertainty.py --results results_holdouts

Создаёт: tables/std_diagnostics.csv, tables/scenario_comparison.csv, figures/std_diagnostics.png.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def spearman(a, b):
    return float(stats.spearmanr(a, b)[0]) if np.ptp(b) > 1e-12 else np.nan


def load_preds(res):
    out = {}
    for f in sorted((res / "tables").glob("predictions_*_ref.csv")):
        out[f.name[len("predictions_"):-len("_ref.csv")]] = pd.read_csv(f)
    return out


def std_table(preds):
    rows = []
    for sc, p in preds.items():
        st, se, sa = p.std_total, p.std_epistemic, p.std_aleatoric
        rows.append(dict(
            scenario=sc, n_test=len(p), std_aleatoric=sa.iloc[0],
            std_total_min=st.min(), std_total_mean=st.mean(), std_total_max=st.max(),
            std_total_range_pct=100 * (st.max() - st.min()) / st.mean(), std_total_cv_pct=100 * st.std() / st.mean(),
            std_epi_min=se.min(), std_epi_mean=se.mean(), std_epi_max=se.max(),
            epi_share_of_var=float((se ** 2).mean() / (st ** 2).mean()),
            abs_err_median=p.abs_err.median(), abs_err_max=p.abs_err.max(),
            err_range_over_std_range=(p.abs_err.max() - p.abs_err.min()) / max(st.max() - st.min(), 1e-12),
            spearman_err_std_total=spearman(p.abs_err, st), spearman_err_std_epi=spearman(p.abs_err, se),
            frac_outside_95=float((p.abs_err > 1.96 * st).mean()), mean_bias=float((p.y_pred - p.y_true).mean())))
    return pd.DataFrame(rows)


def comparison_table(runs, d, frac, alpha):
    r = runs[(runs.d == d) & (runs.frac == frac)]
    keep = r[r.method.isin(["point", "ridge"]) |
             (r.method.isin(["bayes", "bayes_valnoise"]) & np.isclose(r.alpha.fillna(-1), alpha))]
    g = keep.groupby(["scenario", "method"])[["rmse", "nll", "cov80", "cov95", "width95"]].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    n = keep.groupby(["scenario", "method"]).n_test.first().rename("n_test")
    return g.join(n).reset_index()


def figure(preds, path):
    n = len(preds)
    fig, axs = plt.subplots(n, 3, figsize=(15, 3.6 * n), squeeze=False)
    for row, (sc, p) in zip(axs, preds.items()):
        a0, a1, a2 = row
        bins = 25
        a0.hist(p.std_total, bins=bins, alpha=.7, label="std_total")
        a0.hist(p.std_epistemic, bins=bins, alpha=.7, label="std_epistemic")
        a0.axvline(p.std_aleatoric.iloc[0], color="k", ls="--", label="std_aleatoric (постоянно)")
        a0.set_title(f"{sc}: из чего складывается std")
        a0.set_xlabel("std")
        a0.legend(fontsize=7)
        pad = 0.1 * max(np.ptp(p.std_total), 1e-3)
        a1.scatter(p.std_total, p.abs_err, s=10, alpha=.6)
        a1.set_xlim(p.std_total.min() - pad, p.std_total.max() + pad)
        a1.set_title(f"|ошибка| и std_total (ось x увеличена; Спирмен {spearman(p.abs_err, p.std_total):.2f})")
        a1.set_xlabel("std_total")
        a1.set_ylabel("|ошибка|")
        a2.scatter(p.std_epistemic, p.abs_err, s=10, alpha=.6, color="C1")
        a2.set_title(f"|ошибка| и std_epistemic (Спирмен {spearman(p.abs_err, p.std_epistemic):.2f})")
        a2.set_xlabel("std_epistemic")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()
    res = Path(args.results)
    preds = load_preds(res)
    if not preds:
        raise SystemExit(f"в {res}/tables нет файлов predictions_*_ref.csv")
    (res / "figures").mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    t = std_table(preds)
    t.to_csv(res / "tables" / "std_diagnostics.csv", index=False)
    print("== Разброс предсказательного std и его связь с ошибкой (эталонный запуск)")
    print(t.round(3).T.to_string(header=False) if len(t) == 1 else t.round(3).to_string(index=False))

    runs = pd.read_csv(res / "tables" / "runs.csv")
    c = comparison_table(runs, args.d, args.frac, args.alpha)
    c.to_csv(res / "tables" / "scenario_comparison.csv", index=False)
    print(f"\n== Сравнение сценариев (d={args.d}, доля {args.frac}, alpha={args.alpha}), среднее по seed")
    print(c[["scenario", "method", "n_test", "rmse_mean", "nll_mean", "cov80_mean", "cov95_mean"]].round(3).to_string(index=False))

    figure(preds, res / "figures" / "std_diagnostics.png")
    print("\nГрафик: figures/std_diagnostics.png; таблицы: tables/std_diagnostics.csv, tables/scenario_comparison.csv")


if __name__ == "__main__":
    main()
