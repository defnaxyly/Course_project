#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Сравнение двух прогонов (например, базового и с большим числом эпох). torch не нужен.

    python src/compare_runs.py --a results --b results_long --labels default long

Прогоны сопоставляются по run_id (сценарий, доля данных, d, seed), поэтому разности парные.
Создаёт в каталоге --out (по умолчанию --b): tables/compare_<A>_vs_<B>.csv и figures/compare_<A>_vs_<B>.png.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["rmse", "nll", "cov95", "aleatoric_var"]


def pick(r, d, alpha):
    r = r[r.d == d]
    ok = r.method.isin(["point", "ridge"]) | (r.method.isin(["bayes", "bayes_valnoise"]) & np.isclose(r.alpha.fillna(-1), alpha))
    return r[ok & r.method.isin(["point", "ridge", "bayes", "bayes_valnoise"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="каталог результатов A (базовый)")
    ap.add_argument("--b", required=True, help="каталог результатов B")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    la, lb = args.labels
    out = Path(args.out or args.b)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    A = pick(pd.read_csv(Path(args.a) / "tables" / "runs.csv"), args.d, args.alpha).set_index(["run_id", "method"])
    B = pick(pd.read_csv(Path(args.b) / "tables" / "runs.csv"), args.d, args.alpha).set_index(["run_id", "method"])
    cols = METRICS + ["epochs_run", "n_updates", "train_time"]
    J = A[["scenario", "frac"] + cols].join(B[cols], lsuffix=f"_{la}", rsuffix=f"_{lb}", how="inner").reset_index()
    if J.empty:
        raise SystemExit("нет общих run_id: сравнивайте прогоны с одинаковыми сценариями, долями данных, d и seed")
    for c in cols:
        J[f"{c}_delta"] = J[f"{c}_{lb}"] - J[f"{c}_{la}"]
    g = J.groupby(["scenario", "frac", "method"])
    mean = g[[f"{c}_{x}" for c in cols for x in (la, lb)]].mean()
    delta = g[[f"{c}_delta" for c in cols]].agg(["mean", "std"])
    delta.columns = [f"{a}_{b}" for a, b in delta.columns]
    res = mean.join(delta).reset_index()
    res["n_pairs"] = g.size().values
    res.to_csv(out / "tables" / f"compare_{la}_vs_{lb}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    show = ["scenario", "frac", "method", f"rmse_{la}", f"rmse_{lb}", f"nll_{la}", f"nll_{lb}",
            f"cov95_{la}", f"cov95_{lb}", f"aleatoric_var_{la}", f"aleatoric_var_{lb}", f"epochs_run_{la}", f"epochs_run_{lb}"]
    print(f"== {la} против {lb} (d={args.d}, alpha={args.alpha}), среднее по seed, n_pairs=число общих запусков")
    print(res[show].round(3).to_string(index=False))
    print("\n== парные разности (B - A): среднее ± std по seed")
    print(res[["scenario", "frac", "method", "rmse_delta_mean", "rmse_delta_std", "nll_delta_mean", "cov95_delta_mean", "cov95_delta_std", "n_pairs"]].round(3).to_string(index=False))

    scs = list(res.scenario.unique())
    fig, axs = plt.subplots(len(scs), 3, figsize=(15, 3.8 * len(scs)), squeeze=False)
    for row, sc in zip(axs, scs):
        for ax, (c, ttl) in zip(row, [("rmse", "RMSE"), ("nll", "NLL"), ("cov95", "Покрытие 95%")]):
            for k, m in enumerate(["ridge", "bayes", "bayes_valnoise"]):
                q = res[(res.scenario == sc) & (res.method == m)].sort_values("frac")
                ax.plot(q.frac, q[f"{c}_{la}"], "o-", color=f"C{k}", label=f"{m}, {la}")
                ax.plot(q.frac, q[f"{c}_{lb}"], "s--", color=f"C{k}", label=f"{m}, {lb}")
            ax.set_xscale("log")
            ax.minorticks_off()
            fr = sorted(res.frac.unique())
            ax.set_xticks(fr)
            ax.set_xticklabels([f"{int(f * 100)}%" for f in fr])
            if c == "nll":
                ax.set_yscale("symlog", linthresh=1)
                ax.set_ylim(bottom=0)
            if c == "cov95":
                ax.axhline(0.95, color="k", ls=":")
            ax.set_title(f"{sc}: {ttl}")
            ax.set_xlabel("объём обучения")
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "figures" / f"compare_{la}_vs_{lb}.png", dpi=140)
    plt.close(fig)
    print(f"\nсохранено: tables/compare_{la}_vs_{lb}.csv, figures/compare_{la}_vs_{lb}.png в {out}")


if __name__ == "__main__":
    main()
