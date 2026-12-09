#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Применение обученной модели к новым зданиям: прогноз Heating Load (Y1) с интервалом.

Нужны файлы одного запуска из results/weights:
    <run_id>_encoder.pt     - веса энкодера (и головы point)
    <run_id>_posterior.npz  - нормализация, апостериор (m, Sigma_w, sigma^2) для каждого alpha
где run_id = <сценарий>_f<доля>_d<размерность>_s<seed>, например main_f1.0_d32_s0.

Примеры:
  python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
      --x 0.76 661.5 416.5 122.5 7 4 0.25 3
  python src/predict.py --weights-dir results/weights --run-id main_f1.0_d32_s0 --alpha 1 \
      --csv new_buildings.csv --out-csv predictions.csv          # столбцы X1..X8

Признаки в порядке: X1 (compactness), X2 (surface area), X3 (wall area), X4 (roof area),
X5 (height), X6 (orientation), X7 (glazing area), X8 (glazing distribution).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes_energy import FEATURES, Net, get_features   # noqa: E402


def load_run(weights_dir, run_id, alpha):
    wdir = Path(weights_dir)
    state = torch.load(wdir / f"{run_id}_encoder.pt", map_location="cpu")
    d = state["enc.4.weight"].shape[0]                     # размерность признаков
    model = Net(len(FEATURES), d)
    model.load_state_dict(state)
    model.eval()
    npz = np.load(wdir / f"{run_id}_posterior.npz")
    a = float(alpha)
    keys = [f"m_a{a}", f"Sigma_a{a}", f"s2_a{a}"]
    for k in keys:
        if k not in npz.files:
            avail = sorted(k_[3:] for k_ in npz.files if k_.startswith("m_a"))
            raise SystemExit(f"для alpha={a} в {run_id}_posterior.npz нет апостериора; доступные alpha: {avail}")
    post = dict(m=npz[keys[0]], Sigma=npz[keys[1]], s2=float(npz[keys[2]]))
    norm = dict(xm=npz["xm"], xs=npz["xs"], ym=float(npz["ym"]), ys=float(npz["ys"]))
    return model, post, norm


def predict(model, post, norm, X_raw, level=95, aleatoric_std=None):
    """X_raw: (n, 8) сырые признаки. Возвращает DataFrame в исходных единицах Y1.
    aleatoric_std: если задано (исх. ед.), заменяет sigma из апостериора (как в bayes_valnoise)."""
    X = (np.asarray(X_raw, dtype=float) - norm["xm"]) / norm["xs"]
    Phi = get_features(model, X)
    A = np.hstack([Phi, np.ones((len(Phi), 1))])
    mu = A @ post["m"]
    epi = np.einsum("ij,jk,ik->i", A, post["Sigma"], A)
    ys = norm["ys"]
    mean = mu * ys + norm["ym"]
    std_a = np.full(len(mean), np.sqrt(post["s2"]) * ys if aleatoric_std is None else aleatoric_std)
    std_e = np.sqrt(epi) * ys
    std = np.sqrt(std_a ** 2 + std_e ** 2)
    z = stats.norm.ppf(0.5 + level / 200.0)
    return pd.DataFrame(dict(mean=mean, std_aleatoric=std_a, std_epistemic=std_e, std_total=std,
                             **{f"lo{level}": mean - z * std, f"hi{level}": mean + z * std}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default="results/weights")
    ap.add_argument("--run-id", required=True, help="например main_f1.0_d32_s0")
    ap.add_argument("--alpha", type=float, default=1.0, help="одно из обученных значений: 0.01, 1, 100")
    ap.add_argument("--level", type=int, default=95, help="уровень интервала, %%")
    ap.add_argument("--aleatoric-std", type=float, default=None,
                    help="заменить алеаторное std (исх. ед.), например валидационное")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--x", type=float, nargs=8, metavar=tuple(FEATURES), help="8 признаков одного здания")
    g.add_argument("--csv", help="CSV со столбцами X1..X8")
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args()

    model, post, norm = load_run(args.weights_dir, args.run_id, args.alpha)
    if args.x is not None:
        X = np.array([args.x])
        names = None
    else:
        df = pd.read_csv(args.csv)
        X = df[FEATURES].values
        names = df
    res = predict(model, post, norm, X, args.level, args.aleatoric_std)
    if names is not None:
        res = pd.concat([names.reset_index(drop=True), res], axis=1)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    if args.out_csv:
        res.to_csv(args.out_csv, index=False)
        print(f"сохранено: {args.out_csv}")


if __name__ == "__main__":
    main()
