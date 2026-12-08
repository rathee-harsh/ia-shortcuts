#!/usr/bin/env python3
"""
Learning-curve summary: external AUROC vs fraction of Bo Tr, CNN vs radiomics.

Reads the prediction files directly (columns label, prob_positive):
  CNN        <root>/cls/<CNN>_lc<f>/seed<s>/eval/<set>_predictions.csv   (f < 100)
             <root>/cls/<CNN>/seed<s>/eval/<set>_predictions.csv          (100%, seeds --seeds)
  radiomics  <root>/handcrafted_lc/<model>_f<f>_d<d>/eval/<set>_predictions.csv
Per fraction: mean and SD over seeds / draws (100% radiomics is one deterministic fit).

Writes <root>/summary/learning_curve.csv and learning_curve.png (one panel per set).

Usage: python lc_summary.py --root runs_rupture --cnn C_keep_r2_w120
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auroc(path):
    d = pd.read_csv(path)
    y, p = d["label"].astype(int).values, d["prob_positive"].values
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    ap.add_argument("--cnn", default="C_keep_r2_w120")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="seeds of the 100%% CNN point")
    ap.add_argument("--fracs", type=int, nargs="+", default=[25, 50, 75])
    ap.add_argument("--sets", nargs="+", default=["boext", "cmha", "ru"])
    ap.add_argument("--rad_models", nargs="+", default=["rad_all_gbt", "rad_shape_gbt", "rad_shape_lr", "rad_all_lasso"])
    a = ap.parse_args()

    rows = []
    for f in a.fracs + [100]:
        runs = ([(s, os.path.join(a.root, "cls", a.cnn, f"seed{s}")) for s in a.seeds] if f == 100 else
                [(int(re.search(r"seed(\d+)$", d).group(1)), d)
                 for d in sorted(glob.glob(os.path.join(a.root, "cls", f"{a.cnn}_lc{f}", "seed*")))])
        for s, d in runs:
            for st in a.sets:
                p = os.path.join(d, "eval", f"{st}_predictions.csv")
                if os.path.exists(p):
                    rows.append(dict(model=a.cnn, frac=f, rep=s, set=st, auroc=auroc(p)))
        for m in a.rad_models:
            for d in sorted(glob.glob(os.path.join(a.root, "handcrafted_lc", f"{m}_f{f}_d*"))):
                rep = int(re.search(r"_d(\d+)$", d).group(1))
                for st in a.sets:
                    p = os.path.join(d, "eval", f"{st}_predictions.csv")
                    if os.path.exists(p):
                        rows.append(dict(model=m, frac=f, rep=rep, set=st, auroc=auroc(p)))
    if not rows:
        raise SystemExit("no prediction files found -- run the LC training, eval_external.sh and lc_radiomics.sh first")
    df = pd.DataFrame(rows)
    s = df.groupby(["model", "set", "frac"])["auroc"].agg(["mean", "std", "count"]).reset_index()
    out = os.path.join(a.root, "summary")
    os.makedirs(out, exist_ok=True)
    s.to_csv(os.path.join(out, "learning_curve.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.float_format", "{:.3f}".format):
        print(s.pivot_table(index=["model", "set"], columns="frac", values="mean"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(a.sets), figsize=(4.2 * len(a.sets), 3.6), sharey=True)
    for ax, st in zip(np.atleast_1d(axs), a.sets):
        for m, g in s[s.set == st].groupby("model"):
            g = g.sort_values("frac")
            ax.errorbar(g["frac"], g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3,
                        lw=2.2 if m == a.cnn else 1.2, label=m)
        ax.axhline(0.5, color="grey", ls=":", lw=1)
        ax.set_title(st)
        ax.set_xlabel("% of Bo Tr scans")
        ax.set_xticks(a.fracs + [100])
    np.atleast_1d(axs)[0].set_ylabel("external AUROC (mean ± SD)")
    np.atleast_1d(axs)[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning_curve.png"), dpi=150)
    print(f"-> {out}/learning_curve.csv, learning_curve.png")


if __name__ == "__main__":
    main()