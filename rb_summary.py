#!/usr/bin/env python3
"""
Royal Brisbane transfer result: AUROC (stable vs unstable) of the Bo-trained shape models
(radiomics LR / GBT, mask-only CNN per seed and seed mean), with a stratified bootstrap 95% CI.

Usage:
  python rb_summary.py --pred_root runs_rupture/handcrafted_rb --models rad_shape_lr rad_shape_gbt \
      --cnn_root runs_rupture/cls --cnn S_scratch
"""
import os
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_root", default="runs_rupture/handcrafted_rb")
    ap.add_argument("--models", nargs="+", default=["rad_shape_lr", "rad_shape_gbt"])
    ap.add_argument("--set", default="rb")
    ap.add_argument("--cnn_root", default="runs_rupture/cls")
    ap.add_argument("--cnn", nargs="*", default=[], help="CNN configs (all seeds + seed-mean ensemble)")
    a = ap.parse_args()

    rows = []
    for mdl in a.models:
        p = os.path.join(a.pred_root, mdl, "eval", f"{a.set}_predictions.csv")
        if not os.path.exists(p):
            print(f"[skip] {p} not found")
            continue
        d = pd.read_csv(p)
        y, s = d["label"].astype(int).values, d["prob_positive"].values
        rows.append((f"{mdl} (Bo rupture-status model)", y, s))
    import glob
    for cfg in a.cnn:
        seeds = []
        for p in sorted(glob.glob(os.path.join(a.cnn_root, cfg, "seed*", "eval", f"{a.set}_predictions.csv"))):
            d = pd.read_csv(p).sort_values("case_id")
            seed = p.split(os.sep)[-3]
            rows.append((f"{cfg} {seed} (Bo mask-only CNN)", d["label"].astype(int).values, d["prob_positive"].values))
            seeds.append(d.set_index("case_id"))
        if not seeds:
            print(f"[skip] no {a.set}_predictions.csv under {a.cnn_root}/{cfg}/seed*/eval/")
        elif len(seeds) > 1:
            ens = pd.concat([s["prob_positive"] for s in seeds], axis=1).mean(axis=1)
            lab = seeds[0]["label"].reindex(ens.index)
            rows.append((f"{cfg} mean of {len(seeds)} seeds", lab.astype(int).values, ens.values))
    out = []
    for name, y, s in rows:
        auc = roc_auc_score(y, s)
        lo, hi = boot_ci(y, s)
        out.append(dict(score=name, n=len(y), n_unstable=int(y.sum()), auroc=auc, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(out)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))
    path = os.path.join(a.pred_root, f"{a.set}_summary.csv")
    os.makedirs(a.pred_root, exist_ok=True)
    res.to_csv(path, index=False)
    print(f"-> {path}")


if __name__ == "__main__":
    main()