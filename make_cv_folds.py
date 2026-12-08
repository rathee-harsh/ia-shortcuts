#!/usr/bin/env python3
"""
K-fold split of Bo Tr BY SCAN for cross-fitted deep features (cv_features.py).

Writes to <out_dir>/:
  folds.csv                    id, scan, fold (Tr rows only; Ts rows are never in a fold)
  labels_train_fold<k>.csv     every row EXCEPT fold k's Tr scans (other Tr folds + all Ts):
                               --labels_csv for finetune.py, so Ts stays the validation set
  labels_heldout_fold<k>.csv   fold k's Tr scans only: the cases model k never trained on
Folds: by scan (instance_id), so aneurysms of one scan are never split; stratified by whether
the scan contains a ruptured aneurysm; fixed seed.

Usage:
  python make_cv_folds.py --labels /path/bo_data_o/labels_with_rupture.csv \
      --out_dir runs_rupture/cv_folds --k 5 --seed 0
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out_dir", default="runs_rupture/cv_folds")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_prefix", default="Tr")
    ap.add_argument("--scan_column", default="instance_id")
    a = ap.parse_args()

    d = pd.read_csv(a.labels, dtype={"id": str, a.scan_column: str})
    if a.scan_column not in d:
        raise SystemExit(f"{a.labels}: no '{a.scan_column}' column (columns: {list(d.columns)})")
    is_tr = d["id"].str.startswith(a.train_prefix)
    scans = d[is_tr].groupby(a.scan_column)["ruptured"].apply(lambda s: int((s == "yes").any()))
    rng = np.random.default_rng(a.seed)
    fold_of = {}
    for lab in (0, 1):                                 # stratified: deal each class round-robin
        ids = scans[scans == lab].index.to_numpy()
        rng.shuffle(ids)
        for i, s in enumerate(ids):
            fold_of[s] = i % a.k

    os.makedirs(a.out_dir, exist_ok=True)
    f = pd.DataFrame({"id": d.loc[is_tr, "id"].values, "scan": d.loc[is_tr, a.scan_column].values})
    f["fold"] = f["scan"].map(fold_of).astype(int)
    f.to_csv(os.path.join(a.out_dir, "folds.csv"), index=False)
    fold_col = d[a.scan_column].map(fold_of).where(is_tr)
    for k in range(a.k):
        held = is_tr & (fold_col == k)
        d[~held].to_csv(os.path.join(a.out_dir, f"labels_train_fold{k}.csv"), index=False)
        d[held].to_csv(os.path.join(a.out_dir, f"labels_heldout_fold{k}.csv"), index=False)
        h = d[held]
        print(f"fold {k}: held out {len(h):4d} rows / {h[a.scan_column].nunique():4d} scans, "
              f"labelled {int(h['ruptured'].isin(['yes', 'no']).sum())}, ruptured {int((h['ruptured'] == 'yes').sum())}; "
              f"CNN trains on {int((is_tr & ~held).sum())} Tr rows")
    assert f.groupby("scan")["fold"].nunique().max() == 1
    print(f"-> {a.out_dir}/ (folds.csv, labels_train_fold*.csv, labels_heldout_fold*.csv)")


if __name__ == "__main__":
    main()