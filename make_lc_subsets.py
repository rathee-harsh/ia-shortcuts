#!/usr/bin/env python3
"""
Nested training subsets of Bo Tr for a learning curve (CNN and radiomics on the SAME cases).

For every draw d (= the CNN seed later) the Tr SCANS (instance_id) are shuffled once,
stratified by whether the scan contains a ruptured aneurysm, and the first f% are kept, so the
subsets are nested (25% inside 50% inside 75%). Aneurysms of one scan are never split.
Bo Ts is always kept complete (it stays the validation set).

Writes to <out_dir>/:
  labels_lc_f<f>_d<d>.csv      --labels_csv for finetune.py (kept Tr rows + all Ts rows)
  radiomics_lc_f<f>_d<d>.csv   the same cases from --radiomics (for radiomics_baseline.py --internal)
  subsets.csv                  id, draw, rank (a Tr case is in the f% subset if rank < f/100)

Usage:
  python make_lc_subsets.py --labels $BO/labels_with_rupture.csv --radiomics $BO/radiomics_120.csv \
      --out_dir runs_rupture/lc_subsets --fracs 25 50 75 --draws 1 2 3
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--radiomics", default=None, help="Bo radiomics CSV (case_id column); optional")
    ap.add_argument("--out_dir", default="runs_rupture/lc_subsets")
    ap.add_argument("--fracs", type=int, nargs="+", default=[25, 50, 75], help="percent of Tr scans")
    ap.add_argument("--draws", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--train_prefix", default="Tr")
    ap.add_argument("--scan_column", default="instance_id")
    a = ap.parse_args()

    d = pd.read_csv(a.labels, dtype={"id": str, a.scan_column: str})
    if a.scan_column not in d:
        raise SystemExit(f"{a.labels}: no '{a.scan_column}' column")
    is_tr = d["id"].str.startswith(a.train_prefix)
    scans = d[is_tr].groupby(a.scan_column)["ruptured"].apply(lambda s: int((s == "yes").any()))
    rad = None
    if a.radiomics:
        rad = pd.read_csv(a.radiomics, dtype={"case_id": str})
    os.makedirs(a.out_dir, exist_ok=True)

    member = []
    for draw in a.draws:
        rng = np.random.default_rng(draw)
        order = {}
        for lab in (0, 1):                       # stratified: rank within class, then interleave
            ids = scans[scans == lab].index.to_numpy()
            rng.shuffle(ids)
            for i, s in enumerate(ids):
                order[s] = (i + 0.5) / len(ids)  # position in [0, 1] within its class
        rank = d[a.scan_column].map(order)
        for f in sorted(a.fracs):
            keep_tr = is_tr & (rank < f / 100.0)
            sub = d[keep_tr | ~is_tr]
            sub.to_csv(os.path.join(a.out_dir, f"labels_lc_f{f}_d{draw}.csv"), index=False)
            ids = set(sub["id"])
            if rad is not None:
                rad[rad["case_id"].isin(ids) | ~rad["case_id"].str.startswith(a.train_prefix)].to_csv(
                    os.path.join(a.out_dir, f"radiomics_lc_f{f}_d{draw}.csv"), index=False)
            h = d[keep_tr]
            print(f"draw {draw}, {f:3d}%: {h[a.scan_column].nunique():4d} Tr scans, {len(h):4d} Tr rows, "
                  f"labelled {int(h['ruptured'].isin(['yes', 'no']).sum())}, ruptured {int((h['ruptured'] == 'yes').sum())}")
        member.append(pd.DataFrame({"id": d.loc[is_tr, "id"], "draw": draw,
                                    "rank": rank[is_tr].round(4)}))
    pd.concat(member).to_csv(os.path.join(a.out_dir, "subsets.csv"), index=False)
    print(f"-> {a.out_dir}/ (labels_lc_*.csv{', radiomics_lc_*.csv' if rad is not None else ''}, subsets.csv)")


if __name__ == "__main__":
    main()