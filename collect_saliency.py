#!/usr/bin/env python3
"""
Stack the saliency summaries of gradcam_rupture.py (all methods x configs x sets) into two tables.

Reads  <root>/gradcam{,_gradcampp,_scorecam}/<CONFIG>/<set>/{tissue_summary,summary}.csv
Writes <root>/saliency_tissue.csv and <root>/saliency_bands.csv  (long format, one row per
method x config x set x class x region), and prints a wide table of the median per-case enrichment:
rows = config / set / class, columns = region, one block per method.

Enrichment = share of the map's mass in a region / share of the volume (1 = no preference,
> 1 = the map concentrates there).

Usage: python collect_saliency.py --root runs_rupture
"""
import argparse
import glob
import os

import pandas as pd

METHODS = {"gradcam": "gradcam", "gradcampp": "gradcam_gradcampp", "scorecam": "gradcam_scorecam"}
ORDER = {"tissue": ["aneurysm", "lumen_bone", "small_vessel", "rim", "hyperdense", "brain", "csf", "low"],
         "band": None}


def load(root, fname, key):
    rows = []
    for method, folder in METHODS.items():
        for f in sorted(glob.glob(os.path.join(root, folder, "*", "*", fname))):
            d = pd.read_csv(f)
            s = os.path.dirname(f)
            d.insert(0, "set", os.path.basename(s))
            d.insert(0, "config", os.path.basename(os.path.dirname(s)))
            d.insert(0, "method", method)
            rows.append(d)
    if not rows:
        return None
    d = pd.concat(rows, ignore_index=True)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    a = ap.parse_args()
    for fname, key, out in (("tissue_summary.csv", "tissue", "saliency_tissue.csv"),
                            ("summary.csv", "band", "saliency_bands.csv")):
        d = load(a.root, fname, key)
        if d is None:
            print(f"no {fname} found under {a.root}/gradcam*")
            continue
        d.to_csv(os.path.join(a.root, out), index=False)
        cols = ORDER[key] or list(dict.fromkeys(d[key]))
        print(f"\n===== {key}: median per-case enrichment (1 = uniform)  -> {a.root}/{out}")
        for method, g in d.groupby("method", sort=False):
            w = g.pivot_table(index=["config", "set", "label"], columns=key, values="enr_case_median")
            w = w[[c for c in cols if c in w.columns]]
            with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 250,
                                   "display.max_rows", 500):
                print(f"\n--- {method}\n{w}")


if __name__ == "__main__":
    main()