#!/usr/bin/env python3
"""
Radiomics baselines for rupture status, trained on the PyRadiomics CSVs written by
radiomics_features.py (columns case_id, ruptured, n_vox_ia, ia__<class>_<feature>).

Models (same protocol as the CNNs: fit on Bo Tr, choose hyper-parameters on Bo Ts by AUROC,
then apply the frozen model to every external set):
    rad_shape_lr    the 14 PyRadiomics shape features -> L2 logistic regression
    rad_all_lr      all 107 features (shape + first-order + texture) -> L2 logistic regression
    rad_shape_gbt, rad_all_gbt   gradient boosting on the same features
Preprocessing (fitted on Tr only): rows without a label dropped; size-type shape features
(volumes, areas, diameters, axis lengths) log-transformed; features constant or entirely
missing in Tr dropped; class_weight balanced. LR: NaN/inf -> Tr median, standardised,
C from 25 log-spaced values in [1e-4, 1e2].

Outputs: <out_root>/<model>/
    train_predictions.csv, val_predictions.csv (= Bo Ts), eval/<set>_predictions.csv
    model.json  (features used, chosen hyper-parameters, validation curve, LR coefficients)
Same predictions schema as the CNNs (case_id, split, label, prob_positive, ...), so
collect_rupture_stats.py picks them up (family 'hc', config = model name).

To apply already trained LR models instead of refitting (e.g. to a new external set):
  python radiomics_baseline.py --internal <Bo CSV> --external new=<CSV> --models rad_all_lr \\
      --saved rad_all_lr=runs_rupture/handcrafted_all_lr --out_root <out>

Usage:
  python radiomics_baseline.py --internal /path/bo_data_o/radiomics.csv \\
      --external boext=/path/bo_data_o/external/radiomics.csv \\
      --external cmha=/path/CMHA_data/radiomics.csv \\
      --models rad_shape_lr rad_all_lr --out_root runs_rupture/handcrafted
"""
import os
import json
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

SIZE_SHAPE = ["MeshVolume", "VoxelVolume", "SurfaceArea", "Maximum3DDiameter",
              "Maximum2DDiameterSlice", "Maximum2DDiameterColumn", "Maximum2DDiameterRow",
              "MajorAxisLength", "MinorAxisLength", "LeastAxisLength"]
LOG_COLS = {f"ia__shape_{n}" for n in SIZE_SHAPE}
GRID = np.logspace(-4, 2, 25)
# name -> (feature set, kind)
MODELS = {"rad_shape_lr": ("shape", "l2"), "rad_all_lr": ("all", "l2"),
          "rad_shape_gbt": ("shape", "gbt"), "rad_all_gbt": ("all", "gbt")}
# newer scikit-learn deprecates 'penalty' (still works); keep it for older versions on the cluster
warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*l1_ratio.*", category=UserWarning)


def load(path, name):
    df = pd.read_csv(path)
    for c in ("case_id", "ruptured"):
        if c not in df.columns:
            raise ValueError(f"{path}: no '{c}' column (columns: {list(df.columns)[:8]} ...)")
    df["case_id"] = df["case_id"].astype(str)
    df["ruptured"] = df["ruptured"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "": np.nan})
    bad = set(df["ruptured"].dropna()) - {"yes", "no"}
    if bad:
        raise ValueError(f"{path}: unexpected 'ruptured' values {sorted(bad)} (expected yes/no/empty)")
    n_all = len(df)
    df = df[df["ruptured"].notna()].reset_index(drop=True)
    print(f"[{name}] {path}: {len(df)}/{n_all} rows labelled "
          f"(yes {int((df.ruptured == 'yes').sum())}, no {int((df.ruptured == 'no').sum())})")
    return df


def transform(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    for c in cols:
        if c in LOG_COLS:
            X[c] = np.log(X[c].clip(lower=1e-6))
    return X.replace([np.inf, -np.inf], np.nan)


class Prep:
    """Column filtering, median imputation and scaling, all fitted on Tr."""

    def fit(self, Xtr):
        keep = [c for c in Xtr.columns if Xtr[c].notna().any() and Xtr[c].nunique(dropna=True) > 1]
        self.dropped = [c for c in Xtr.columns if c not in keep]
        self.cols = keep
        self.med = Xtr[keep].median()
        self.sc = StandardScaler().fit(Xtr[keep].fillna(self.med).values)
        return self

    def __call__(self, X):
        return self.sc.transform(X[self.cols].fillna(self.med).values)


def auroc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def fit_lr(Xtr, ytr, Xva, yva, penalty):
    best, curve = None, []
    for C in GRID:
        kw = dict(penalty=penalty, C=C, class_weight="balanced", max_iter=50000)
        if penalty == "l1":
            kw["solver"] = "liblinear"
        clf = LogisticRegression(**kw).fit(Xtr, ytr)
        a = auroc(yva, clf.predict_proba(Xva)[:, 1])
        nz = int((np.abs(clf.coef_[0]) > 0).sum())
        curve.append({"C": float(C), "val_auroc": a, "n_nonzero": nz})
        # an all-zero L1 model predicts a constant -> AUROC undefined/0.5; never pick it
        if nz > 0 and (best is None or a > best[0] + 1e-12):
            best = (a, C, clf)
    if best is None:
        raise RuntimeError("no C gave a model with non-zero coefficients")
    return best[2], float(best[1]), curve


def fit_gbt(Xtr, ytr, Xva, yva, seed=0):
    best, curve = None, []
    for depth in (2, 3):
        for lr in (0.03, 0.1):
            for iters in (100, 300):
                clf = HistGradientBoostingClassifier(
                    max_depth=depth, learning_rate=lr, max_iter=iters, l2_regularization=1.0,
                    min_samples_leaf=20, class_weight="balanced", early_stopping=False,
                    random_state=seed).fit(Xtr, ytr)
                a = auroc(yva, clf.predict_proba(Xva)[:, 1])
                curve.append({"max_depth": depth, "learning_rate": lr, "max_iter": iters, "val_auroc": a})
                if best is None or a > best[0] + 1e-12:
                    best = (a, clf, curve[-1])
    return best[1], {k: v for k, v in best[2].items() if k != "val_auroc"}, curve


def write_preds(path, df, p, split):
    y = (df["ruptured"] == "yes").astype(int).values
    out = pd.DataFrame({"case_id": df["case_id"].values, "split": split, "label": y,
                        "prob_positive": p, "true_class": df["ruptured"].values,
                        "pred_class": np.where(p >= 0.5, "yes", "no"),
                        "prob_no": 1 - p, "prob_yes": p})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    return auroc(y, p), (average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--internal", required=True, help="Bo radiomics CSV (Tr*/Ts* case ids)")
    ap.add_argument("--external", action="append", default=[], help="NAME=CSV (repeatable)")
    ap.add_argument("--out_root", default="runs_rupture/handcrafted")
    ap.add_argument("--suffix", default="", help="appended to every model folder name, e.g. _w120 -> rad_all_gbt_w120")
    ap.add_argument("--train_prefix", default="Tr")
    ap.add_argument("--val_prefix", default="Ts")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    ap.add_argument("--saved", action="append", default=[],
                    help="MODEL=DIR: use the already trained LR model in DIR/model.json instead of "
                         "refitting (repeatable). The Tr preprocessing is rebuilt from --internal.")
    a = ap.parse_args()
    saved = dict(s.split("=", 1) for s in a.saved)

    df = load(a.internal, "internal")
    tr = df[df.case_id.str.startswith(a.train_prefix)].reset_index(drop=True)
    va = df[df.case_id.str.startswith(a.val_prefix)].reset_index(drop=True)
    print(f"Tr {len(tr)} (yes {int((tr.ruptured == 'yes').sum())}) | "
          f"Ts {len(va)} (yes {int((va.ruptured == 'yes').sum())})")
    ext = {}
    for spec in a.external:
        name, path = spec.split("=", 1)
        ext[name] = load(path, name)

    feat_all = [c for c in df.columns if c.startswith("ia__")]
    feat_shape = [c for c in feat_all if c.startswith("ia__shape_")]
    feats = {"shape": feat_shape, "all": feat_all}
    # an external set only needs the features of the requested models (e.g. shape-only for MRA)
    needed = set().union(*(feats[MODELS[m][0]] for m in a.models))
    for name, d in ext.items():
        miss = needed - set(d.columns)
        if miss:
            raise ValueError(f"[{name}] missing {len(miss)} feature columns needed by {a.models}, "
                             f"e.g. {sorted(miss)[:3]}")

    ytr = (tr.ruptured == "yes").astype(int).values
    yva = (va.ruptured == "yes").astype(int).values
    rows = []
    for m in a.models:
        fset, kind = MODELS[m]
        if m in saved:                                       # already trained model: no fitting
            with open(os.path.join(saved[m], "model.json")) as f:
                info = json.load(f)
            cols = list(info["features"])
            prep = Prep().fit(transform(tr, cols))
            w = np.array([info["coef_standardised"][c] for c in cols])
            predict = lambda d, prep=prep, cols=cols, w=w, b=float(info["intercept"]): \
                1.0 / (1.0 + np.exp(-(prep(transform(d, cols)) @ w + b)))
            msg = f"saved model from {saved[m]} (C={info['C']:.3g}, not refitted)"
            top_msg, hp_val = None, f"C={info['C']:.3g} (saved)"
        elif kind == "gbt":
            prep = Prep().fit(transform(tr, feats[fset]))
            cols = prep.cols
            info = {"features": cols, "dropped_in_tr": prep.dropped,
                    "log_transformed": [c for c in cols if c in LOG_COLS]}
            raw = lambda d: transform(d, cols).values           # NaN kept (native in HistGBT)
            clf, hp, curve = fit_gbt(raw(tr), ytr, raw(va), yva)
            predict = lambda d: clf.predict_proba(raw(d))[:, 1]
            pi = permutation_importance(clf, raw(va), yva, scoring="roc_auc", n_repeats=20, random_state=0)
            imp = dict(zip(cols, pi.importances_mean.tolist()))
            info.update(model="HistGradientBoostingClassifier", hyperparams=hp, val_curve=curve,
                        permutation_importance_ts=dict(sorted(imp.items(), key=lambda kv: -kv[1])))
            used = [c for c, v in imp.items() if v > 0.005]
            msg = (f"GBT {hp}, {len(used)} features with permutation importance > 0.005 AUROC on Ts")
            top = sorted(imp, key=lambda c: -imp[c])[:10]
            top_msg = "  top permutation importance (Ts AUROC drop): " + \
                      ", ".join(f"{c[4:]} {imp[c]:.3f}" for c in top)
            hp_val = str(hp)
        else:
            prep = Prep().fit(transform(tr, feats[fset]))
            cols = prep.cols
            info = {"features": cols, "dropped_in_tr": prep.dropped,
                    "log_transformed": [c for c in cols if c in LOG_COLS]}
            Xtr, Xva = prep(transform(tr, cols)), prep(transform(va, cols))
            clf, C, curve = fit_lr(Xtr, ytr, Xva, yva, kind)
            predict = lambda d: clf.predict_proba(prep(transform(d, cols)))[:, 1]
            coef = dict(zip(cols, clf.coef_[0].tolist()))
            nz = sorted([c for c, v in coef.items() if v != 0], key=lambda c: -abs(coef[c]))
            info.update(model="LogisticRegression", penalty=kind, C=C, val_curve=curve,
                        intercept=float(clf.intercept_[0]), coef_standardised=coef, nonzero=nz)
            msg = f"{kind.upper()} logistic regression, C={C:.3g}, non-zero {len(nz)}"
            if C in (float(GRID[0]), float(GRID[-1])):
                msg += f"  [WARN] C at the edge of the grid"
            top_msg = ("  largest |coef|: " + ", ".join(f"{c[4:]} {coef[c]:+.2f}" for c in nz[:10])
                       if kind == "l1" else None)
            hp_val = f"C={C:.3g}"

        d = os.path.join(a.out_root, m + a.suffix)
        write_preds(os.path.join(d, "train_predictions.csv"), tr, predict(tr), "train")
        a_va, p_va = write_preds(os.path.join(d, "val_predictions.csv"), va, predict(va), "val")
        res = {"model": m + a.suffix, "n_features": len(cols), "hyperparams": hp_val, "Ts_auroc": a_va, "Ts_auprc": p_va}
        for name, dx in ext.items():
            a_ex, p_ex = write_preds(os.path.join(d, "eval", f"{name}_predictions.csv"), dx, predict(dx), name)
            res[f"{name}_auroc"], res[f"{name}_auprc"] = a_ex, p_ex
        with open(os.path.join(d, "model.json"), "w") as f:
            json.dump(info, f, indent=2)
        print(f"\n[{m}] {len(cols)} features ({len(prep.dropped)} dropped as constant/empty in Tr), {msg}")
        if top_msg:
            print(top_msg)
        rows.append(res)

    summ = pd.DataFrame(rows)
    os.makedirs(a.out_root, exist_ok=True)
    summ.to_csv(os.path.join(a.out_root, f"radiomics_summary{a.suffix}.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n" + summ.to_string(index=False))
    print("\nNOTE: Ts was used to choose hyper-parameters (optimistic); report Bo external / CMHA as the clean numbers. "
          "CIs, balanced accuracy etc. come from collect_rupture_results.py.")


if __name__ == "__main__":
    main()