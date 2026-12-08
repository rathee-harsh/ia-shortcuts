#!/usr/bin/env python3
"""
Cross-fitted, rupture-trained deep features + radiomics.

Fold models: rupture_trainable.sh with CV_FOLDS=K trains a config once per fold k WITHOUT fold k's
Bo Tr scans (runs_rupture/cls_cv/<CFG>/fold<k>/seed<s>/). Model k never saw fold k, so its
features on fold k are out-of-fold (OOF).

IMPORTANT: every fold model has its OWN feature space (feature 17 of model 1 and of model 2 are
unrelated), so OOF features of different folds must never be put in one matrix. Every model
below is therefore fitted per fold model and only ever sees features of that one model:

  stage 1 (--extract, GPU): for each fold model (k, s), pooled features (the input of the
     linear head) + rupture logit + probability for
        heldout   fold k's Tr cases (OOF)          val   Bo Ts          every --external set
     -> <out>/<CFG>/fold<k>_seed<s>/<set>.csv     columns: case_id, label, logit, prob, f000 ...
        (in your own scripts: use the f* columns only WITHIN one fold<k>_seed<s> folder;
        logit / prob are comparable across fold models)
  stage 2 (--fit, CPU): for each fold model, logistic regression fitted on its held-out fold
     (+ radiomics), C chosen on Bo Ts (same model's Ts features), applied to Ts and every
     external set with the same model's features; probabilities averaged over all fold models.
     Variants, all fitted on exactly the same cases:
        <CFG>_cv__dl              deep features          <CFG>_cv__logit           CNN logit only
        <CFG>_cv__rad_<R>+dl      radiomics + deep       <CFG>_cv__rad_<R>+logit   radiomics + logit
        <CFG>_cv__rad_<R>_only    radiomics alone (fitted per fold the same way: like-for-like)
     With --penalty l1 the prefix is <CFG>_cv_l1__ (L2 results are never overwritten); with
     --model gbt (gradient boosting instead of LR, no scaling) it is <CFG>_cv_gbt__.
     -> <root>/combined/<model>/ in the usual layout; collect_rupture_results.py pairs
        rad+dl vs dl and vs rad_only automatically (add --compare for the logit variants).
     train_predictions.csv = each fold model's LR on its own fold (IN-SAMPLE, for reference only).
     folds/<fold>_<seed>/ = each fold model's own val / eval predictions (for the per-fold SD in
     collect_rupture_results.py; their mean is exactly the averaged prediction above).

Usage:
  python cv_features.py --root runs_rupture --config C_full_w120 --cv_dir runs_rupture/cv_folds \
      --extract --fit \
      --radiomics internal=/path/bo/radiomics.csv --radiomics cmha=/path/cmha/radiomics.csv \
      --external cmha=/path/cmha/patches_05_32=/path/cmha/labels_with_rupture.csv
"""
import argparse
import copy
import glob
import json
import os
import re
import sys
from types import SimpleNamespace

import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_utils import data as _ftd, masks as _ftk, metrics as _ftx, model as _ftm  # noqa: E402
ft = SimpleNamespace(**{k: v for mod in (_ftm, _ftd, _ftk, _ftx) for k, v in vars(mod).items()
                        if not k.startswith("__")})
try:                                                   # renamed on the cluster
    from eval_external_rupture import build_model      # noqa: E402
except ImportError:                                    # pragma: no cover
    from eval_external import build_model              # noqa: E402
from radiomics_baseline import Prep, transform         # noqa: E402  (same preprocessing as the baselines)

warnings.filterwarnings("ignore", message=".*penalty.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*l1_ratio.*", category=UserWarning)


# ----------------------------------------------------------------------------- helpers
def auroc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def fit_select(Xtr, ytr, Xva, yva, grid, penalty):
    """Standardise on the fit set; LR (balanced) for every C in grid; C with the best val AUROC."""
    sc = StandardScaler().fit(Xtr)
    Ztr, Zva = sc.transform(Xtr), sc.transform(Xva)
    best = None
    for C in grid:
        kw = dict(penalty=penalty, C=C, class_weight="balanced", max_iter=50000)
        if penalty == "l1":
            kw["solver"] = "liblinear"
        clf = LogisticRegression(**kw).fit(Ztr, ytr)
        nz = int((np.abs(clf.coef_[0]) > 0).sum())
        a = auroc(yva, clf.predict_proba(Zva)[:, 1])
        if nz > 0 and (best is None or a > best[0] + 1e-12):   # never pick an all-zero L1 model
            best = (a, C, clf)
    _, C, clf = best
    if C in (min(grid), max(grid)):
        print(f"    [warn] chosen C={C:g} at the edge of the grid")
    return (lambda X: clf.predict_proba(sc.transform(X))[:, 1]), {
        "C": C, "n_nonzero": int((np.abs(clf.coef_[0]) > 0).sum())}


def fit_select_gbt(Xtr, ytr, Xva, yva, seed=0):
    """Gradient boosting with the same small grid as radiomics_baseline.py; best val AUROC."""
    best = None
    for depth in (2, 3):
        for lr in (0.03, 0.1):
            for iters in (100, 300):
                clf = HistGradientBoostingClassifier(
                    max_depth=depth, learning_rate=lr, max_iter=iters, l2_regularization=1.0,
                    min_samples_leaf=20, class_weight="balanced", early_stopping=False,
                    random_state=seed).fit(Xtr, ytr)
                a = auroc(yva, clf.predict_proba(Xva)[:, 1])
                if best is None or a > best[0] + 1e-12:
                    best = (a, clf, f"d{depth}_lr{lr}_it{iters}")
    _, clf, hp = best
    return (lambda X: clf.predict_proba(X)[:, 1]), {"C": hp, "n_nonzero": Xtr.shape[1]}


def write_preds(path, ids, y, p, split):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame({"case_id": ids, "split": split, "label": y, "prob_positive": p,
                  "true_class": np.where(y == 1, "yes", "no"), "pred_class": np.where(p >= 0.5, "yes", "no"),
                  "prob_no": 1 - p, "prob_yes": p}).to_csv(path, index=False)


def load_radiomics(path, name):
    df = pd.read_csv(path)
    df["case_id"] = df["case_id"].astype(str)
    r = df["ruptured"].astype(str).str.strip().str.lower()
    df = df[r.isin(["yes", "no"])].copy()
    df["y"] = (r[r.isin(["yes", "no"])] == "yes").astype(int).values
    print(f"radiomics [{name}]: {len(df)} labelled cases from {path}")
    return df.set_index("case_id")


# ----------------------------------------------------------------------------- stage 1
@torch.no_grad()
def features_logits(model, records, cfg, args, device, batch_size, num_workers, pos):
    """Pooled head input + logit (pos - neg) + p(pos), eval mode, no augmentation."""
    ds = ft.DownstreamDataset(records, cfg, args)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    cap = {}
    h = model.head.mlp.register_forward_pre_hook(
        lambda _m, inp: cap.__setitem__("z", inp[0].detach().flatten(1).float().cpu()))
    model.eval()
    Z, L, P = [], [], []
    try:
        for x, mask, _y in loader:
            out = model(x.to(device), mask=mask.to(device)).float().cpu()
            Z.append(cap["z"].numpy())
            L.append((out[:, pos] - out[:, 1 - pos]).numpy())
            P.append(torch.softmax(out, 1)[:, pos].numpy())
    finally:
        h.remove()
    return np.concatenate(Z), np.concatenate(L), np.concatenate(P)


def fold_runs(root, cfg_name):
    runs = []
    for d in sorted(glob.glob(os.path.join(root, "cls_cv", cfg_name, "fold*", "seed*"))):
        m = re.search(r"fold(\d+)[/\\]seed(\d+)$", d)
        if m and os.path.isfile(os.path.join(d, "best_model.pt")):
            runs.append((int(m.group(1)), int(m.group(2)), d))
    return runs


def extract(a, runs, sets):
    base = os.path.join(a.out, a.config)
    oof = []
    for k, s, run in runs:
        tag = f"fold{k}_seed{s}"
        odir = os.path.join(base, tag)
        held_csv = os.path.join(a.cv_dir, f"labels_heldout_fold{k}.csv")
        with open(os.path.join(run, "config.json")) as f:
            args = SimpleNamespace(**json.load(f))
        trained = set(pd.read_csv(args.labels_csv, dtype={"id": str})["id"])
        held = set(pd.read_csv(held_csv, dtype={"id": str})["id"])
        if trained & held:
            raise SystemExit(f"{run}: trained on {len(trained & held)} cases of fold {k} -- "
                             f"was it trained with {a.cv_dir}/labels_train_fold{k}.csv?")
        todo = [("heldout", args.data_dir, held_csv, None), ("val", args.data_dir, args.labels_csv, a.val_prefix)]
        todo += [(n, p, l, None) for n, p, l in sets]
        if all(os.path.isfile(os.path.join(odir, f"{n}.csv")) for n, *_ in todo) and not a.overwrite:
            print(f"[cached] {tag}")
        else:
            args.device = a.device
            model, cfg = build_model(args, a.device)
            model.load_state_dict(torch.load(os.path.join(run, "best_model.pt"), map_location=a.device), strict=True)
            pos = getattr(args, "positive_class_index", 1)
            pos = 1 if pos is None else int(pos)
            os.makedirs(odir, exist_ok=True)
            for name, pdir, lcsv, prefix in todo:
                e = copy.copy(args)
                e.data_dir, e.labels_csv = pdir, lcsv
                e.id_column, e.target_column = a.id_column, a.target_column
                recs = ft.build_records(e)
                if prefix:
                    recs = [r for r in recs if ft.record_case_id(r[0]).startswith(prefix)]
                ft.validate_context_masks(recs, e, label=f"{tag}/{name}")
                ft.validate_injection_masks(recs, e, label=f"{tag}/{name}")
                Z, L, P = features_logits(model, recs, cfg, e, a.device, a.batch_size, a.num_workers, pos)
                df = pd.DataFrame(Z.astype(np.float32), columns=[f"f{j:03d}" for j in range(Z.shape[1])])
                df.insert(0, "prob", P)
                df.insert(0, "logit", L)
                df.insert(0, "label", [int(int(t) == pos) for _p, t in recs])
                df.insert(0, "case_id", [ft.record_case_id(p) for p, _t in recs])
                df.to_csv(os.path.join(odir, f"{name}.csv"), index=False)
                print(f"  {tag} {name}: {len(df)} cases x {Z.shape[1]} features, AUROC {auroc(df.label.values, P):.3f}")
            del model
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
        h = pd.read_csv(os.path.join(odir, "heldout.csv"), dtype={"case_id": str})
        h.insert(1, "fold", k)
        h.insert(2, "seed", s)
        oof.append(h)
    o = pd.concat(oof, ignore_index=True)          # only the prob column is pooled (comparable across models)
    seeds = sorted(o.seed.unique())
    for s in seeds:
        oo = o[o.seed == s]
        print(f"OOF (seed {s}): {len(oo)} Tr cases, CNN AUROC on its held-out folds {auroc(oo.label.values, oo.prob.values):.3f}")
    print(f"-> {base}/fold*_seed*/<set>.csv")


# ----------------------------------------------------------------------------- stage 2
def fit(a, runs, sets):
    base = os.path.join(a.out, a.config)
    out_root = os.path.join(a.root, "combined")
    rad = {}
    for spec in a.radiomics:
        n, p = spec.split("=", 1)
        rad[n] = load_radiomics(p, n)
    ext_names = [n for n, _, _ in sets]
    miss = [n for n in ["internal"] + ext_names if n not in rad]
    if miss:
        raise SystemExit(f"--radiomics missing for {miss}")
    r_int = rad["internal"]
    tr_ids = [c for c in r_int.index if c.startswith(a.train_prefix)]
    all_cols = [c for c in r_int.columns if c.startswith("ia__")]
    rad_cols = {"shape": [c for c in all_cols if c.startswith("ia__shape_")], "all": all_cols}
    preps = {}                                                # label-free preprocessing, fitted on all Bo Tr
    for R in a.rad_sets:
        X0 = transform(r_int.loc[tr_ids], rad_cols[R])
        if not any(X0[c].notna().any() and X0[c].nunique(dropna=True) > 1 for c in X0.columns):
            print(f"[warn] radiomics '{R}': no usable (non-constant) feature in Tr -- set skipped")
            continue
        preps[R] = Prep().fit(X0)
    a.rad_sets = list(preps)
    grid = [float(c) for c in np.logspace(-4, 2, 13)]

    def load(tag, name, rad_name):
        d = pd.read_csv(os.path.join(base, tag, f"{name}.csv"), dtype={"case_id": str})
        r = rad[rad_name]
        d = d[d.case_id.isin(r.index)].reset_index(drop=True)
        fc = [c for c in d.columns if re.fullmatch(r"f\d{3}", c)]
        rr = r.loc[d.case_id]
        Xr = {R: preps[R](transform(rr, preps[R].cols)) for R in a.rad_sets}
        return {"ids": d.case_id.tolist(), "y": d.label.values, "dl": d[fc].values,
                "logit": d[["logit"]].values, "rad": Xr}

    variants = {"dl": lambda b: b["dl"], "logit": lambda b: b["logit"]}
    for R in a.rad_sets:
        variants[f"rad_{R}+dl"] = (lambda R_: lambda b: np.hstack([b["rad"][R_], b["dl"]]))(R)
        variants[f"rad_{R}+logit"] = (lambda R_: lambda b: np.hstack([b["rad"][R_], b["logit"]]))(R)
        variants[f"rad_{R}_only"] = (lambda R_: lambda b: b["rad"][R_])(R)

    if a.model == "gbt":
        P = f"{a.config}_cv_gbt" + a.tag                    # --penalty is ignored for gbt
    else:
        P = f"{a.config}_cv" + ("" if a.penalty == "l2" else f"_{a.penalty}") + a.tag  # l1 / tagged runs never overwrite l2
    data = {}
    for k, s, _run in runs:
        tag = f"fold{k}_seed{s}"
        data[tag] = {"fit": load(tag, "heldout", "internal"), "val": load(tag, "val", "internal"),
                     **{n: load(tag, n, n) for n in ext_names}}
    tags = list(data)
    for split in ["val"] + ext_names:                      # same cases in the same order for every model
        for t in tags[1:]:
            assert data[t][split]["ids"] == data[tags[0]][split]["ids"], f"case order differs ({split}, {t})"
    print(f"[{P}] {len(tags)} fold models; fit set per model: "
          f"{[len(data[t]['fit']['ids']) for t in tags]} cases")

    results = {}
    for vname, make in variants.items():
        acc = {sp: [] for sp in ["val"] + ext_names}
        fit_ids, fit_y, fit_p, Cs, nfeat = [], [], [], [], None
        for t in tags:
            b = data[t]
            Xf, Xv = make(b["fit"]), make(b["val"])
            if a.model == "gbt":
                predict, info = fit_select_gbt(Xf, b["fit"]["y"], Xv, b["val"]["y"])
            else:
                predict, info = fit_select(Xf, b["fit"]["y"], Xv, b["val"]["y"], grid, a.penalty)
            Cs.append(info["C"])
            nfeat = Xf.shape[1]
            fit_ids += b["fit"]["ids"]
            fit_y += list(b["fit"]["y"])
            fit_p += list(predict(Xf))
            for sp in acc:
                acc[sp].append(predict(make(b[sp])))
        d = os.path.join(out_root, f"{P}__{vname}")
        fdf = pd.DataFrame({"id": fit_ids, "y": fit_y, "p": fit_p}).groupby("id", sort=False).mean()
        write_preds(os.path.join(d, "train_predictions.csv"), list(fdf.index), fdf.y.values.astype(int),
                    fdf.p.values, "train")
        b0 = data[tags[0]]
        # each fold model's own predictions -> <d>/folds/<fold>_<seed>/ (val_predictions.csv,
        # eval/<set>_predictions.csv); collect_rupture_results.py treats them like the seeds of a CNN
        # (per-fold AUROC mean / SD + the ensemble = the averaged files written below)
        for i, t in enumerate(tags):
            fd = os.path.join(d, "folds", t)
            for sp, plist in acc.items():
                path = os.path.join(fd, "val_predictions.csv") if sp == "val" else os.path.join(fd, "eval", f"{sp}_predictions.csv")
                write_preds(path, b0[sp]["ids"], b0[sp]["y"], plist[i], sp)
        res = {}
        for sp, plist in acc.items():
            p = np.mean(plist, axis=0)
            path = os.path.join(d, "val_predictions.csv") if sp == "val" else os.path.join(d, "eval", f"{sp}_predictions.csv")
            write_preds(path, b0[sp]["ids"], b0[sp]["y"], p, sp)
            res[sp] = auroc(b0[sp]["y"], p)
        with open(os.path.join(d, "model.json"), "w") as f:
            json.dump(dict(mode="cross-fitted", cnn_config=a.config, fold_models=tags, C_per_model=Cs,
                           model=a.model, penalty=a.penalty, n_features=int(nfeat), auroc=res), f, indent=2, default=float)
        results[f"{P}__{vname}"] = res
        print(f"  {P + '__' + vname:44s} n_feat={nfeat:4d} " + " | ".join(f"{k} {v:.3f}" for k, v in res.items()))
    pd.DataFrame(results).T.to_csv(os.path.join(base, f"quick_auroc_{P}.csv"))
    print(f"-> {out_root}/{P}__*/ (collect_rupture_results.py for CIs / paired tests)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    ap.add_argument("--config", required=True, help="config NAME as in rupture_trainable.sh (e.g. C_full_w120)")
    ap.add_argument("--cv_dir", default="runs_rupture/cv_folds", help="make_cv_folds.py output")
    ap.add_argument("--out", default="runs_rupture/cv_features", help="feature CSVs go to <out>/<config>/")
    ap.add_argument("--extract", action="store_true", help="stage 1: write the feature CSVs (GPU)")
    ap.add_argument("--fit", action="store_true", help="stage 2: fit the per-fold LRs from the CSVs (CPU)")
    ap.add_argument("--external", action="append", default=[], help="NAME=PATCH_DIR=LABELS_CSV (repeatable)")
    ap.add_argument("--radiomics", action="append", default=[], help="NAME=CSV; 'internal' (Bo) + every --external")
    ap.add_argument("--rad_sets", nargs="+", default=["shape", "all"], choices=["shape", "all"])
    ap.add_argument("--penalty", choices=["l2", "l1"], default="l2")
    ap.add_argument("--model", choices=["lr", "gbt"], default="lr",
                    help="stage-2 model: lr (logistic regression, --penalty) or gbt (gradient boosting, "
                         "same grid as radiomics_baseline.py) -> <CFG>_cv_gbt<tag>__*")
    ap.add_argument("--tag", default="", help="appended to the output prefix, e.g. _rad120 -> <CFG>_cv_rad120__*")
    ap.add_argument("--train_prefix", default="Tr")
    ap.add_argument("--val_prefix", default="Ts")
    ap.add_argument("--id_column", default="id")
    ap.add_argument("--target_column", default="ruptured")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true", help="re-extract even if the CSVs exist")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not (a.extract or a.fit):
        raise SystemExit("nothing to do: pass --extract and/or --fit")
    runs = fold_runs(a.root, a.config)
    if not runs:
        raise SystemExit(f"no fold models in {a.root}/cls_cv/{a.config}/fold*/seed*/ "
                         f"(rupture_trainable.sh with CV_FOLDS > 0)")
    folds = sorted({k for k, _s, _r in runs})
    n_files = len(glob.glob(os.path.join(a.cv_dir, "labels_heldout_fold*.csv")))
    if n_files and len(folds) < n_files:
        print(f"[warn] only folds {folds} of {n_files} have a trained model: the other folds' Tr cases "
              f"get no out-of-fold features (fewer fit cases, not wrong)")
    print(f"{a.config}: {len(runs)} fold models, folds {folds}, seeds {sorted({s for _k, s, _r in runs})}")
    sets = [tuple(x.split("=")) for x in a.external]
    if a.extract:
        extract(a, runs, sets)
    if a.fit:
        fit(a, runs, sets)


if __name__ == "__main__":
    main()