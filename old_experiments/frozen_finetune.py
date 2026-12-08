#!/usr/bin/env python3
"""
Frozen-encoder logistic-regression classifier for CLASSIFICATION: export pooled encoder features ONCE,
then fit an L2-regularised logistic regression on standardised features with
the regularisation strength C tuned on held-out data.

Why: training finetune.py with a frozen encoder fits the head with AdamW and
almost no regularisation on unstandardised features -- noisy. A convex,
standardised, C-tuned logistic regression answers "how linearly decodable is
the label from these frozen features?" cleanly and reproducibly.

It reuses finetune.py's OWN argument parser and build_run(), so every flag you
would give finetune.py works here and means the same thing -- --model_type /
--run_dir, --mask_injection, --mask_dilate_mm, --context_ablation, --pool_type
(avg / masked_avg / dual), HU window, splits (--val_prefix / --test_prefix /
--n_folds ...), --class_names / --positive_class, --class_weight. The pooled
vector is captured at the exact input of the head's MLP, i.e. precisely what a
finetune.py head would see. Features are extracted WITHOUT augmentation, in
eval mode, for the train / val / test splits (and optionally one external set).

Procedure
---------
  1. features X (n x d) per split; standardisation (StandardScaler) fit on TRAIN only;
  2. for every C in --logreg_c_grid, fit LogisticRegression (L2) on TRAIN;
  3. choose C:
       --logreg_select val : best validation AUROC (ties -> smaller C); the validation
                            split therefore stops being an unbiased estimate, exactly
                            like best_model.pt selection in finetune.py -- the TEST
                            split / external set is the clean number.
       --logreg_select cv  : stratified, patient-grouped k-fold on TRAIN only (use when
                            there is no val split, or to keep val untouched).
                            Groups = case id with a trailing '_<digits>' stripped
                            (--logreg_group_regex; '' disables grouping).
     Default: val if a val split exists, else cv. If AUROC is undefined for a
     candidate (one class only) its log-loss is used instead.
  4. refit on TRAIN with the chosen C; report AUROC / AUPRC / Brier / accuracy on
     train (diagnostic), val, test and external.

Outputs (in --output_dir) -- the SAME files and names finetune.py writes, so
compare/eval tooling treats this like any other run:
  config.json, target_standardization.json, test_ids.json   (written by build_run;
                                head_type is forced to 'linear', see below)
  val_predictions.csv, test_predictions.csv   per-case probabilities, identical schema
                                to finetune.py's (case_id, split, label, prob_positive,
                                true_class, pred_class, prob_<class>)
  val_metrics_best.json, test_metrics.json    {loss, accuracy, auroc, auprc, brier}
                                (loss = unweighted log-loss)
  best_model.pt                 a finetune-format checkpoint: frozen encoder + a LINEAR
                                head holding the logistic-regression weights with the
                                standardisation folded in (verified to reproduce the
                                sklearn probabilities before saving), so eval_finetune.py
                                (incl. --split external) can load and run it unchanged
Extras: train_predictions.csv (diagnostic), external_predictions.csv /
external_metrics.json (only with --logreg_external_*), logreg_features.npz (pooled
features + labels + case ids per split), logreg_results.json (chosen C, full C curve,
settings), logreg_model.npz (scaler + coefficients).
No history.csv / last_model.pt: there are no epochs.

Example:
  python frozen_features_logreg.py \\
      --model_type pretrained --run_dir runs/ae1_cta_plain \\
      --data_dir "$DATA" --labels_csv labels.csv --id_column name \\
      --target_column rupture --task classification --num_classes 2 \\
      --class_names unruptured,ruptured --positive_class ruptured \\
      --val_prefix Ts --test_prefix Te --pool_type avg --patch_size_vox 64 \\
      --class_weight balanced --output_dir runs/logreg_ae1 \\
      --logreg_external_data_dir "$EXT_DIR" --logreg_external_labels_csv ext_labels.csv
"""
import os
import re
import sys
import copy
import json
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

import ia_stability.train_cnn as ft
from cnn_utils.cli import parse_args
from cnn_utils.masks import validate_context_masks, validate_injection_masks
from cnn_utils.data import DownstreamDataset, build_records, record_case_id
from cnn_utils.metrics import classification_predictions_df, classification_prob_metrics


def parse_lr_args(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--logreg_c_grid", type=str, default=None,
                   help="Comma-separated C values (inverse regularisation strength; smaller = "
                        "stronger). Default: 13 log-spaced values from 1e-4 to 1e2.")
    p.add_argument("--logreg_select", type=str, choices=["val", "cv"], default=None,
                   help="How C is chosen (see module docstring). Default: val if a val split "
                        "exists, else cv.")
    p.add_argument("--logreg_cv_folds", type=int, default=5)
    p.add_argument("--logreg_group_regex", type=str, default=r"_\d+$",
                   help="Regex stripped from case ids to form patient groups for --logreg_select "
                        "cv (default strips a trailing _<digits>). '' = every case its own group.")
    p.add_argument("--logreg_external_data_dir", type=str, default=None,
                   help="Optional external set to score with the fitted classifier (same preprocessing "
                        "as training, applied from the flags given here).")
    p.add_argument("--logreg_external_labels_csv", type=str, default=None)
    p.add_argument("--logreg_external_id_column", type=str, default=None,
                   help="Default: --id_column.")
    p.add_argument("--logreg_external_target_column", type=str, default=None,
                   help="Default: --target_column.")
    p.add_argument("--logreg_max_iter", type=int, default=20000)
    return p.parse_known_args(argv)


@torch.no_grad()
def extract_features(model, records, cfg, args, device):
    """Pooled features exactly as the head sees them: captured at the input of
    head.mlp (whose first layer is Flatten), eval mode, no augmentation."""
    ds = DownstreamDataset(records, cfg, args)  # no transforms
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, drop_last=False)
    cap = {}
    handle = model.head.mlp.register_forward_pre_hook(
        lambda _m, inp: cap.__setitem__("z", inp[0].detach().flatten(1).float().cpu()))
    model.eval()
    feats, labels = [], []
    try:
        for x, mask, y in loader:
            model(x.to(device), mask=mask.to(device))
            feats.append(cap["z"].numpy())
            labels.append(y.numpy())
    finally:
        handle.remove()
    ids = [record_case_id(p_) for p_, _t in records]
    return np.concatenate(feats).astype(np.float64), np.concatenate(labels).astype(int), ids


def make_clf(C, class_weight, max_iter, seed):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter,
                              solver="lbfgs", random_state=seed)


def score_of(y, p, pos_idx):
    """Higher-is-better selection score: AUROC, or -log-loss if AUROC is undefined."""
    from sklearn.metrics import log_loss
    m = classification_prob_metrics(y, p, pos_idx)
    if np.isfinite(m["auroc"]):
        return float(m["auroc"])
    return -float(log_loss(y, p, labels=list(range(p.shape[1]))))


def group_ids(ids, regex):
    if not regex:
        return np.arange(len(ids))
    stripped = [re.sub(regex, "", i) for i in ids]
    _, g = np.unique(stripped, return_inverse=True)
    return g


def main():
    lr_args, remaining = parse_lr_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + remaining
    args = parse_args()
    if args.task != "classification":
        sys.exit("frozen_features_logreg.py is for --task classification (logistic regression). "
                 "It does not support regression targets.")
    ft.set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device
    if args.head_type != "linear":
        print(f"[logreg] --head_type {args.head_type!r} -> 'linear': the saved best_model.pt "
              f"holds a logistic regression, which is exactly a linear head on the pooled features.")
        args.head_type = "linear"

    (model, train_loader, val_loader, test_loader, _loss, _tm, _ts, _a, _b, cfg) = ft.build_run(args)
    pos = getattr(args, "positive_class_index", None)
    names = list(args.class_names_resolved)
    K = len(names)

    # ---- 1. pooled features, once ------------------------------------------
    splits = {"train": train_loader.dataset.records}
    if val_loader is not None:
        splits["val"] = val_loader.dataset.records
    if test_loader is not None:
        splits["test"] = test_loader.dataset.records
    if lr_args.logreg_external_data_dir:
        if not lr_args.logreg_external_labels_csv:
            sys.exit("--logreg_external_data_dir needs --logreg_external_labels_csv")
        ext = copy.copy(args)
        ext.data_dir = lr_args.logreg_external_data_dir
        ext.labels_csv = lr_args.logreg_external_labels_csv
        if lr_args.logreg_external_id_column:
            ext.id_column = lr_args.logreg_external_id_column
        if lr_args.logreg_external_target_column:
            ext.target_column = lr_args.logreg_external_target_column
        ext_records = build_records(ext)   # applies the training run's class mapping
        validate_context_masks(ext_records, ext, label="external records")
        validate_injection_masks(ext_records, ext, label="external records")
        splits["external"] = ext_records

    feats = {}
    for name, recs in splits.items():
        X, y, ids = extract_features(model, recs, cfg, args, device)
        feats[name] = (X, y, ids)
        counts = np.bincount(y, minlength=K).tolist()
        print(f"[logreg] {name:8s}: {X.shape[0]:4d} cases x {X.shape[1]} features; class counts {counts}")
    np.savez(os.path.join(args.output_dir, "logreg_features.npz"),
             **{f"{n}_X": v[0] for n, v in feats.items()},
             **{f"{n}_y": v[1] for n, v in feats.items()},
             **{f"{n}_ids": np.array(v[2]) for n, v in feats.items()},
             class_names=np.array(names))

    # ---- 2. standardise on TRAIN, tune C -----------------------------------
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedGroupKFold

    Xtr, ytr, idtr = feats["train"]
    if len(np.unique(ytr)) < K:
        sys.exit(f"TRAIN split lacks a class (counts {np.bincount(ytr, minlength=K).tolist()}).")
    scaler = StandardScaler().fit(Xtr)
    Z = {n: scaler.transform(v[0]) for n, v in feats.items()}
    const = (Xtr.std(axis=0) == 0)  # StandardScaler maps constant columns to 0
    if const.any():
        print(f"[logreg] {int(const.sum())} constant feature column(s) (e.g. dead units) -- harmless, "
              f"they become all-zero after standardisation.")

    cw = "balanced" if args.class_weight == "balanced" else None
    grid = ([float(c) for c in lr_args.logreg_c_grid.split(",")] if lr_args.logreg_c_grid
            else [float(c) for c in np.logspace(-4, 2, 13)])
    select = lr_args.logreg_select or ("val" if "val" in feats else "cv")
    if select == "val" and "val" not in feats:
        sys.exit("--logreg_select val needs a validation split; use --logreg_select cv.")

    curve = []
    if select == "val":
        yva = feats["val"][1]
        for C in grid:
            clf = make_clf(C, cw, lr_args.logreg_max_iter, args.seed).fit(Z["train"], ytr)
            curve.append({"C": C, "score": score_of(yva, clf.predict_proba(Z["val"]), pos)})
    else:
        groups = group_ids(idtr, lr_args.logreg_group_regex)
        n_splits = max(2, min(lr_args.logreg_cv_folds, int(np.bincount(ytr).min())))
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
        folds = list(cv.split(Xtr, ytr, groups))
        print(f"[logreg] cv: {n_splits} stratified, patient-grouped folds on TRAIN "
              f"({len(np.unique(groups))} groups)")
        for C in grid:
            oof = np.zeros((len(ytr), K))
            for tr, te in folds:
                sc = StandardScaler().fit(Xtr[tr])         # scaler inside the fold: no leakage
                clf = make_clf(C, cw, lr_args.logreg_max_iter, args.seed).fit(sc.transform(Xtr[tr]), ytr[tr])
                pr = clf.predict_proba(sc.transform(Xtr[te]))
                full = np.zeros((len(te), K)); full[:, clf.classes_] = pr
                oof[te] = full
            curve.append({"C": C, "score": score_of(ytr, oof, pos)})

    best_score = max(c["score"] for c in curve)
    best_C = min(c["C"] for c in curve if c["score"] >= best_score - 1e-12)   # ties -> stronger regularisation
    print(f"\n[logreg] C selection ({select}); score = AUROC (or -logloss if undefined):")
    for c in curve:
        print(f"    C={c['C']:<10.4g} score={c['score']:.4f}" + ("   <-- chosen" if c["C"] == best_C else ""))
    if best_C in (min(grid), max(grid)) and len(grid) > 1:
        print(f"[WARN] chosen C={best_C:g} is at the EDGE of the grid -- widen --logreg_c_grid.")

    # ---- 3. final fit + evaluation ------------------------------------------
    from sklearn.metrics import log_loss
    clf = make_clf(best_C, cw, lr_args.logreg_max_iter, args.seed).fit(Z["train"], ytr)
    results = {"chosen_C": best_C, "select": select, "c_curve": curve, "n_features": int(Xtr.shape[1]),
               "class_weight": cw, "class_names": names,
               "positive_class": names[pos] if (K == 2 and pos is not None) else None,
               "standardize": True, "splits": {}}
    pred_files = {"train": "train_predictions.csv", "val": "val_predictions.csv",
                  "test": "test_predictions.csv", "external": "external_predictions.csv"}
    metric_files = {"val": "val_metrics_best.json", "test": "test_metrics.json",
                    "external": "external_metrics.json"}
    print()
    for name, (X, y, ids) in feats.items():
        prob = clf.predict_proba(Z[name])
        pred = prob.argmax(axis=1)
        m = classification_prob_metrics(y, prob, pos)
        m["accuracy"] = float((pred == y).mean())
        results["splits"][name] = dict(m, n=int(len(y)))
        df = classification_predictions_df(ids, y, prob, pred, args, name)
        df.to_csv(os.path.join(args.output_dir, pred_files[name]), index=False)
        if name in metric_files:  # finetune.py's key set: loss, accuracy, auroc, auprc, brier
            fm = {"loss": float(log_loss(y, prob, labels=list(range(K)))), "accuracy": m["accuracy"],
                  "auroc": m["auroc"], "auprc": m["auprc"], "brier": m["brier"]}
            with open(os.path.join(args.output_dir, metric_files[name]), "w") as f:
                json.dump(fm, f, indent=2)
        tag = {"train": " (diagnostic: fitted on this)",
               "val": " (C was chosen on this)" if select == "val" else ""}.get(name, "")
        print(f"[logreg] {name:8s} n={len(y):4d}  AUROC {m['auroc']:.4f}  AUPRC {m['auprc']:.4f}  "
              f"Brier {m['brier']:.4f}  acc {m['accuracy']:.4f}{tag}")
    with open(os.path.join(args.output_dir, "logreg_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    np.savez(os.path.join(args.output_dir, "logreg_model.npz"), mean=scaler.mean_, scale=scaler.scale_,
             coef=clf.coef_, intercept=clf.intercept_, C=best_C, class_names=np.array(names))

    # ---- 4. finetune-format checkpoint ---------------------------------------
    # softmax([0, w.z+b]) == sigmoid(w.z+b), so a 2-logit linear head with rows [0; w] / [0; b]
    # reproduces binary logistic regression exactly; K > 2 maps onto the K rows directly.
    # Standardisation z=(x-mean)/scale is folded in: w' = w/scale, b' = b - sum(w*mean/scale).
    W, b = clf.coef_.copy(), clf.intercept_.copy()
    if K == 2:
        W, b = np.vstack([np.zeros_like(W), W]), np.array([0.0, b[0]])
    W_f = W / scaler.scale_[None, :]
    b_f = b - (W * (scaler.mean_ / scaler.scale_)[None, :]).sum(axis=1)
    lin = model.head.mlp[1]
    assert isinstance(lin, torch.nn.Linear) and tuple(lin.weight.shape) == W_f.shape, (lin, W_f.shape)
    with torch.no_grad():
        lin.weight.copy_(torch.as_tensor(W_f, dtype=torch.float32))
        lin.bias.copy_(torch.as_tensor(b_f, dtype=torch.float32))
        chk = torch.softmax(lin(torch.as_tensor(feats["train"][0], dtype=torch.float32).to(device)), dim=1).cpu().numpy()
    diff = float(np.abs(chk - clf.predict_proba(Z["train"])).max())
    print(f"[logreg] best_model.pt equivalence check (linear head vs sklearn, train): max |diff| = {diff:.2e}")
    assert diff < 1e-3, "folded linear head does not reproduce the logistic regression"
    torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
    print(f"\nSaved to {args.output_dir}: config.json, {{train,val,test,external}}_predictions.csv, "
          f"val_metrics_best.json, test_metrics.json, best_model.pt (+ logreg_features.npz, "
          f"logreg_results.json, logreg_model.npz)")


if __name__ == "__main__":
    main()