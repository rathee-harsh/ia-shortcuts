"""
Losses and metrics: classification/regression loss construction (incl. class
weights), threshold-free classification metrics, per-epoch regression/
classification metric summaries and the per-case predictions CSV.

Part of the ft_utils package used by finetune.py.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ft_utils.data import record_case_id


def classification_prob_metrics(labels, probs, positive_idx=None):
    """Threshold-free metrics from class probabilities.

    labels: (N,) int class indices; probs: (N, K) softmax probabilities.
    Binary (K == 2): AUROC / AUPRC / Brier for class `positive_idx` (default 1).
    K > 2: macro one-vs-rest AUROC and AUPRC, multi-class Brier.
    Returns floats; NaN where undefined (e.g. only one class present)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    K = probs.shape[1]
    nan = float("nan")
    if K == 2:
        pos = 1 if positive_idx is None else int(positive_idx)
        y = (labels == pos).astype(int)
        p = probs[:, pos]
        brier = float(np.mean((p - y) ** 2))
        if y.min() == y.max():
            return {"auroc": nan, "auprc": nan, "brier": brier}
        return {"auroc": float(roc_auc_score(y, p)),
                "auprc": float(average_precision_score(y, p)),
                "brier": brier}
    onehot = np.eye(K)[labels]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    present = [k for k in range(K) if 0 < (labels == k).sum() < len(labels)]
    if len(present) < K:
        return {"auroc": nan, "auprc": nan, "brier": brier}
    return {"auroc": float(roc_auc_score(labels, probs, multi_class="ovr", average="macro",
                                         labels=list(range(K)))),
            "auprc": float(np.mean([average_precision_score(labels == k, probs[:, k]) for k in range(K)])),
            "brier": brier}


def compute_class_weights(args):
    """Balanced weights N / (K * n_c) from args.train_class_counts, or None."""
    if args.task != "classification" or getattr(args, "class_weight", "none") != "balanced":
        return None
    counts = np.asarray(args.train_class_counts, dtype=np.float64)
    if (counts == 0).any():
        raise ValueError(f"--class_weight balanced: a class has 0 TRAIN samples "
                         f"(counts {counts.tolist()})")
    return counts.sum() / (len(counts) * counts)


def get_loss_fn(args):
    if args.task == "classification":
        w = compute_class_weights(args)
        if w is not None:
            args.class_weights_resolved = [float(x) for x in w]
            print(f"[classification] --class_weight balanced: TRAIN counts "
                  f"{list(map(int, args.train_class_counts))} -> weights "
                  f"{[round(float(x), 4) for x in w]}")
            return nn.CrossEntropyLoss(weight=torch.as_tensor(w, dtype=torch.float32,
                                                              device=args.device))
        return nn.CrossEntropyLoss()
    return {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "huber": nn.SmoothL1Loss(beta=args.huber_beta)}[args.loss]


# Below this, a sample's |error| / |target| ratio isn't computed for
# MAPE/MdAPE -- it's excluded from that target's mean/median instead of
# producing inf/nan. This is a numerical safety net, not a policy choice:
# it's there so one sample with a nearly-zero true value (a real
# possibility for e.g. ConicityParameter, which can sit at/near 0) doesn't
# blow up or poison the whole target's percentage-error stat.
PCT_ERROR_EPS = 1e-6


def classification_predictions_df(case_ids, labels, probs, preds, args, split):
    """Per-case predictions table (the single schema used by finetune.py,
    eval_finetune.py-compatible tooling and frozen_features_logreg.py):
    case_id, split, label (1 = positive class for binary; class index
    otherwise), prob_positive (binary), true_class, pred_class, prob_<class>."""
    names = list(args.class_names_resolved)
    labels, probs, preds = np.asarray(labels), np.asarray(probs), np.asarray(preds)
    df = pd.DataFrame({"case_id": list(case_ids), "split": split})
    pos = getattr(args, "positive_class_index", None)
    if len(names) == 2 and pos is not None:
        df["label"] = (labels == pos).astype(int)          # 1 = positive class
        df["prob_positive"] = probs[:, pos]
    else:
        df["label"] = labels                               # class index
    df["true_class"] = [names[i] for i in labels]
    df["pred_class"] = [names[i] for i in preds]
    for k, nm in enumerate(names):
        df[f"prob_{nm}"] = probs[:, k]
    return df


def write_classification_predictions(path, loader, outputs, args, split):
    """Per-case predictions CSV for a loader pass (see classification_predictions_df).

    Requires the loader to be a plain sequential, non-drop_last pass so the
    outputs line up with loader.dataset.records (asserted)."""
    from torch.utils.data import SequentialSampler
    recs = loader.dataset.records
    assert isinstance(loader.sampler, SequentialSampler) and not loader.drop_last, \
        "predictions CSV needs a sequential (shuffle=False, drop_last=False) loader"
    assert len(recs) == len(outputs["labels"]), (len(recs), len(outputs["labels"]))
    df = classification_predictions_df([record_case_id(p_) for p_, _t in recs], outputs["labels"],
                                       outputs["probs"], outputs["preds"], args, split)
    df.to_csv(path, index=False)
    names = list(args.class_names_resolved)
    pos = getattr(args, "positive_class_index", None)
    print(f"Wrote {len(df)} per-case predictions ({split}) to {path}"
          + (f" [label=1 means '{names[pos]}']" if len(names) == 2 and pos is not None else ""))


def regression_epoch_metrics(preds, targets, args, multi_target,
                             train_target_abs_mean=1.0, train_target_abs_median=1.0):
    """Regression metrics for one epoch, in ORIGINAL target units (run_epoch has
    already inverted standardisation/log1p). Single-target: mae, median_ae, rmse, r2,
    combined, mape, mdape (+ mape_excluded_n). Multi-target (--target_columns): the
    same keys averaged over targets, plus metrics["per_target"][name]."""
    metrics = {}
    if multi_target:
        # preds/targets are (N, n_targets) here. Every stat below is taken
        # PER TARGET first (axis=0), then averaged across targets for the
        # top-level scalar keys (mae/median_ae/rmse/r2/combined) -- this is
        # what --checkpoint_metric/early stopping/history.csv actually see,
        # so model selection and the existing single-target code downstream
        # of run_epoch (main()'s training loop) work completely unchanged.
        # The full un-averaged breakdown is also kept, under
        # metrics["per_target"][<column name>], since comparing targets
        # against each other -- not just getting one averaged number -- is
        # the actual point of --target_columns.
        errors = preds - targets
        per_target_mae = np.abs(errors).mean(axis=0)
        per_target_median_ae = np.median(np.abs(errors), axis=0)
        per_target_rmse = np.sqrt((errors ** 2).mean(axis=0))
        ss_res = (errors ** 2).sum(axis=0)
        ss_tot = ((targets - targets.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
        per_target_r2 = np.where(ss_tot > 0, 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, 1.0), np.nan)

        # Same relative-error normalization as the single-target combined
        # metric below, just applied per target with that target's OWN
        # train_target_abs_mean/median (both (n_targets,) arrays -- see
        # build_dataloaders) rather than one pooled-across-targets
        # denominator, so e.g. a small-magnitude target like an angle isn't
        # normalized by a large-magnitude target's scale.
        relative_mae = per_target_mae / train_target_abs_mean
        relative_median_ae = per_target_median_ae / train_target_abs_median
        per_target_combined = (relative_mae + relative_median_ae) / 2.0

        # Per-sample percentage error (MAPE/MdAPE), computed for every
        # target in --target_columns -- unlike `combined` above (which
        # normalizes by a single TRAIN-set scalar), this normalizes each
        # sample's error by that SAME sample's own |target| value, so one
        # oversized test-set outlier doesn't get judged against a
        # "typical-sized" denominator and blow up the aggregate (see the
        # thesis discussion this metric came out of: raw-unit `combined` on
        # a log1p-transformed target can swing wildly on a single large
        # aneurysm because expm1 amplifies a small log-space miss into a
        # huge raw-space one there). `combined` is left completely
        # untouched above -- this is an additional, not a replacement,
        # metric for now. See PCT_ERROR_EPS's docstring above run_epoch for
        # why samples near a zero true value are excluded rather than
        # blowing up to inf/nan.
        abs_targets = np.abs(targets)
        safe = abs_targets > PCT_ERROR_EPS
        pct_errors = np.full_like(errors, np.nan, dtype=float)
        pct_errors[safe] = np.abs(errors[safe]) / abs_targets[safe] * 100.0
        with np.errstate(invalid="ignore"):
            per_target_mape = np.nanmean(pct_errors, axis=0)
            per_target_mdape = np.nanmedian(pct_errors, axis=0)
        per_target_n_excluded = (~safe).sum(axis=0)

        metrics["mae"] = float(per_target_mae.mean())
        metrics["median_ae"] = float(per_target_median_ae.mean())
        metrics["rmse"] = float(per_target_rmse.mean())
        metrics["r2"] = float(np.nanmean(per_target_r2))
        metrics["combined"] = float(per_target_combined.mean())
        metrics["mape"] = float(np.nanmean(per_target_mape))
        metrics["mdape"] = float(np.nanmean(per_target_mdape))
        metrics["per_target"] = {
            name: {
                "mae": float(per_target_mae[i]),
                "median_ae": float(per_target_median_ae[i]),
                "rmse": float(per_target_rmse[i]),
                "r2": float(per_target_r2[i]),
                "combined": float(per_target_combined[i]),
                "mape": float(per_target_mape[i]),
                "mdape": float(per_target_mdape[i]),
                **({"mape_excluded_n": int(per_target_n_excluded[i])} if per_target_n_excluded[i] > 0 else {}),
            }
            for i, name in enumerate(args.target_columns)
        }
    else:
        errors = preds - targets
        metrics["mae"] = float(np.abs(errors).mean())
        metrics["median_ae"] = float(np.median(np.abs(errors)))
        metrics["rmse"] = float(np.sqrt((errors ** 2).mean()))
        ss_res = float((errors ** 2).sum())
        ss_tot = float(((targets - targets.mean()) ** 2).sum())
        metrics["r2"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # --checkpoint_metric combined: mae and median_ae are both in
        # original target units, but NOT on comparable scales -- mae is
        # pulled up by outliers relative to median_ae for a right-skewed
        # target (already established: volume is), so a naive average
        # would still be dominated by whichever is numerically larger,
        # not by which one actually reflects a meaningful improvement.
        # Each metric is normalized by the TRAIN set statistic of the SAME
        # type (mae / mean(|target|), median_ae / median(|target|)) --
        # this gives two unitless RELATIVE error fractions that are
        # actually comparable, while preserving each metric's own
        # character (mean-based metric normalized by a mean, robust
        # median-based metric normalized by a robust median) rather than
        # normalizing both by the same single statistic. The two relative
        # fractions are then simply averaged, now on genuinely equal
        # footing. Lower is better, same direction as mae/median_ae alone.
        relative_mae = metrics["mae"] / train_target_abs_mean
        relative_median_ae = metrics["median_ae"] / train_target_abs_median
        metrics["combined"] = (relative_mae + relative_median_ae) / 2.0

        # Same per-sample percentage error as the multi_target branch above
        # (see that block's comment for why) -- additional metric, kept
        # alongside `combined` rather than in place of it, for now.
        abs_targets = np.abs(targets)
        safe = abs_targets > PCT_ERROR_EPS
        if safe.any():
            pct_errors = np.abs(errors[safe]) / abs_targets[safe] * 100.0
            metrics["mape"] = float(pct_errors.mean())
            metrics["mdape"] = float(np.median(pct_errors))
        else:
            metrics["mape"] = float("nan")
            metrics["mdape"] = float("nan")
        n_excluded = int((~safe).sum())
        if n_excluded > 0:
            metrics["mape_excluded_n"] = n_excluded

    return metrics