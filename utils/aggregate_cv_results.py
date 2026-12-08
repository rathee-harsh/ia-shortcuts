"""
Aggregates per-fold outputs from evaluate.py (produced by K-fold cross-
validation runs of finetune.py + evaluate.py, via --n_folds/--fold) into
summary statistics across all folds.

Two complementary ways of aggregating are reported, since they answer
slightly different questions:

  - PER-FOLD mean +/- std: treats each fold's own aggregate metric (e.g.
    that fold's MAE) as one sample, and reports the mean/std across the K
    folds. This is the standard way K-fold results are usually reported,
    and the std specifically tells you something per-fold pooling can't:
    how much results actually VARY fold-to-fold, which is informative
    about how stable/overfit-prone the model might be.

  - POOLED: concatenates every fold's predictions.csv together (each
    validation sample appears in EXACTLY ONE fold's val set, so pooling
    all folds gives you every sample in the dataset exactly once) and
    recomputes metrics ONCE on that combined set. This gives a single
    estimate over the WHOLE dataset, the classic framing for K-fold CV.

The confusion matrix specifically uses the POOLED approach (folds'
confusion matrices are SUMMED, not averaged) -- since each fold's val set
is disjoint, summing gives the exact confusion matrix over the entire
dataset, and precision/recall/F1 are derived from that summed matrix
directly (avoids the instability of averaging per-fold precision/recall
when a category has very few members in some individual fold).

Expects the directory structure evaluate.py + finetune.py's --n_folds/
--fold naturally produce:
    <root_dir>/fold_0/eval/evaluation_metrics.json
    <root_dir>/fold_0/eval/confusion_matrix.csv
    <root_dir>/fold_0/eval/predictions.csv
    <root_dir>/fold_1/eval/...
    ...

Usage (point at ONE model config's root, containing fold_0..fold_N-1):
    python aggregate_cv_results.py \
        --root_dir vae/RSNA_runs/.../recon_ae_bo_finetuned \
        --output_dir vae/RSNA_runs/.../recon_ae_bo_finetuned/cv_summary

Usage (point at an OUTER root containing MULTIPLE model configs, each with
their own fold_0..fold_N-1 subfolders -- aggregates each separately AND
prints a side-by-side comparison table):
    python aggregate_cv_results.py \
        --root_dir vae/RSNA_runs/downstream_training_with_bo_finetuned_models \
        --recursive \
        --output_dir vae/RSNA_runs/downstream_training_with_bo_finetuned_models/cv_summary
"""

import os
import json
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr


def parse_args():
    p = argparse.ArgumentParser(description="Aggregate K-fold cross-validation results from evaluate.py.")
    p.add_argument("--root_dir", type=str, required=True,
                    help="Either ONE model config's root (containing fold_0..fold_N-1 directly), "
                         "or (with --recursive) an outer directory containing multiple such roots.")
    p.add_argument("--recursive", action="store_true",
                    help="Search for fold_*/eval subfolders at any depth under --root_dir, "
                         "grouping each set of folds by their common parent directory -- use this "
                         "to aggregate and compare several model configs in one call.")
    p.add_argument("--output_dir", type=str, required=True)
    return p.parse_args()


def find_fold_groups(root_dir, recursive):
    """Returns {model_name: [sorted list of fold eval dirs]}. Non-recursive:
    a single group, using root_dir's own basename as the model name.
    Recursive: one group per distinct parent directory that has fold_*
    subfolders anywhere beneath root_dir."""
    if not recursive:
        eval_dirs = sorted(glob.glob(os.path.join(root_dir, "fold_*", "eval")))
        if len(eval_dirs) == 0:
            raise RuntimeError(
                f"No fold_*/eval directories found directly under {root_dir}. "
                f"If your folds are nested deeper (e.g. under several model subfolders), "
                f"pass --recursive instead."
            )
        return {os.path.basename(os.path.normpath(root_dir)): eval_dirs}

    all_eval_dirs = sorted(glob.glob(os.path.join(root_dir, "**", "fold_*", "eval"), recursive=True))
    if len(all_eval_dirs) == 0:
        raise RuntimeError(f"No fold_*/eval directories found anywhere under {root_dir} (recursive search).")

    groups = {}
    for eval_dir in all_eval_dirs:
        # .../  <model_name>  / fold_N / eval
        fold_dir = os.path.dirname(eval_dir)
        model_dir = os.path.dirname(fold_dir)
        model_name = os.path.basename(os.path.normpath(model_dir))
        groups.setdefault(model_name, []).append(eval_dir)

    for model_name in groups:
        groups[model_name] = sorted(groups[model_name])

    return groups


def load_fold(eval_dir):
    """Loads one fold's evaluation_metrics.json, confusion_matrix.csv, and
    predictions.csv. Raises a clear error naming the missing file rather
    than a generic FileNotFoundError, since silently skipping a fold would
    make the aggregate quietly wrong."""
    metrics_path = os.path.join(eval_dir, "evaluation_metrics.json")
    cm_path = os.path.join(eval_dir, "confusion_matrix.csv")
    preds_path = os.path.join(eval_dir, "predictions.csv")

    for path in (metrics_path, cm_path, preds_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected {path} -- was this fold's evaluate.py run completed?")

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    confusion_matrix = pd.read_csv(cm_path, index_col=0)
    predictions = pd.read_csv(preds_path)

    return metrics, confusion_matrix, predictions


def compute_pooled_regression_metrics(pooled_predictions):
    targets = pooled_predictions["target"].values
    preds = pooled_predictions["prediction"].values
    errors = preds - targets
    abs_errors = np.abs(errors)

    mae = float(abs_errors.mean())
    median_ae = float(np.median(abs_errors))
    rmse = float(np.sqrt((errors ** 2).mean()))
    ss_res = float((errors ** 2).sum())
    ss_tot = float(((targets - targets.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    if len(targets) > 1:
        pearson_r, _ = pearsonr(targets, preds)
        spearman_r, _ = spearmanr(targets, preds)
    else:
        pearson_r = spearman_r = float("nan")

    return {
        "n_samples": int(len(targets)),
        "mae": mae,
        "median_absolute_error": median_ae,
        "rmse": rmse,
        "r2": r2,
        "pearson_r": float(pearson_r),
        "spearman_r": float(spearman_r),
    }


def compute_categorical_metrics_from_cm(cm):
    """Same logic as evaluate.py's compute_categorical_metrics, reimplemented
    here (small, self-contained) rather than imported -- this is a standalone
    aggregation utility, not tightly coupled to the training/eval pipeline's
    internals."""
    labels = cm.index.tolist()
    total = int(cm.values.sum())
    correct = int(np.trace(cm.values))
    accuracy = correct / total if total > 0 else float("nan")

    per_class = {}
    for label in labels:
        tp = int(cm.loc[label, label])
        actual_total = int(cm.loc[label, :].sum())
        predicted_total = int(cm.loc[:, label].sum())
        recall = tp / actual_total if actual_total > 0 else float("nan")
        precision = tp / predicted_total if predicted_total > 0 else float("nan")
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 and not (np.isnan(precision) or np.isnan(recall))
            else float("nan")
        )
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": actual_total}

    return accuracy, per_class


def save_confusion_matrix_plot(cm, output_path, title):
    values = cm.values
    n = len(cm.index)
    row_totals = values.sum(axis=1, keepdims=True)
    row_totals_safe = np.where(row_totals == 0, 1, row_totals)
    percentages = values / row_totals_safe * 100.0

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(values, cmap="Blues", aspect="equal")

    ax.set_xticks(range(len(cm.columns)))
    ax.set_xticklabels(cm.columns, fontsize=12)
    ax.set_yticks(range(n))
    ax.set_yticklabels(cm.index, fontsize=12)
    ax.set_xlabel("Predicted category", fontsize=13, labelpad=10)
    ax.set_ylabel("True category", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=15, pad=15)

    ax.set_xticks(np.arange(-0.5, len(cm.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    vmax = values.max() if values.max() > 0 else 1
    for i in range(n):
        for j in range(len(cm.columns)):
            count = values[i, j]
            pct = percentages[i, j]
            color = "white" if count > vmax / 2 else "black"
            ax.text(j, i - 0.12, f"{count}", ha="center", va="center",
                     color=color, fontsize=15, fontweight="bold")
            ax.text(j, i + 0.18, f"({pct:.1f}%)", ha="center", va="center",
                     color=color, fontsize=10)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Count", fontsize=11)
    fig.text(0.5, 0.01, "Percentages are row-normalized (% of each TRUE category) -- "
                         "pooled across all folds", ha="center", fontsize=9, style="italic", color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(output_path, dpi=200)
    plt.close()


def aggregate_one_model(model_name, eval_dirs, output_dir):
    print(f"\n{'=' * 70}\n{model_name}  ({len(eval_dirs)} folds)\n{'=' * 70}")

    per_fold_rows = []
    all_predictions = []
    summed_cm = None

    for i, eval_dir in enumerate(eval_dirs):
        metrics, cm, predictions = load_fold(eval_dir)

        row = {"fold": i, "eval_dir": eval_dir}
        for key in ("mae", "median_absolute_error", "rmse", "r2", "pearson_r",
                    "spearman_r", "categorical_accuracy", "n_samples"):
            row[key] = metrics.get(key, float("nan"))
        per_fold_rows.append(row)

        all_predictions.append(predictions)

        if summed_cm is None:
            summed_cm = cm.copy()
        else:
            # Align on the same row/column labels before summing, in case
            # any fold's confusion matrix ended up with a different label
            # order (shouldn't happen if --small_max_volume/--large_min_volume
            # were consistent across folds, but cheap to guard against).
            cm = cm.reindex(index=summed_cm.index, columns=summed_cm.columns, fill_value=0)
            summed_cm = summed_cm + cm

    per_fold_df = pd.DataFrame(per_fold_rows)

    # ---- Per-fold mean +/- std ----
    per_fold_summary = {}
    for key in ("mae", "median_absolute_error", "rmse", "r2", "pearson_r",
                "spearman_r", "categorical_accuracy"):
        values = per_fold_df[key].dropna().values
        per_fold_summary[key] = {
            "mean": float(values.mean()) if len(values) > 0 else float("nan"),
            "std": float(values.std()) if len(values) > 0 else float("nan"),
        }

    # ---- Pooled (every sample across all folds, exactly once) ----
    pooled_predictions = pd.concat(all_predictions, ignore_index=True)
    pooled_metrics = compute_pooled_regression_metrics(pooled_predictions)

    # ---- Aggregated (summed) confusion matrix + derived precision/recall/F1 ----
    categorical_accuracy, per_class = compute_categorical_metrics_from_cm(summed_cm)

    # ---- Print summary ----
    print("\nPer-fold mean +/- std:")
    for key, stats in per_fold_summary.items():
        print(f"  {key:22s}: {stats['mean']:.4f} +/- {stats['std']:.4f}")

    print(f"\nPooled (n={pooled_metrics['n_samples']}, every validation sample exactly once):")
    for key in ("mae", "median_absolute_error", "rmse", "r2", "pearson_r", "spearman_r"):
        print(f"  {key:22s}: {pooled_metrics[key]:.4f}")

    print(f"\nAggregated confusion matrix (summed across folds):")
    print(summed_cm.to_string())
    print(f"\nCategorical accuracy (from summed matrix): {categorical_accuracy:.4f}")
    print("Per-category precision / recall / f1:")
    for label, cm_stats in per_class.items():
        print(f"  {label:8s}: precision={cm_stats['precision']:.4f}  recall={cm_stats['recall']:.4f}  "
              f"f1={cm_stats['f1']:.4f}  support={cm_stats['support']}")

    # ---- Save everything ----
    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    per_fold_df.to_csv(os.path.join(model_output_dir, "per_fold_metrics.csv"), index=False)
    pooled_predictions.to_csv(os.path.join(model_output_dir, "pooled_predictions.csv"), index=False)
    summed_cm.to_csv(os.path.join(model_output_dir, "aggregated_confusion_matrix.csv"))
    save_confusion_matrix_plot(
        summed_cm,
        os.path.join(model_output_dir, "aggregated_confusion_matrix.png"),
        title=f"{model_name} -- Aggregated Confusion Matrix ({len(eval_dirs)}-fold CV)",
    )

    summary = {
        "model_name": model_name,
        "n_folds": len(eval_dirs),
        "per_fold_mean_std": per_fold_summary,
        "pooled": pooled_metrics,
        "categorical_accuracy_pooled": categorical_accuracy,
        "per_class_pooled": per_class,
    }
    with open(os.path.join(model_output_dir, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved to {model_output_dir}")
    return summary


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    groups = find_fold_groups(args.root_dir, args.recursive)
    print(f"Found {len(groups)} model config(s): {list(groups.keys())}")

    all_summaries = []
    for model_name, eval_dirs in groups.items():
        summary = aggregate_one_model(model_name, eval_dirs, args.output_dir)
        all_summaries.append(summary)

    if len(all_summaries) > 1:
        print(f"\n{'=' * 70}\nSIDE-BY-SIDE COMPARISON\n{'=' * 70}")
        comparison_rows = []
        for s in all_summaries:
            comparison_rows.append({
                "model": s["model_name"],
                "n_folds": s["n_folds"],
                "pooled_mae": s["pooled"]["mae"],
                "pooled_median_ae": s["pooled"]["median_absolute_error"],
                "pooled_r2": s["pooled"]["r2"],
                "pooled_pearson_r": s["pooled"]["pearson_r"],
                "categorical_accuracy": s["categorical_accuracy_pooled"],
            })
        comparison_df = pd.DataFrame(comparison_rows).sort_values("pooled_mae")
        print(comparison_df.to_string(index=False))
        comparison_df.to_csv(os.path.join(args.output_dir, "model_comparison.csv"), index=False)
        print(f"\nSaved comparison table to {os.path.join(args.output_dir, 'model_comparison.csv')}")


if __name__ == "__main__":
    main()