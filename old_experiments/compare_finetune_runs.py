"""
Aggregate and compare finetune.py runs across configs (and folds), from the
test_metrics.json each fold already writes -- NOT a re-evaluation script.

Why this reads test_metrics.json rather than reloading checkpoints and
re-running inference: finetune.py's own held-out test set (--n_folds
rotating nested CV, or --test_prefix/--test_split) is evaluated exactly
ONCE per fold, from the best checkpoint selected by --checkpoint_metric,
and is NEVER used for model selection or early stopping (see
split_off_test()'s docstring in finetune.py). That's already the correct,
unbiased number to compare configs on -- reloading models here would just
risk silently reimplementing evaluation slightly differently and getting
numbers that don't match what finetune.py itself reported. This script's
only job is to collect those already-computed numbers across many
(config, fold) directories and put them side by side.

IMPORTANT: this is NOT the same thing as the per-epoch "[val per-target]"
lines finetune.py prints during training -- those are validation-set
metrics from whatever epoch happened to be running, useful for watching
training progress, but not the final generalization estimate. Always
compare configs on test_metrics.json, not on val printouts grabbed from a
training log.

Works uniformly for single-target AND --target_columns multi-target runs:
a single-target run's top-level metrics get wrapped as if they were their
own one-entry "per_target" block (keyed by that run's --target_column),
so you can put a single-target arm (e.g. a volume-only baseline) in the
same comparison as your multi-target sweep.

Usage (matching the ae_bo_masked_v2 sweep from this conversation):
    python compare_finetune_runs.py \\
        --run_group "pretrained_masked_avg_staged=runs_new/multilabel_pred/ae_bo_masked_v2_masked_avg" \\
        --run_group "pretrained_masked_avg_frozen=runs_new/multilabel_pred/ae_bo_masked_v2_masked_avg_frozen" \\
        --run_group "pretrained_ia_only_staged=runs_new/multilabel_pred/ae_bo_masked_v2_ia_only_masked_avg" \\
        --run_group "pretrained_ia_only_frozen=runs_new/multilabel_pred/ae_bo_masked_v2_ia_only_masked_avg_frozen" \\
        --run_group "scratch=runs_new/multilabel_pred/scratch" \\
        --output_dir runs_new/multilabel_pred/comparison \\
        --metrics r2 mae combined \\
        --make_plot \\
        --compare_pair "pretrained_masked_avg_staged,scratch"

Each --run_group is NAME=DIR, where DIR contains one subdirectory per fold
(default glob: DIR/fold_*/test_metrics.json), matching the
--output_dir .../fold_${fold} convention used throughout this project's
SLURM scripts.

Outputs (all under --output_dir):
    comparison_long.csv      -- every (config, target, fold, metric) value,
                                 raw, one row each -- the source of truth,
                                 useful if you want to do your own stats/
                                 plotting later.
    comparison_<metric>.csv  -- one wide table per requested --metrics
                                 entry: rows=targets (+ an OVERALL row, the
                                 across-target average finetune.py itself
                                 reports), columns=configs, cells are
                                 "mean±std (n=k folds)".
    comparison_<metric>.png  -- only with --make_plot, for --primary_metric
                                 only (grouped bar chart, error bars = std
                                 across folds) -- R2 is the sane default
                                 since it's unitless and comparable across
                                 targets with wildly different scales/units,
                                 unlike MAE.
    pairwise_<a>_vs_<b>.csv  -- only with --compare_pair: per-target paired
                                 differences across the folds common to
                                 both configs, plus a paired t-test p-value.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRIC_KEYS = ["mae", "median_ae", "rmse", "r2", "combined", "mape", "mdape"]
# mape/mdape are per-sample-normalized (|error|/|true value|), unlike the
# others here which normalize by a train-set aggregate -- that makes them
# blow up for any target whose true values sit near zero for some samples
# (e.g. ConicityParameter, which can be slightly negative). That's a
# property of those specific targets, not a bug: each target gets its own
# row in the wide tables below, so one target's inflated mape/mdape doesn't
# affect any other target's row or any other config's comparison within a
# row. It DOES make the OVERALL row (finetune.py's own mean-across-targets
# mape/mdape) unreliable as a single summary number -- prefer the OVERALL
# row of the "combined" table for that, since combined's train-aggregate
# normalization doesn't have this near-zero fragility. Treat mape/mdape as
# a per-target diagnostic, not a replacement cross-target summary.
OVERALL_LABEL = "OVERALL (avg across targets)"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_group", type=str, action="append", required=True,
                   help="One NAME=DIR entry -- repeat this flag once per config you want in the "
                        "comparison (--run_group a=DIR1 --run_group b=DIR2 ...). NOTE: this must "
                        "be repeated, not given once with several NAME=DIR values after it -- "
                        "argparse's 'append' action is what makes repeating the flag accumulate "
                        "entries rather than each occurrence overwriting the last. DIR should "
                        "contain fold subdirectories (see --fold_glob), each with a finetune.py "
                        "test_metrics.json. NAME is whatever label you want in the comparison "
                        "table/plot; column order in the output follows the order you pass these "
                        "in, not alphabetical.")
    p.add_argument("--fold_glob", type=str, default="fold_*",
                   help="Glob (relative to each --run_group DIR) matching one subdirectory per "
                        "fold. Default matches this project's 'fold_${fold}' SLURM convention. "
                        "If a config wasn't run with --n_folds at all (a single run, no fold "
                        "subdirectories), point the --run_group DIR straight at that run's "
                        "--output_dir and pass --fold_glob '.' instead.")
    p.add_argument("--metrics", type=str, nargs="+", default=["r2", "mae"],
                   choices=METRIC_KEYS,
                   help="Which metrics to produce a comparison_<metric>.csv table for. Default: "
                        "r2 and mae. combined/median_ae/rmse are also available.")
    p.add_argument("--primary_metric", type=str, default="r2", choices=METRIC_KEYS,
                   help="Metric used for --make_plot's bar chart. r2 (default) is unitless and "
                        "comparable across targets with very different scales/units (mm^3 volume "
                        "vs. a 0-1 ratio); mae/rmse/median_ae are NOT comparable across targets "
                        "this way and would need per-target normalization to plot together "
                        "sensibly -- not attempted here, use comparison_mae.csv's raw per-target "
                        "numbers instead.")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--decimals", type=int, default=3)
    p.add_argument("--make_plot", action="store_true",
                   help="Also save a grouped bar chart (targets on the x-axis, one bar per "
                        "config, error bars = std across folds) for --primary_metric.")
    p.add_argument("--compare_pair", type=str, nargs="*", default=[],
                   help="Zero or more 'config_a,config_b' entries (names must match --run_group "
                        "labels). For each, runs a paired comparison across the FOLDS COMMON to "
                        "both configs, per target: mean paired difference (a - b) and a paired "
                        "t-test p-value. With only a handful of folds this has very low "
                        "statistical power -- treat a non-significant p-value as 'not enough "
                        "folds to tell', not as proof the configs are equivalent -- but it's a "
                        "real step up from eyeballing two printed numbers side by side.")
    return p.parse_args()


def parse_run_groups(specs):
    groups = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--run_group entries must be NAME=DIR, got {spec!r}")
        name, path = spec.split("=", 1)
        name, path = name.strip(), path.strip()
        if not name:
            raise ValueError(f"--run_group entry {spec!r} has an empty NAME")
        if name in groups:
            raise ValueError(f"--run_group name {name!r} was given more than once")
        groups[name] = path
    return groups


def load_fold_test_metrics(fold_dir):
    """Returns {"per_target": {...}, "overall": {...}} or None if this fold
    hasn't reached its held-out test evaluation yet (run incomplete, still
    training, or crashed before getting there)."""
    tm_path = os.path.join(fold_dir, "test_metrics.json")
    if not os.path.exists(tm_path):
        return None
    with open(tm_path) as f:
        test_metrics = json.load(f)

    target_columns = None
    cfg_path = os.path.join(fold_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            config = json.load(f)
        target_columns = config.get("target_columns")
        if not target_columns:
            tc = config.get("target_column")
            target_columns = [tc] if tc else None

    if "per_target" in test_metrics:
        per_target = test_metrics["per_target"]
    else:
        # Single-target run (or an older test_metrics.json predating
        # --target_columns): wrap the one top-level metrics block as its
        # own single-entry per_target dict, keyed by that run's own
        # target_column name (falling back to a generic label only if even
        # config.json is missing) -- this is what lets a single-target arm
        # sit in the same comparison table as a multi-target sweep.
        name = target_columns[0] if target_columns else "target"
        per_target = {name: {k: test_metrics[k] for k in METRIC_KEYS if k in test_metrics}}

    overall = {k: test_metrics[k] for k in METRIC_KEYS if k in test_metrics}
    return {"per_target": per_target, "overall": overall}


def collect_group(name, base_dir, fold_glob):
    fold_dirs = sorted(glob.glob(os.path.join(base_dir, fold_glob)))
    if not fold_dirs:
        print(f"[WARN] --run_group {name}={base_dir}: nothing matched --fold_glob {fold_glob!r} "
              f"under that directory -- check the path/glob.")
        return []

    records = []
    n_found = 0
    for fd in fold_dirs:
        result = load_fold_test_metrics(fd)
        if result is None:
            print(f"[WARN] {name}: {fd} has no test_metrics.json yet (run incomplete, still "
                  f"training, or crashed before the held-out test evaluation) -- skipping.")
            continue
        n_found += 1
        fold_label = os.path.basename(fd.rstrip("/"))
        for tname, stats in result["per_target"].items():
            for metric, value in stats.items():
                records.append({"config": name, "target": tname, "fold": fold_label,
                                 "metric": metric, "value": value})
        for metric, value in result["overall"].items():
            records.append({"config": name, "target": OVERALL_LABEL, "fold": fold_label,
                             "metric": metric, "value": value})

    print(f"[{name}] {n_found}/{len(fold_dirs)} fold(s) have a completed test evaluation"
          + ("" if n_found == len(fold_dirs) else " -- see [WARN] lines above for which are missing"))
    return records


def build_wide_table(long_df, metric, decimals, config_order):
    sub = long_df[long_df["metric"] == metric]
    if sub.empty:
        return None
    agg = sub.groupby(["target", "config"])["value"].agg(["mean", "std", "count"]).reset_index()

    def format_cell(row):
        s = f"{row['mean']:.{decimals}f}"
        if row["count"] > 1 and not np.isnan(row["std"]):
            s += f"±{row['std']:.{decimals}f}"
        s += f" (n={int(row['count'])})"
        return s

    agg["cell"] = agg.apply(format_cell, axis=1)
    wide = agg.pivot(index="target", columns="config", values="cell")

    target_order = [t for t in sub["target"].drop_duplicates().tolist() if t != OVERALL_LABEL]
    if OVERALL_LABEL in wide.index:
        target_order = target_order + [OVERALL_LABEL]
    wide = wide.reindex(target_order)
    wide = wide[[c for c in config_order if c in wide.columns]]
    return wide


def make_bar_plot(long_df, metric, config_order, output_dir, decimals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = long_df[(long_df["metric"] == metric) & (long_df["target"] != OVERALL_LABEL)]
    if sub.empty:
        print(f"[WARN] --make_plot: no rows for metric {metric!r}, skipping plot.")
        return
    agg = sub.groupby(["target", "config"])["value"].agg(["mean", "std"]).reset_index()
    targets = [t for t in sub["target"].drop_duplicates().tolist()]
    configs = [c for c in config_order if c in agg["config"].unique()]

    n_targets, n_configs = len(targets), len(configs)
    fig_width = max(10, n_targets * 0.9)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    bar_width = 0.8 / max(n_configs, 1)
    x = np.arange(n_targets)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_configs, 1)))

    for i, cfg in enumerate(configs):
        means, stds = [], []
        for t in targets:
            row = agg[(agg["target"] == t) & (agg["config"] == cfg)]
            if len(row) == 0:
                means.append(np.nan)
                stds.append(0.0)
            else:
                means.append(row["mean"].values[0])
                stds.append(0.0 if np.isnan(row["std"].values[0]) else row["std"].values[0])
        offset = (i - (n_configs - 1) / 2) * bar_width
        ax.bar(x + offset, means, bar_width, yerr=stds, capsize=3, label=cfg, color=colors[i])

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=60, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} by target, across configs (error bars = std across folds)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = os.path.join(output_dir, f"comparison_{metric}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {out_path}")


def run_pairwise_comparison(long_df, config_a, config_b, output_dir, decimals):
    from scipy import stats as sstats

    sub = long_df[(long_df["metric"] == "r2") | (long_df["metric"] == "mae")]
    rows = []
    for metric in ["r2", "mae"]:
        m = long_df[long_df["metric"] == metric]
        for target in [t for t in m["target"].drop_duplicates().tolist()]:
            a = m[(m["config"] == config_a) & (m["target"] == target)].set_index("fold")["value"]
            b = m[(m["config"] == config_b) & (m["target"] == target)].set_index("fold")["value"]
            common_folds = sorted(set(a.index) & set(b.index))
            if len(common_folds) < 2:
                rows.append({"target": target, "metric": metric, "n_common_folds": len(common_folds),
                             "mean_diff (a-b)": np.nan, "p_value": np.nan,
                             "note": "fewer than 2 folds in common -- can't run a paired test"})
                continue
            a_vals = a.loc[common_folds].values
            b_vals = b.loc[common_folds].values
            diff = a_vals - b_vals
            if np.allclose(diff, diff[0]):
                # ttest_rel errors/NaNs on zero-variance differences.
                p_value = 0.0 if diff[0] != 0 else 1.0
            else:
                _, p_value = sstats.ttest_rel(a_vals, b_vals)
            rows.append({"target": target, "metric": metric, "n_common_folds": len(common_folds),
                         "mean_diff (a-b)": round(float(diff.mean()), decimals),
                         "p_value": round(float(p_value), 4), "note": ""})
    out_df = pd.DataFrame(rows)
    out_path = os.path.join(output_dir, f"pairwise_{config_a}_vs_{config_b}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\n=== Paired comparison: {config_a} vs {config_b} "
          f"(low power with only a few folds -- a non-significant p-value means 'not enough "
          f"folds to tell', not 'these are equivalent') ===")
    print(out_df.to_string(index=False))
    print(f"Saved to {out_path}")


def main():
    args = parse_args()
    groups = parse_run_groups(args.run_group)
    if len(groups) < 2:
        print("[WARN] Only one --run_group given -- this will still produce per-fold-aggregated "
              "tables for it, but there's nothing to COMPARE it against. Pass 2+ to actually "
              "compare configs.")

    os.makedirs(args.output_dir, exist_ok=True)

    all_records = []
    for name, base_dir in groups.items():
        all_records.extend(collect_group(name, base_dir, args.fold_glob))

    if not all_records:
        raise RuntimeError(
            "No test_metrics.json found under ANY --run_group. Check: (1) the paths/--fold_glob "
            "are right, (2) these runs have actually finished -- test_metrics.json is written "
            "exactly once, at the very end of a fold's run, after the held-out test set is "
            "evaluated, so a still-training or early-stopped-without-a-test-set run won't have "
            "it yet."
        )

    long_df = pd.DataFrame(all_records)
    long_path = os.path.join(args.output_dir, "comparison_long.csv")
    long_df.to_csv(long_path, index=False)
    print(f"\nRaw per-fold values ({len(long_df)} rows) saved to {long_path}")

    config_order = list(groups.keys())
    for metric in args.metrics:
        wide = build_wide_table(long_df, metric, args.decimals, config_order)
        if wide is None:
            print(f"[WARN] no rows for metric {metric!r} -- skipping its table (did any run "
                  f"actually save this metric? all of mae/median_ae/rmse/r2/combined should be "
                  f"present in every test_metrics.json).")
            continue
        print(f"\n=== {metric} (mean±std across folds; n = folds with a completed test "
              f"evaluation) ===")
        print(wide.to_string())
        out_path = os.path.join(args.output_dir, f"comparison_{metric}.csv")
        wide.to_csv(out_path)
        print(f"Saved to {out_path}")

    if args.make_plot:
        make_bar_plot(long_df, args.primary_metric, config_order, args.output_dir, args.decimals)

    for pair_spec in args.compare_pair:
        if "," not in pair_spec:
            print(f"[WARN] --compare_pair entries must be 'config_a,config_b', got {pair_spec!r} -- skipping.")
            continue
        a, b = [s.strip() for s in pair_spec.split(",", 1)]
        if a not in groups or b not in groups:
            print(f"[WARN] --compare_pair {pair_spec!r}: {a!r} and/or {b!r} isn't a --run_group "
                  f"name (have: {list(groups.keys())}) -- skipping.")
            continue
        run_pairwise_comparison(long_df, a, b, args.output_dir, args.decimals)


if __name__ == "__main__":
    main()