#!/usr/bin/env python3
"""
Collect rupture-status results from finetune.py runs (runs_rupture/cls/<CONFIG>/seed<N>/),
frozen_finetune.py probes (runs_rupture/probes/<CONFIG>/), the radiomics baselines
(runs_rupture/handcrafted*/<MODEL>/, e.g. handcrafted/ and handcrafted_120/) and fusion models
(runs_rupture/combined/<MODEL>/) into tables.

Everything is recomputed from the per-case *_predictions.csv files (columns case_id,
label, prob_positive), so every number uses the same definitions regardless of which
script produced it. Any '*predictions*.csv' under a run directory is picked up
(e.g. val_predictions.csv, test_predictions.csv, external_predictions.csv, or
eval_finetune.py outputs written into a sub-folder); the split name is taken from the
file name / relative path. train_predictions.csv is skipped.

Radiomics folders other than 'handcrafted' get their folder name appended to the config, so
models with the same name do not overwrite each other: handcrafted/rad_all_lr -> rad_all_lr,
handcrafted_120/rad_all_lr -> rad_all_lr__handcrafted_120. handcrafted_lc (learning-curve
subsets) is skipped.

Outputs (in --out_dir):
  per_run_metrics.csv     one row per run x split: n, n_pos, AUROC (+ patient-clustered
                          bootstrap 95% CI), AUPRC, Brier; for cls runs also best epoch,
                          epochs run, train/val AUROC at the best epoch (overfitting gap);
                          for probes the chosen C and whether it hit the grid edge.
  config_summary.csv      one row per config x split: seeds found, AUROC mean / SD / min /
                          max across seeds, and the SEED-ENSEMBLE (mean probability per
                          case) AUROC with bootstrap CI, AUPRC, Brier.
  comparisons.csv         paired comparisons between configs on the same cases:
                          ensemble dAUROC with patient-clustered paired-bootstrap CI and
                          p-value, DeLong p-value (case-level), and across seeds:
                          per-seed dAUROC mean/SD, how many seeds agree in sign, paired
                          t-test p (seeds matched by number).
  ensemble_predictions/   per config x split: case_id, label, mean prob (and per-seed probs).
  summary.md              the main tables in readable form.

NOTE: 'val' is Bo Ts, which was used for checkpoint selection (cls) and for choosing C
(probes) -- it is optimistically biased. Report test / external splits as the clean numbers.

Usage:
  python collect_rupture_stats.py --root runs_rupture --out_dir runs_rupture/summary
  # extra comparisons (config names as they appear in the folders), A minus B:
  python collect_rupture_stats.py --compare C_keep_r5:C_keep_r0 --compare probe:ctfm_full:probe:ctfm_keep0
"""
import os
import re
import json
import glob
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

# Default comparisons, A minus B. Names are "<family>:<config>"; family is cls or probe.
DEFAULT_COMPARISONS = [
    # main question: what does CTA add over shape, and where does it come from?
    ("cls:C_scratch_full", "cls:S_scratch"),
    ("cls:C_scratch_full", "cls:C_keep_r0"),
    ("cls:C_keep_r0", "cls:S_scratch"),
    ("cls:C_keep_r2", "cls:C_keep_r0"),
    ("cls:C_keep_r5", "cls:C_keep_r0"),
    ("cls:C_keep_r10", "cls:C_keep_r0"),
    ("cls:C_scratch_full", "cls:C_keep_r10"),
    # context only vs its shape-of-the-hole control (key test)
    ("cls:C_hide_r2", "cls:S_hole_r2"),
    # spherical hide region: removes the hole's outline (only size + position remain)
    ("cls:C_hidesphere_r2", "cls:S_sphere_r2"),
    ("cls:C_hidesphere_r2", "cls:C_hide_r2"),
    ("cls:S_sphere_r2", "cls:S_scratch"),
    # vessel geometry (IA + vessel, binarised vesselness, unioned)
    ("cls:S_iavessel", "cls:S_scratch"),
    ("cls:C_keepv_r0", "cls:C_keep_r0"),
    ("cls:C_keepv_r2", "cls:C_keepv_r0"),
    ("cls:C_hidev_r2", "cls:S_holev_r2"),
    ("cls:C_hidev_r2", "cls:C_hide_r2"),
    # pretraining
    ("cls:C_ae1_ft", "cls:C_scratch_full"),
    ("cls:C_ae2_ft", "cls:C_scratch_full"),
    ("cls:C_ae2_ft", "cls:C_ae1_ft"),
    ("cls:S_ae3_ft", "cls:S_scratch"),
    # frozen probes: full vs aneurysm-only vs context-only
    ("probe:ae1_cta_plain_full", "probe:ae1_cta_plain_keep0"),
    ("probe:ae1_cta_plain_hide2", "probe:ae1_cta_plain_keep0"),
    ("probe:ae2_cta_ia_vessel_full", "probe:ae2_cta_ia_vessel_keep0"),
    ("probe:ae2_cta_ia_vessel_hide2", "probe:ae2_cta_ia_vessel_keep0"),
    ("probe:ctfm_full", "probe:ctfm_keep0"),
    ("probe:ctfm_hide2", "probe:ctfm_keep0"),
    ("probe:ae2_cta_ia_vessel_full", "probe:ae1_cta_plain_full"),
    # handcrafted shape baseline vs learned shape / full CTA
    ("cls:S_scratch", "hc:hc_logreg"),
    ("cls:C_scratch_full", "hc:hc_logreg"),
    ("hc:hc_logreg", "hc:hc_size"),
    ("hc:hc_gbt", "hc:hc_logreg"),
]


# ----------------------------------------------------------------------------- metrics

def safe_auroc(y, p):
    """AUROC via the Mann-Whitney rank formula (identical to sklearn's roc_auc_score,
    ties included, but ~20x faster -- matters for thousands of bootstrap resamples)."""
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = stats.rankdata(np.asarray(p, dtype=float))
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def safe_auprc(y, p):
    y = np.asarray(y)
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def threshold_metrics(y, p, thr, prefix=""):
    """accuracy, balanced accuracy, sensitivity, specificity at prob >= thr."""
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p, float) >= thr).astype(int)
    pos, neg = y == 1, y == 0
    sens = float(yhat[pos].mean()) if pos.any() else float("nan")
    spec = float(1 - yhat[neg].mean()) if neg.any() else float("nan")
    return {f"{prefix}accuracy": float((yhat == y).mean()), f"{prefix}bal_accuracy": float(np.nanmean([sens, spec])),
            f"{prefix}sensitivity": sens, f"{prefix}specificity": spec}


def cluster_index(groups):
    """List of index arrays, one per cluster (patient)."""
    idx = defaultdict(list)
    for i, g in enumerate(groups):
        idx[g].append(i)
    return [np.asarray(v) for v in idx.values()]


def bootstrap_auroc_ci(y, p, groups, n_boot, rng):
    """Patient-clustered percentile bootstrap 95% CI for AUROC."""
    y, p = np.asarray(y), np.asarray(p)
    clusters = cluster_index(groups)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        ii = np.concatenate([clusters[k] for k in pick])
        a = safe_auroc(y[ii], p[ii])
        if np.isfinite(a):
            vals.append(a)
    if len(vals) < 0.5 * n_boot:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_delta(y, pa, pb, groups, n_boot, rng):
    """AUROC(a) - AUROC(b) on the same cases: point estimate, 95% CI, two-sided p
    (share of bootstrap deltas on the other side of 0, doubled). Patient-clustered."""
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    d0 = safe_auroc(y, pa) - safe_auroc(y, pb)
    clusters = cluster_index(groups)
    ds = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        ii = np.concatenate([clusters[k] for k in pick])
        a, b = safe_auroc(y[ii], pa[ii]), safe_auroc(y[ii], pb[ii])
        if np.isfinite(a) and np.isfinite(b):
            ds.append(a - b)
    ds = np.asarray(ds)
    if len(ds) < 0.5 * n_boot:
        return d0, float("nan"), float("nan"), float("nan")
    # (k + 1) / (B + 1) so a bootstrap p is never reported as exactly 0; its floor is ~2/B.
    k = min((ds <= 0).sum(), (ds >= 0).sum())
    p = 2 * (k + 1) / (len(ds) + 1)
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(min(p, 1.0))


def _midrank(x):
    order = np.argsort(x)
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, pa, pb):
    """DeLong test for two correlated ROC AUCs (fast version, Sun & Xu 2014).
    Case-level: treats aneurysms as independent (the clustered bootstrap is the
    patient-aware alternative). Returns (auc_a, auc_b, two-sided p)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([pa, pb]).astype(float)
    pos, neg = preds[:, y == 1], preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    k = preds.shape[0]
    tx = np.vstack([_midrank(pos[r]) for r in range(k)])
    ty = np.vstack([_midrank(neg[r]) for r in range(k)])
    tz = np.vstack([_midrank(np.concatenate([pos[r], neg[r]])) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), float("nan")
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0]), float(aucs[1]), float(2 * stats.norm.sf(abs(z)))


# ----------------------------------------------------------------------------- discovery

def split_name(run_dir, pred_path):
    rel = os.path.relpath(pred_path, run_dir)
    stem = os.path.basename(rel)[:-len(".csv")]
    stem = re.sub(r"_?predictions$", "", stem) or "predictions"
    sub = os.path.dirname(rel)
    return f"{sub}/{stem}" if sub else stem


def load_preds(path):
    df = pd.read_csv(path)
    need = {"case_id", "label", "prob_positive"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path}: missing columns {need - set(df.columns)}")
    df = df[["case_id", "label", "prob_positive"]].copy()
    df["case_id"] = df["case_id"].astype(str)
    if df["case_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated case_id")
    return df


def find_runs(root):
    """Yields dicts: family, config, seed, run_dir."""
    runs = []
    for seed_dir in sorted(glob.glob(os.path.join(root, "cls", "*", "seed*"))):
        if os.path.isdir(seed_dir):
            m = re.search(r"seed(\d+)$", seed_dir)
            runs.append(dict(family="cls", config=os.path.basename(os.path.dirname(seed_dir)),
                             seed=int(m.group(1)) if m else -1, run_dir=seed_dir))
    # radiomics: every handcrafted* folder (handcrafted/ = 0-600 HU, handcrafted_120/ = 120-600 HU, ...)
    for fam, pattern in (("probe", "probes"), ("hc", "handcrafted*"), ("combo", "combined")):
        for sub_dir in sorted(glob.glob(os.path.join(root, pattern))):
            if not os.path.isdir(sub_dir):
                continue
            sub = os.path.basename(sub_dir)
            if sub == "handcrafted_lc":                       # learning-curve subsets, not results
                continue
            for d in sorted(glob.glob(os.path.join(sub_dir, "*"))):
                if not os.path.isdir(d) or os.path.basename(d).startswith("_"):
                    continue
                cfg = os.path.basename(d)
                if sub not in ("probes", "handcrafted", "combined"):
                    cfg = f"{cfg}__{sub}"                     # e.g. rad_all_lr__handcrafted_120
                runs.append(dict(family=fam, config=cfg, seed=0, run_dir=d))
    return runs


def run_diagnostics(run):
    """cls: best epoch / overfitting gap from history.csv; probe: chosen C."""
    out = {}
    d = run["run_dir"]
    hist = os.path.join(d, "history.csv")
    if run["family"] == "cls" and os.path.exists(hist):
        h = pd.read_csv(hist)
        out["epochs_run"] = len(h)
        if "val_auroc" in h and h["val_auroc"].notna().any():
            b = h["val_auroc"].idxmax()
            out["best_epoch"] = int(h.loc[b, "epoch"])
            out["train_auroc_at_best"] = float(h.loc[b, "train_auroc"]) if "train_auroc" in h else np.nan
            out["val_auroc_at_best"] = float(h.loc[b, "val_auroc"])
            out["overfit_gap"] = out["train_auroc_at_best"] - out["val_auroc_at_best"]
    res = os.path.join(d, "logreg_results.json")
    if run["family"] == "probe" and os.path.exists(res):
        r = json.load(open(res))
        out["chosen_C"] = r.get("chosen_C")
        grid = [c["C"] for c in r.get("c_curve", [])]
        out["C_at_grid_edge"] = bool(grid) and r.get("chosen_C") in (min(grid), max(grid))
    return out


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    ap.add_argument("--out_dir", default=None, help="default: <root>/summary")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--group_regex", default=r"(_a\d+|_single|_\d+)$",
                    help="stripped from case_id to get the patient/scan id for clustered bootstrap "
                         "(default strips a trailing _<digits> (Tr0014_2 -> Tr0014), _a<digits> or "
                         "_single (RBWH: sub-015_a1 -> sub-015)). '' = no clustering.")
    ap.add_argument("--compare", action="append", default=[],
                    help="extra comparison A:B (or fam:A:fam:B), A minus B. Plain names = cls family "
                         "if such a cls config exists, else probe.")
    ap.add_argument("--no_default_comparisons", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="probability cut-off for accuracy / balanced accuracy / sensitivity / specificity")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.root, "summary")
    os.makedirs(os.path.join(out_dir, "ensemble_predictions"), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    grp = (lambda ids: [re.sub(args.group_regex, "", i) for i in ids]) if args.group_regex \
        else (lambda ids: list(ids))

    runs = find_runs(args.root)
    if not runs:
        raise SystemExit(f"no runs found under {args.root}/cls/*/seed* or {args.root}/probes/*")

    # ---- per run x split
    rows = []
    preds = defaultdict(dict)      # (family, config, split) -> {seed: df}
    for run in runs:
        diag = run_diagnostics(run)
        files = sorted(set(glob.glob(os.path.join(run["run_dir"], "*predictions*.csv")) +
                           glob.glob(os.path.join(run["run_dir"], "**", "*predictions*.csv"), recursive=True)))
        if not files:
            print(f"[skip] {run['run_dir']}: no predictions yet")
            continue
        for f in files:
            split = split_name(run["run_dir"], f)
            if split.split("/")[-1] == "train":
                continue
            df = load_preds(f)
            y, p = df["label"].values, df["prob_positive"].values
            lo, hi = bootstrap_auroc_ci(y, p, grp(df["case_id"]), args.n_boot, rng)
            rows.append(dict(family=run["family"], config=run["config"], seed=run["seed"], split=split,
                             n=len(df), n_pos=int(y.sum()), auroc=safe_auroc(y, p), auroc_lo=lo, auroc_hi=hi,
                             auprc=safe_auprc(y, p), brier=brier(y, p), **threshold_metrics(y, p, args.threshold),
                             **diag, run_dir=run["run_dir"]))
            preds[(run["family"], run["config"], split)][run["seed"]] = df
    per_run = pd.DataFrame(rows).sort_values(["family", "config", "split", "seed"])
    per_run.to_csv(os.path.join(out_dir, "per_run_metrics.csv"), index=False)

    # ---- per config x split (seed stats + seed ensemble)
    ens = {}
    summ = []
    for (fam, cfg, split), by_seed in sorted(preds.items()):
        seeds = sorted(by_seed)
        merged = None
        for s in seeds:
            d = by_seed[s].rename(columns={"prob_positive": f"prob_seed{s}", "label": f"label_{s}"})
            merged = d if merged is None else merged.merge(d, on="case_id", how="inner")
        lab_cols = [c for c in merged.columns if c.startswith("label_")]
        if not (merged[lab_cols].nunique(axis=1) == 1).all():
            raise ValueError(f"{fam}:{cfg} {split}: labels differ between seeds for the same case")
        prob_cols = [f"prob_seed{s}" for s in seeds]
        e = pd.DataFrame({"case_id": merged["case_id"], "label": merged[lab_cols[0]],
                          "prob_mean": merged[prob_cols].mean(axis=1)})
        e = pd.concat([e, merged[prob_cols]], axis=1)
        e.to_csv(os.path.join(out_dir, "ensemble_predictions",
                              f"{fam}__{cfg}__{split.replace('/', '-')}.csv"), index=False)
        ens[(fam, cfg, split)] = e
        sel = per_run[(per_run.family == fam) & (per_run.config == cfg) & (per_run.split == split)]
        y, p = e["label"].values, e["prob_mean"].values
        lo, hi = bootstrap_auroc_ci(y, p, grp(e["case_id"]), args.n_boot, rng)
        summ.append(dict(family=fam, config=cfg, split=split, n_seeds=len(seeds), n=len(e), n_pos=int(y.sum()),
                         auroc_mean=sel["auroc"].mean(), auroc_sd=sel["auroc"].std(ddof=1) if len(sel) > 1 else np.nan,
                         auroc_min=sel["auroc"].min(), auroc_max=sel["auroc"].max(),
                         ens_auroc=safe_auroc(y, p), ens_auroc_lo=lo, ens_auroc_hi=hi,
                         ens_auprc=safe_auprc(y, p), ens_brier=brier(y, p),
                         **threshold_metrics(y, p, args.threshold, prefix="ens_"),
                         accuracy_mean=sel["accuracy"].mean(), bal_accuracy_mean=sel["bal_accuracy"].mean(),
                         overfit_gap_mean=sel["overfit_gap"].mean() if "overfit_gap" in sel else np.nan))
    summary = pd.DataFrame(summ)
    summary.to_csv(os.path.join(out_dir, "config_summary.csv"), index=False)

    # ---- comparisons
    known = {(f, c) for f, c, _ in preds}

    def parse(tok):
        parts = tok.split(":")
        if len(parts) == 2 and parts[0] in ("cls", "probe", "hc", "combo"):
            return parts[0], parts[1]
        if len(parts) == 1:
            for fam in ("cls", "probe", "hc", "combo"):
                if (fam, tok) in known:
                    return fam, tok
            return "cls", tok
        raise ValueError(f"bad config reference {tok!r}")

    pairs = [] if args.no_default_comparisons else [(parse(a), parse(b)) for a, b in DEFAULT_COMPARISONS]
    # radiomics + deep features (cv_features.py), always added:
    # each "<P>__rad_<R>+dl" vs its "<P>__dl" and vs "rad_<R>_only" (or "<P>__rad_<R>_only" if it exists)
    for fam, cfg in sorted(known):
        m = re.match(r"^(.*)__rad_(\w+)\+dl$", cfg) if fam == "combo" else None
        if m:
            pairs.append((("combo", cfg), ("combo", f"{m.group(1)}__dl")))
            own = f"{m.group(1)}__rad_{m.group(2)}_only"     # supervised mode: radiomics refitted on the same fit set
            pairs.append((("combo", cfg), ("combo", own if ("combo", own) in known else f"rad_{m.group(2)}_only")))
    for c in args.compare:
        parts = c.split(":")
        if len(parts) == 2:
            pairs.append((parse(parts[0]), parse(parts[1])))
        elif len(parts) == 4:
            pairs.append(((parts[0], parts[1]), (parts[2], parts[3])))
        else:
            raise ValueError(f"--compare {c!r}: use A:B or fam:A:fam:B")

    splits = sorted({s for _, _, s in preds})
    comp = []
    for (fa, ca), (fb, cb) in pairs:
        for split in splits:
            ka, kb = (fa, ca, split), (fb, cb, split)
            if ka not in ens or kb not in ens:
                continue
            m = ens[ka][["case_id", "label", "prob_mean"]].merge(
                ens[kb][["case_id", "label", "prob_mean"]], on="case_id", suffixes=("_a", "_b"))
            if len(m) == 0 or not (m["label_a"] == m["label_b"]).all():
                print(f"[warn] {ca} vs {cb} ({split}): no common cases or label mismatch -- skipped")
                continue
            y = m["label_a"].values
            d, lo, hi, p_boot = paired_bootstrap_delta(y, m["prob_mean_a"], m["prob_mean_b"],
                                                       grp(m["case_id"]), args.n_boot, rng)
            _, _, p_delong = delong_test(y, m["prob_mean_a"].values, m["prob_mean_b"].values)
            row = dict(a=f"{fa}:{ca}", b=f"{fb}:{cb}", split=split, n=len(m),
                       ens_auroc_a=safe_auroc(y, m["prob_mean_a"]), ens_auroc_b=safe_auroc(y, m["prob_mean_b"]),
                       delta_ens=d, delta_lo=lo, delta_hi=hi, p_bootstrap=p_boot, p_delong=p_delong)
            # across seeds, matched by seed number (only where both sides have that seed)
            pa_seed = preds[ka]
            pb_seed = preds[kb]
            common = sorted(set(pa_seed) & set(pb_seed))
            if fa == fb == "cls" and len(common) >= 2:
                deltas = []
                for s in common:
                    mm = pa_seed[s].merge(pb_seed[s], on="case_id", suffixes=("_a", "_b"))
                    deltas.append(safe_auroc(mm["label_a"], mm["prob_positive_a"])
                                  - safe_auroc(mm["label_b"], mm["prob_positive_b"]))
                deltas = np.asarray(deltas)
                row.update(seed_n=len(deltas), seed_delta_mean=deltas.mean(), seed_delta_sd=deltas.std(ddof=1),
                           seeds_same_sign=int(max((deltas > 0).sum(), (deltas < 0).sum())),
                           p_seed_ttest=float(stats.ttest_1samp(deltas, 0).pvalue))
            comp.append(row)
    comparisons = pd.DataFrame(comp)
    comparisons.to_csv(os.path.join(out_dir, "comparisons.csv"), index=False)

    # ---- readable summary
    def f3(x):
        return "" if pd.isna(x) else f"{x:.3f}"

    lines = ["# Rupture-status results", "",
             "`val` = Bo Ts (used for checkpoint / C selection: optimistic). "
             "Clean numbers: test / external splits.", ""]
    for split in splits:
        s = summary[summary.split == split]
        if s.empty:
            continue
        lines += [f"## Split: {split}", "",
                  "| family | config | seeds | n (pos) | AUROC mean ± SD | ensemble AUROC [95% CI] | AUPRC | Brier "
                  f"| Acc | Bal. acc | Sens | Spec |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in s.sort_values(["family", "config"]).iterrows():
            sd = f" ± {r.auroc_sd:.3f}" if pd.notna(r.auroc_sd) else ""
            lines.append(f"| {r.family} | {r.config} | {r.n_seeds} | {r.n} ({r.n_pos}) | {f3(r.auroc_mean)}{sd} | "
                         f"{f3(r.ens_auroc)} [{f3(r.ens_auroc_lo)}, {f3(r.ens_auroc_hi)}] | "
                         f"{f3(r.ens_auprc)} | {f3(r.ens_brier)} | {f3(r.ens_accuracy)} | {f3(r.ens_bal_accuracy)} | "
                         f"{f3(r.ens_sensitivity)} | {f3(r.ens_specificity)} |")
        lines.append("")
    if not comparisons.empty:
        lines += ["## Paired comparisons (A minus B, seed-ensemble predictions)", "",
                  "| split | A | B | n | ΔAUROC [95% CI] | p (clustered bootstrap) | p (DeLong) | seeds agreeing |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in comparisons.iterrows():
            agree = f"{int(r.seeds_same_sign)}/{int(r.seed_n)}" if "seed_n" in r and pd.notna(r.get("seed_n")) else ""
            lines.append(f"| {r.split} | {r.a} | {r.b} | {r.n} | {r.delta_ens:+.3f} [{f3(r.delta_lo)}, {f3(r.delta_hi)}] | "
                         f"{f3(r.p_bootstrap)} | {f3(r.p_delong)} | {agree} |")
        lines.append("")
    if "overfit_gap" in per_run:
        g = per_run[per_run.family == "cls"].groupby("config")[["best_epoch", "epochs_run", "overfit_gap"]].mean()
        if not g.empty:
            lines += ["## Training diagnostics (cls, mean over seeds)", "",
                      "| config | best epoch | epochs run | train−val AUROC at best |", "|---|---|---|---|"]
            for cfg, r in g.iterrows():
                lines.append(f"| {cfg} | {r.best_epoch:.0f} | {r.epochs_run:.0f} | {f3(r.overfit_gap)} |")
            lines.append("")
    if "C_at_grid_edge" in per_run:
        edge = per_run[(per_run.family == "probe") & (per_run["C_at_grid_edge"] == True)]["config"].unique()
        if len(edge):
            lines += [f"**Warning:** probes with C at the grid edge (widen --logreg_c_grid): {', '.join(edge)}", ""]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines))

    print(f"runs: {per_run['run_dir'].nunique()}  configs: {summary[['family','config']].drop_duplicates().shape[0]}  "
          f"splits: {splits}")
    print(f"wrote {out_dir}/: per_run_metrics.csv, config_summary.csv, comparisons.csv, summary.md, ensemble_predictions/")


if __name__ == "__main__":
    main()