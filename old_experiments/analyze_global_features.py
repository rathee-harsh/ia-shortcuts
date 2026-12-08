"""
Global feature-importance analysis for a trained finetune.py model:
answers "across the whole dataset, what does each latent channel actually
represent" -- as opposed to a per-sample explanation of one prediction.

Method (per sample, then aggregated across the dataset):
  1. Forward pass through the encoder ONLY, producing the latent z (for
     --sparsity topk runs, z already has top-k masking applied inside the
     encoder -- most entries are exactly zero).
  2. z.retain_grad(), then forward through the head, then backward() from
     ONE scalar output. This gives d(output)/d(z) through WHATEVER pooling
     mechanism the model actually uses (avg/masked_avg/dual) -- autograd
     handles the chain rule through any of them automatically, so this
     analysis works identically regardless of --pool_type with no
     pool-specific code needed.
  3. Importance = |z.grad * z| ("Grad x Input" attribution), NOT raw
     |z.grad| alone. This distinction matters a lot for sparsity
     specifically: pooling operations are linear (or close to it), so raw
     gradient is often NONZERO even at positions top-k architecturally
     zeroed out (verified directly -- see chat) -- that's mathematically
     correct as a LOCAL SENSITIVITY statement, but wrong for "how much did
     the units that actually fired contribute", which is what this
     analysis is for. Grad x Input is exactly zero wherever z itself is
     zero, correctly crediting only units that actually carried a nonzero
     value through the network.

Multi-target regression (--target_columns at training time): the model now
has ONE output PER target (MultiTargetHead, see finetune.py), so there is
no longer a single default scalar to backward() from -- --target_name
picks which of the run's own --target_columns to explain (required for a
multi-target checkpoint; rejected for a single-target one, which already
has exactly one output). Backpropagating from output[:, target_idx] flows
gradient through that target's own small readout head AND the shared
pooling/encoder, but NOT through any other target's readout (they don't
share parameters past pooling -- see MultiTargetHead's docstring), so this
correctly isolates "what does the shared representation contribute
specifically to predicting THIS target", which is exactly the per-target,
localized-vs-diffuse-attention comparison this pipeline's explainability
work is for. Run this script once per --target_name (into its own
--output_dir) to compare targets against each other. Classification
checkpoints (--task classification) aren't supported by this script at
all -- see assert_analyzable_run.

Per-channel aggregate statistics (a "channel" is the right level to
aggregate at, not individual (channel, position) units -- see chat: a
channel is a FIXED, shared filter, the same weights at every position and
every sample; WHICH position within a channel fires is sample-specific and
not meaningfully comparable across different patches):
  - mean_importance: average Grad x Input magnitude, summed over that
    channel's spatial extent, averaged over the dataset. PRIMARY ranking
    criterion.
  - firing_rate: fraction of samples where this channel had ANY unit
    survive top-k selection. Only meaningful for --sparsity topk runs;
    NaN otherwise (dense/l1-sparse latents don't have a binary "did this
    fire" notion).
  - activation_target_corr: Pearson correlation between this channel's
    total activation magnitude and the sample's true target value (the
    SELECTED target, for a multi-target run) -- an INDEPENDENT signal from
    Grad x Input (doesn't use gradients at all), useful as a cross-check.

For the top --top_n_channels (by mean_importance): saves an AGGREGATED
spatial heatmap -- each sample's own Grad x Input map for that channel is
normalized to sum to 1 (a proper distribution over the patch, so no single
high-magnitude sample dominates the aggregate) and upsampled to input
resolution, then averaged across all samples. Saved as both .nii.gz (for
viewing alongside real patches in Slicer) and a quick-look PNG (orthogonal
mid-slices, no Slicer needed).

Only applies to EncoderWithHead-based models (--model_type pretrained/
scratch/finetuned/ctfm) -- --model_type cnn has no separable encoder/
latent to analyze.

Usage:
    python analyze_global_features.py \
        --finetune_dir runs/finetune_bo_ae_scratch \
        --data_dir bo_original_patches --labels_csv bo_original_labels.csv \
        --id_column id --split all --top_n_channels 20 \
        --output_dir runs/finetune_bo_ae_scratch/global_features

    # Multi-target run (--target_columns at training time) -- pick ONE
    # target to explain, matching this run's own --target_columns exactly
    # (read from config.json, not re-specified):
    python analyze_global_features.py \
        --finetune_dir runs/finetune_multitarget_v1 \
        --data_dir CMHA_data/patches_05_32 --labels_csv CMHA_data/labels.csv \
        --id_column number --target_name UndulationIndex \
        --split all --top_n_channels 20 \
        --output_dir runs/finetune_multitarget_v1/global_features/UndulationIndex
"""

import os
import sys
import json
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_finetune import (
    resolve_pretrain_cfg,
    load_model,
    EvaluationDataset,
)
from cnn_utils.data import split_all_records


def parse_args():
    p = argparse.ArgumentParser(description="Global per-channel feature importance analysis.")

    p.add_argument("--finetune_dir", type=str, required=True)
    p.add_argument("--checkpoint_name", type=str, default="best_model.pt")

    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--labels_csv", type=str, required=True)
    p.add_argument("--id_column", type=str, default="name")
    p.add_argument("--target_column", type=str, default=None,
                    help="Override the CSV column to predict. Only meaningful for a "
                         "SINGLE-target run -- normally left unset, which reuses whatever "
                         "--target_column this run was actually trained with (read from "
                         "config.json). Ignored (with a warning) for a multi-target run -- "
                         "use --target_name instead to pick which of its --target_columns to "
                         "explain.")
    p.add_argument("--target_name", type=str, default=None,
                    help="For a multi-target run (--target_columns at training time): which "
                         "target's prediction to explain -- REQUIRED, must exactly match one of "
                         "this run's own --target_columns (quote names with spaces/parentheses). "
                         "Grad x Input needs one scalar output to backward() from, so there's no "
                         "single default that makes sense across targets. Ignored (with a "
                         "warning) for a single-target run, which already has exactly one output.")

    p.add_argument("--split", choices=["val", "train", "test", "all"], default="all",
                    help="Which subset to analyze. 'all' (default) uses every matched sample -- "
                         "unlike eval_finetune.py, this analysis isn't testing generalization, so "
                         "there's no train/val/test leakage concern the way there would be for a "
                         "performance metric. 'test' requires this run to actually have a "
                         "held-out test set (see finetune.py's split_all_records/"
                         "split_records_nested_cv) -- raises a clear error otherwise rather than "
                         "silently analyzing 0 samples.")
    p.add_argument("--val_split", type=float, default=None, help="Override. Normally read from config.")
    p.add_argument("--seed", type=int, default=None, help="Override. Normally read from config.")
    p.add_argument("--n_folds", type=int, default=None, help="Override. Normally read from config.")
    p.add_argument("--fold", type=int, default=None, help="Override. Normally read from config.")

    p.add_argument("--max_samples", type=int, default=None,
                    help="Cap the number of samples analyzed (random subset, deterministic via "
                         "--seed). Full forward+backward per sample -- leave unset to use "
                         "everything unless that's too slow for your dataset size.")

    p.add_argument("--top_n_channels", type=int, default=20,
                    help="How many top-ranked (by mean_importance) channels to save detailed "
                         "spatial heatmaps for. The full ranked table (all channels) is always "
                         "saved regardless.")
    p.add_argument("--voxel_spacing_mm", type=float, default=0.5,
                    help="Spacing to write into the saved .nii.gz heatmaps, purely for correct "
                         "physical scaling when viewed in Slicer -- not used in any computation. "
                         "Match whatever --target_spacing_mm your patches were actually extracted at.")

    # BUG FIX: --batch_size and --num_workers used to be accepted here with help
    # text describing a batched DataLoader-based activation pass that never
    # actually existed in this script -- samples are fetched one at a time via
    # dataset[i] in a plain loop (gradient extraction is inherently per-sample,
    # see analyze_one_sample), no DataLoader is ever constructed, so both flags
    # were pure no-ops. Removed rather than left as misleading dead CLI
    # arguments; confirmed via run_global_features.sh that neither flag is
    # actually passed anywhere in this project's invocations of this script.
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    p.add_argument("--output_dir", type=str, required=True)

    return p.parse_args()


def assert_analyzable_run(train_args, finetune_dir):
    """Rejects checkpoints this script's Grad x Input machinery doesn't
    apply to, with a clear error rather than a confusing failure deeper in
    the analysis:
      - --model_type cnn: Simple3DCNN has no separable encoder/latent to
        hang this analysis off of at all (and has been removed from
        finetune.py entirely -- see load_encoder's own guard for old
        checkpoints).
      - --task classification: this script's whole design backprops from
        ONE scalar regression output; a classification head's logits need
        a genuinely different treatment (which class to explain, softmax
        vs. raw logit, etc.) that hasn't been built here. Previously
        unguarded -- would have hit a confusing "grad can be implicitly
        created only for scalar outputs" autograd error for num_classes >
        1, or silently done something questionable for the degenerate
        num_classes == 1 case. Failing loudly and explaining why is safer
        than either.
    """
    if train_args.model_type == "cnn":
        raise ValueError(
            f"{finetune_dir}/config.json was trained with --model_type cnn -- Simple3DCNN has no "
            f"separable encoder/latent to analyze (and has been removed from finetune.py entirely). "
            f"This script only applies to pretrained/scratch/finetuned/ctfm runs."
        )
    if train_args.task == "classification":
        raise ValueError(
            f"{finetune_dir}/config.json was trained with --task classification -- this script's "
            f"Grad x Input attribution is built around backpropagating from ONE scalar REGRESSION "
            f"output, which doesn't directly apply to classification logits (which class? raw "
            f"logit or softmax probability?). Not currently supported."
        )


def resolve_target_selection(train_args, target_name_arg):
    """Figures out WHICH of the model's output(s) this analysis should
    backprop from, and returns (multi_target, target_idx, target_display_name):
      - single-target run (no --target_columns at training time): target_idx
        is always None (out_dim == 1, nothing to select) -- analyze_one_sample
        falls back to its original out.squeeze().backward() behavior.
        --target_name is rejected (with a warning, not an error) if given,
        since there's only one output to explain anyway.
      - multi-target run (--target_columns): --target_name is REQUIRED and
        must exactly match one of THIS run's own target_columns (read from
        config.json, never re-specified here -- the checkpoint's per-target
        heads are built in that exact order, see MultiTargetHead/
        target_names_for in finetune.py). target_idx is its position in
        that list, used to index the model's (B, n_targets) output and the
        dataset's (n_targets,) target vector consistently everywhere below.
    """
    target_columns = getattr(train_args, "target_columns", None)
    multi_target = train_args.task == "regression" and bool(target_columns)

    if multi_target:
        target_columns = list(target_columns)
        if target_name_arg is None:
            raise ValueError(
                f"This run used --target_columns (multi-target regression): {target_columns} -- "
                f"pass --target_name <one of these> to pick which target's prediction to "
                f"explain (Grad x Input needs ONE scalar output to backward() from, so there's no "
                f"single default that makes sense across {len(target_columns)} targets)."
            )
        if target_name_arg not in target_columns:
            raise ValueError(
                f"--target_name {target_name_arg!r} is not one of this run's --target_columns "
                f"{target_columns} -- check spelling/quoting (names with spaces or parentheses "
                f"need to be quoted)."
            )
        target_idx = target_columns.index(target_name_arg)
        return True, target_idx, target_name_arg

    if target_name_arg is not None:
        print(f"[WARN] --target_name {target_name_arg!r} given, but this is a single-target run "
              f"(--target_columns wasn't used at training time) -- it already has exactly one "
              f"output, so --target_name is ignored.")
    return False, None, getattr(train_args, "target_column", None)


def destandardize_prediction(raw_value, target_stats, multi_target, target_idx, target_name):
    """Inverts a model's raw (standardized, still-log-space-if-applicable)
    scalar output for ONE target back to original units, using this run's
    own target_standardization.json. Reused by analyze_single_sample.py.

    finetune.py's build_run() saves target_mean/target_std/
    log_transform_target in TWO different shapes depending on the run (see
    its own save block): plain float/bool for a single-target run (exactly
    the original schema, unchanged), or per-target LISTS for a multi-target
    run (target_mean/target_std arrays in --target_columns order,
    log_transform_target a list of column NAMES that got log1p'd rather
    than a single bool -- not every target necessarily benefits from log1p,
    see finetune.py's --log_transform_target help). This function reads
    whichever shape actually applies rather than assuming the old
    single-target one, which is exactly what silently breaks (float() on a
    list raises) if these two scripts are pointed at a multi-target
    checkpoint without this.
    """
    if multi_target:
        target_mean = float(target_stats["target_mean"][target_idx])
        target_std = float(target_stats["target_std"][target_idx])
        log_list = target_stats.get("log_transform_target") or []
        log_transform = target_name in log_list
    else:
        target_mean = float(target_stats["target_mean"])
        target_std = float(target_stats["target_std"])
        log_transform = bool(target_stats.get("log_transform_target", False))

    pred_transformed = raw_value * target_std + target_mean
    return np.expm1(pred_transformed) if log_transform else pred_transformed


def get_channel_dim(model, train_args, device):
    """One dummy forward pass through just the encoder to find the latent's
    channel count and spatial shape. --in_channels (auto-computed by
    finetune.py's build_run from --mask_injection/--mask_suffix -- e.g. 2
    for --mask_injection concat with a single mask suffix) MUST match what
    the checkpoint was actually built with, or this raises a shape
    mismatch immediately rather than silently analyzing a differently-
    shaped model. Previously hardcoded to 1, which broke for any
    --mask_injection concat/mask_only run with more than the default
    single-channel input.
    """
    in_channels = getattr(train_args, "in_channels", 1)
    patch_size_vox = train_args.patch_size_vox
    dummy = torch.zeros((1, in_channels, patch_size_vox, patch_size_vox, patch_size_vox), device=device)
    with torch.no_grad():
        z = model.encoder(dummy)
    return z.shape[1], tuple(z.shape[2:])


def analyze_one_sample(model, x, mask, target_idx=None):
    """Runs encoder -> retain_grad -> head -> backward for ONE sample.
    Returns (importance, z_active_mask, raw_activation) where importance is
    |z.grad * z| (Grad x Input, see module docstring), z_active_mask is
    (z != 0), and raw_activation is |z| itself (no gradient involved --
    kept genuinely independent of importance, since activation_target_corr
    is meant as a cross-check that doesn't share machinery with the
    primary Grad x Input ranking). All three shape (C, D', H', W') -- batch
    dim already squeezed off.

    target_idx: None for a single-target model (out_dim == 1) -- backprops
    from the model's one output exactly as before. An int for a
    multi-target model (MultiTargetHead, out_dim == n_targets) -- backprops
    from output[:, target_idx] specifically, which flows gradient through
    that target's own per-target readout head AND the shared pooling/
    encoder, but not through any other target's readout (they share no
    parameters past pooling). Passing None for a model whose output has
    more than one channel raises a clear error rather than letting
    out.squeeze().backward() fail with PyTorch's much less specific "grad
    can be implicitly created only for scalar outputs".
    """
    model.zero_grad(set_to_none=True)

    z = model.encoder(x)
    z.retain_grad()

    out = model.head(z, mask=mask)  # (B, out_dim)

    if target_idx is None:
        if out.shape[1] != 1:
            raise ValueError(
                f"Model output has {out.shape[1]} channels but target_idx=None was passed (no "
                f"target selected) -- this looks like a multi-target model; pass an explicit "
                f"target_idx (see resolve_target_selection / --target_name) to pick which output "
                f"to explain."
            )
        scalar_out = out.squeeze()
    else:
        scalar_out = out[0, target_idx]

    scalar_out.backward()

    z_detached = z.detach()[0]
    importance = (z.grad * z).detach().abs()[0]  # (C, D', H', W')
    active_mask = (z_detached != 0)                # (C, D', H', W')
    raw_activation = z_detached.abs()              # (C, D', H', W') -- NOT gradient-derived

    return importance, active_mask, raw_activation


def normalize_to_distribution(arr):
    """Sum-to-1 normalization (a proper distribution over the patch) --
    used ONLY for the spatial-location aggregation, so one high-magnitude
    sample can't dominate the averaged heatmap. Importance RANKING uses raw
    magnitude sums instead (see main loop) -- these are deliberately
    different normalizations for different purposes."""
    total = arr.sum()
    if total <= 0:
        return np.zeros_like(arr)
    return arr / total


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.finetune_dir, "config.json"), "r") as f:
        train_args = SimpleNamespace(**json.load(f))

    assert_analyzable_run(train_args, args.finetune_dir)

    train_args.data_dir = args.data_dir
    train_args.labels_csv = args.labels_csv
    train_args.id_column = args.id_column
    # --target_column only overridden if explicitly passed AND this is a
    # single-target run -- a multi-target run's --target_columns (plural)
    # comes from config.json and is never touched here (see
    # resolve_target_selection, called after the model is built below).
    multi_target_from_config = bool(getattr(train_args, "target_columns", None))
    if args.target_column is not None:
        if multi_target_from_config:
            print(f"[WARN] --target_column {args.target_column!r} given, but this run used "
                  f"--target_columns (multi-target) -- ignored. Use --target_name to pick which "
                  f"target to explain instead.")
        else:
            train_args.target_column = args.target_column
    if args.val_split is not None:
        train_args.val_split = args.val_split
    if args.seed is not None:
        train_args.seed = args.seed
    if args.n_folds is not None:
        train_args.n_folds = args.n_folds
    if args.fold is not None:
        train_args.fold = args.fold

    pool_type = getattr(train_args, "pool_type", "avg")
    pretrain_cfg = resolve_pretrain_cfg(train_args)

    model = load_model(
        train_args=train_args,
        pretrain_cfg=pretrain_cfg,
        device=args.device,
        finetune_dir=args.finetune_dir,
        checkpoint_name=args.checkpoint_name,
    )
    model.eval()

    multi_target, target_idx, target_display_name = resolve_target_selection(train_args, args.target_name)

    sparsity = getattr(model.encoder, "sparsity", "none")
    # BUG FIX: this used to be just (sparsity == "topk"), ignoring
    # --reapply_topk_sparsity entirely. PretrainedEncoder.forward() (finetune.py)
    # only actually applies top-k masking when BOTH self.sparsity == "topk" AND
    # self.reapply_topk_sparsity are true -- for a --reapply_topk_sparsity false
    # run, model.encoder.sparsity still reads "topk" even though z is the full
    # dense latent (almost never exactly zero anywhere). Without this fix,
    # firing_rate would be silently reported as ~1.0 for nearly every channel
    # (misrepresenting a dense latent as one that "survived top-k selection"),
    # and the "[INFO] Not a --sparsity topk run" warning below would wrongly
    # stay suppressed.
    is_topk = (sparsity == "topk") and getattr(model.encoder, "reapply_topk_sparsity", True)
    print(f"Model: {train_args.model_type}, pool_type={pool_type}, sparsity={sparsity}"
          + (f" (topk_k={getattr(model.encoder, 'topk_k', '?')})" if is_topk else "")
          + f", target={target_display_name}"
          + (f" (index {target_idx} of {list(train_args.target_columns)})" if multi_target else ""))
    if not is_topk:
        if sparsity == "topk":
            print(f"[INFO] sparsity=topk but reapply_topk_sparsity="
                  f"{getattr(model.encoder, 'reapply_topk_sparsity', True)} -- top-k masking is "
                  f"NOT actually applied by this checkpoint's encoder, so z is the full dense "
                  f"latent. Treating as non-topk below (firing_rate as NaN).")
        else:
            print("[INFO] Not a --sparsity topk run -- firing_rate will be reported as NaN "
                  "(not a meaningful concept for dense/l1-sparse latents), but importance ranking "
                  "and spatial mapping remain fully valid.")

    n_channels, latent_spatial = get_channel_dim(model, train_args, args.device)
    print(f"Latent: {n_channels} channels x {latent_spatial} spatial")

    # -------------------------------------------------------------
    # Build the requested split -- delegates entirely to
    # finetune.split_all_records(), which reconstructs the FULL train/val/
    # test priority logic (--val_prefix/--test_prefix/--test_split/rotating
    # nested-CV/plain-CV/--val_split) this run actually used, rather than
    # re-deriving a subset of that logic independently and risking it
    # drifting out of sync (the same reasoning eval_finetune.py's own main()
    # already follows -- see split_records_cv's docstring in finetune.py).
    # -------------------------------------------------------------

    train_records, val_records, test_records = split_all_records(train_args)

    if args.split == "train":
        selected_records = train_records
    elif args.split == "val":
        selected_records = val_records
    elif args.split == "test":
        if len(test_records) == 0:
            raise RuntimeError(
                f"--split test requested, but {args.finetune_dir} has no held-out test set -- it "
                f"wasn't trained with --test_prefix/--test_split, nor with --n_folds > 1 and no "
                f"--test_prefix/--val_prefix (which would rotate one in by default). Use --split "
                f"val, train, or all instead."
            )
        selected_records = test_records
    else:  # "all"
        selected_records = train_records + val_records + test_records

    if args.max_samples is not None and len(selected_records) > args.max_samples:
        rng = np.random.default_rng(train_args.seed)
        idx = rng.choice(len(selected_records), size=args.max_samples, replace=False)
        selected_records = [selected_records[i] for i in sorted(idx)]

    print(f"Analyzing {len(selected_records)} samples (--split {args.split})")

    dataset = EvaluationDataset(selected_records, pretrain_cfg, train_args)

    # -------------------------------------------------------------
    # Per-sample forward + backward, accumulating per-channel stats
    # -------------------------------------------------------------

    total_importance = np.zeros(n_channels, dtype=np.float64)
    fired_count = np.zeros(n_channels, dtype=np.int64)
    channel_activation = np.zeros((len(selected_records), n_channels), dtype=np.float64)
    targets = np.zeros(len(selected_records), dtype=np.float64)
    spatial_accum = np.zeros((n_channels, *(train_args.patch_size_vox,) * 3), dtype=np.float64)
    n_samples_contributing_spatial = np.zeros(n_channels, dtype=np.int64)

    patch_size_vox = train_args.patch_size_vox

    for i in range(len(dataset)):
        x, mask, y, _filename = dataset[i]
        x = x.unsqueeze(0).to(args.device)
        mask = mask.unsqueeze(0).to(args.device)

        importance, active_mask, raw_activation = analyze_one_sample(
            model, x, mask, target_idx=target_idx
        )
        importance_np = importance.cpu().numpy()   # (C, D', H', W')
        active_np = active_mask.cpu().numpy()       # (C, D', H', W')
        raw_activation_np = raw_activation.cpu().numpy()  # (C, D', H', W')

        per_channel_importance_sum = importance_np.reshape(n_channels, -1).sum(axis=1)
        total_importance += per_channel_importance_sum

        if is_topk:
            fired_count += active_np.reshape(n_channels, -1).any(axis=1).astype(np.int64)

        # Deliberately raw_activation, NOT importance_np -- see
        # analyze_one_sample's docstring: this needs to be a genuinely
        # gradient-independent signal to serve as a real cross-check
        # against the Grad x Input ranking, not a redundant restatement of it.
        channel_activation[i] = raw_activation_np.reshape(n_channels, -1).sum(axis=1)
        # y is a scalar tensor for a single-target run, or a (n_targets,)
        # vector for a multi-target one -- select the SAME target this
        # analysis is explaining, so activation_target_corr is checked
        # against the right column.
        targets[i] = float(y[target_idx]) if multi_target else float(y)

        # Upsample each channel's importance map to input resolution and
        # accumulate a per-sample-normalized version, for the top channels
        # only would be cheaper, but we don't know the ranking until all
        # samples are processed -- accumulate for every channel, it's not
        # the bottleneck (backward pass dominates runtime).
        importance_t = torch.as_tensor(importance_np, dtype=torch.float32).unsqueeze(0)  # (1,C,D',H',W')
        upsampled = F.interpolate(
            importance_t, size=(patch_size_vox,) * 3, mode="trilinear", align_corners=False
        )[0].numpy()  # (C, D, H, W) at input resolution

        for c in range(n_channels):
            chan_map = upsampled[c]
            if chan_map.sum() > 0:
                spatial_accum[c] += normalize_to_distribution(chan_map)
                n_samples_contributing_spatial[c] += 1

        if (i + 1) % 50 == 0:
            print(f"  ...{i + 1} / {len(dataset)} samples processed")

    n = len(selected_records)
    mean_importance = total_importance / max(n, 1)
    firing_rate = (fired_count / max(n, 1)) if is_topk else np.full(n_channels, np.nan)

    activation_target_corr = np.full(n_channels, np.nan)
    for c in range(n_channels):
        col = channel_activation[:, c]
        if col.std() > 1e-8 and targets.std() > 1e-8:
            r, _ = pearsonr(col, targets)
            activation_target_corr[c] = r

    # -------------------------------------------------------------
    # Build and save the ranked table
    # -------------------------------------------------------------

    ranked = pd.DataFrame({
        "channel": np.arange(n_channels),
        "target": target_display_name,
        "mean_importance": mean_importance,
        "firing_rate": firing_rate,
        "activation_target_corr": activation_target_corr,
    }).sort_values("mean_importance", ascending=False).reset_index(drop=True)

    ranked.to_csv(os.path.join(args.output_dir, "channel_importance_ranking.csv"), index=False)

    n_dead = int((mean_importance == 0).sum())
    print(f"\n{n_dead} / {n_channels} channels have ZERO importance across the whole analyzed set "
          f"(never contributed to predicting {target_display_name!r} here).")
    print(f"\nTop {min(10, n_channels)} channels by mean_importance (target={target_display_name}):")
    print(ranked.head(10).to_string(index=False))

    # -------------------------------------------------------------
    # Save spatial heatmaps for the top-N channels
    # -------------------------------------------------------------

    top_channels = ranked.head(args.top_n_channels)["channel"].astype(int).tolist()
    heatmap_dir = os.path.join(args.output_dir, "top_channel_heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    for rank, c in enumerate(top_channels):
        n_contrib = n_samples_contributing_spatial[c]
        if n_contrib == 0:
            print(f"[WARN] channel {c} (rank {rank}): never had positive importance in any sample, "
                  f"skipping heatmap (would be all-zero).")
            continue

        avg_map = (spatial_accum[c] / n_contrib).astype(np.float32)  # (D, H, W)

        nii_path = os.path.join(heatmap_dir, f"rank{rank:02d}_channel{c}.nii.gz")
        img = sitk.GetImageFromArray(avg_map)
        img.SetSpacing((args.voxel_spacing_mm,) * 3)
        sitk.WriteImage(img, nii_path)

        png_path = os.path.join(heatmap_dir, f"rank{rank:02d}_channel{c}.png")
        d, h, w = avg_map.shape
        vmax = avg_map.max() if avg_map.max() > 0 else 1.0
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        # bicubic display interpolation is purely cosmetic (smooths how
        # matplotlib RENDERS the array) -- the underlying data was already
        # upsampled to true patch_size_vox resolution via trilinear
        # interpolation before this point (a real resolution increase,
        # already baked into the .nii.gz too), this just avoids the
        # blocky/pixelated LOOK of plotting a discretized array at low DPI.
        im0 = axes[0].imshow(avg_map[d // 2, :, :], cmap="hot", interpolation="bicubic", vmin=0, vmax=vmax)
        axes[0].set_title("Axial (mid)", fontsize=13)
        axes[1].imshow(avg_map[:, h // 2, :], cmap="hot", interpolation="bicubic", vmin=0, vmax=vmax)
        axes[1].set_title("Coronal (mid)", fontsize=13)
        axes[2].imshow(avg_map[:, :, w // 2], cmap="hot", interpolation="bicubic", vmin=0, vmax=vmax)
        axes[2].set_title("Sagittal (mid)", fontsize=13)
        for ax in axes:
            ax.axis("off")
        fig.colorbar(im0, ax=axes, shrink=0.7, label="aggregated importance (normalized)")
        title = (f"Channel {c} (rank {rank}) -- target={target_display_name} -- "
                 f"avg. over {n_contrib} samples\nmean_importance={mean_importance[c]:.4f}")
        if is_topk:
            title += f", firing_rate={firing_rate[c]:.3f}"
        fig.suptitle(title, fontsize=14)
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close()

    print(f"\nSaved ranked table + top-{len(top_channels)} heatmaps to {args.output_dir} "
          f"(target={target_display_name})")


if __name__ == "__main__":
    main()