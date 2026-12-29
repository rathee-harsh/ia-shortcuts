"""
Evaluate a trained downstream regression (or classification) model.

Reconstructs the EXACT train/val/test split finetune.py's own build_dataloaders() used
for this run (via finetune.split_all_records() -- covers --val_prefix, --test_prefix/
--test_split, plain --n_folds CV, and the default rotating nested --n_folds CV, not just
a single random --val_split fraction), loads the checkpoint, runs inference, and computes
metrics in ORIGINAL target units.

Also computes:
    - MAE
    - Median Absolute Error
    - RMSE
    - R2
    - Pearson correlation
    - Spearman correlation
    - SMAPE
    - MAE in log1p space
    - Mean-predictor baseline
    - Median-predictor baseline
    - Performance by target quantile

Outputs:
    output_dir/
        evaluation_metrics.json
        predictions.csv
        bin_metrics.csv
        prediction_scatter.png
"""

import os
import sys
import json
import copy
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr


# -------------------------------------------------------------------------
# Import model construction / record-splitting from the training code
# -------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cnn_utils.preprocess import load_and_preprocess
from cnn_utils.masks import (
    context_ablation_active,
    compute_context_keep,
    load_mask_channels,
    effective_n_mask_channels,
    report_region_stats,
    resolve_context_fill,
    apply_context_keep,
    validate_context_masks,
    validate_injection_masks,
)
from cnn_utils.data import build_records, split_all_records
from cnn_utils.model import (
    build_arch_cfg,
    build_architecture,
    free_decoder_if_unused,
    PretrainedEncoder,
    PredictionHead,
    MultiTargetHead,
    EncoderWithHead,
    CTFMEncoder,
    CTFM_HF_REPO,
)
from cnn_utils.metrics import classification_prob_metrics


# -------------------------------------------------------------------------
# Arguments
# -------------------------------------------------------------------------

def parse_args():

    p = argparse.ArgumentParser(
        description="Evaluate a trained downstream regression model."
    )

    # Model

    p.add_argument(
        "--finetune_dir",
        type=str,
        required=True,
        help="Fine-tuning output directory containing config.json, "
             "target_standardization.json, and best_model.pt"
    )

    p.add_argument(
        "--checkpoint_name",
        type=str,
        default="best_model.pt"
    )

    # Data

    p.add_argument(
        "--data_dir",
        type=str,
        required=True
    )

    p.add_argument(
        "--labels_csv",
        type=str,
        required=True
    )

    p.add_argument(
        "--id_column",
        type=str,
        default="name"
    )

    p.add_argument(
        "--target_column",
        type=str,
        default="Aneurysm volume (V)"
    )

    # Split

    p.add_argument(
        "--split",
        choices=["val", "train", "test", "all", "external"],
        default="val",
        help="Which subset to evaluate. 'test' requires this run to actually have a "
             "held-out test set (--test_prefix/--test_split, or the default rotating "
             "test set under --n_folds > 1 with neither of those set) -- 'all' is every "
             "matched record across train+val+test combined. 'external' is for a "
             "genuinely separate dataset passed via --data_dir (e.g. a held-out "
             "institution/cohort with its own ID naming scheme) -- it evaluates EVERY "
             "matched record there and skips train/val/test split reconstruction "
             "entirely, since the training run's --val_prefix/--test_prefix/--val_split "
             "describe the TRAINING data's naming scheme and are meaningless (or, worse, "
             "silently wrong) applied to a different dataset's IDs."
    )

    # Optional categorical confusion matrix for a REGRESSION target's
    # predictions -- generic, not tied to volume or any fixed category
    # count. Omit both to skip this entirely and get regression metrics
    # only, which is the right choice for any target without an
    # established categorical convention (e.g. neck width doesn't have a
    # natural small/medium/large split the way volume arguably does --
    # its own established clinical convention is a BINARY narrow/wide
    # split at 4mm, not a 3-way split at all).
    p.add_argument(
        "--category_thresholds",
        type=float,
        nargs="+",
        default=None,
        help="Sorted ascending thresholds splitting predictions into discrete categories, in "
             "the same units as --target_column. One threshold -> 2 categories (e.g. a single "
             "'4.0' for narrow/wide neck width). Two thresholds -> 3 categories (e.g. '65 500' "
             "for small/medium/large volume, this pipeline's original convention). Any number "
             "of thresholds supported. Omit entirely to skip the categorical confusion matrix "
             "and report regression metrics only."
    )
    p.add_argument(
        "--category_names",
        type=str,
        nargs="+",
        default=None,
        help="Category names, one MORE than --category_thresholds (N thresholds partition the "
             "line into N+1 intervals). E.g. 'narrow wide' for one threshold, 'small medium "
             "large' for two. Required if --category_thresholds is given."
    )

    p.add_argument(
        "--val_split",
        type=float,
        default=None,
        help="Override validation split. Normally loaded from fine-tuning config. Ignored if "
             "--val_prefix/--test_prefix or --n_folds (from either this override or the "
             "fine-tuning config) apply instead -- see split_all_records()."
    )

    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed. Normally loaded from fine-tuning config."
    )

    p.add_argument(
        "--n_folds",
        type=int,
        default=None,
        help="Override cross-validation fold count. Normally loaded from the fine-tuning "
             "config -- you shouldn't usually need to pass this, since it should match "
             "whatever the actual training run used to reconstruct the SAME split."
    )

    p.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Override which fold to evaluate. Normally loaded from the fine-tuning config -- "
             "same caveat as --n_folds."
    )

    # Data preprocessing overrides

    p.add_argument(
        "--batch_size",
        type=int,
        default=16
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=4
    )

    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    # Output

    p.add_argument(
        "--output_dir",
        type=str,
        required=True
    )

    # Multi-target per-sample prediction dump (for out-of-fold ensembling
    # across configs -- see dump_multitarget_predictions's docstring). Only
    # meaningful for a --target_columns (multi-target) run: a single-target
    # run already gets its per-sample predictions via the existing
    # predictions.csv path below, unaffected by this flag.
    p.add_argument(
        "--dump_predictions", action="store_true",
        help="For a multi-target (--target_columns) run: skip the single-target-shaped "
             "metrics/predictions.csv/scatter-plot flow (which doesn't support multi-target "
             "and would otherwise raise) and instead write a long-format predictions_long.csv "
             "(one row per record x target) to --output_dir, with true_value/predicted_value "
             "in original units. Meant to be run with --split test once per (config, fold), "
             "so the per-fold predictions_long.csv files can be concatenated later into a "
             "full out-of-fold prediction set and ensembled across configs."
    )
    p.add_argument(
        "--run_label", type=str, default=None,
        help="Tag written into predictions_long.csv's 'config' column, identifying which "
             "finetune run/config these predictions came from (e.g. "
             "'sae_bo_masked_topk128_ia_vessel_masked_avg_staged_mlp_head'). Defaults to "
             "basename(--finetune_dir)'s parent (the EXP_NAME directory, not the fold_N "
             "subdirectory) if not given."
    )

    return p.parse_args()


# -------------------------------------------------------------------------
# Dataset
# -------------------------------------------------------------------------

class EvaluationDataset(Dataset):

    def __init__(self, records, pretrain_cfg, train_args):

        self.records = records
        self.pretrain_cfg = pretrain_cfg
        self.train_args = train_args
        # Read once, defaulting to "avg" for older finetune runs whose
        # config.json predates --pool_type entirely.
        self.pool_type = getattr(train_args, "pool_type", "avg")

    def __len__(self):

        return len(self.records)

    def __getitem__(self, idx):

        path, target = self.records[idx]

        arr = load_and_preprocess(
            path,
            self.pretrain_cfg,
            self.train_args
        )

        # Context ablation (--context_ablation), re-applied from the saved
        # training config so val/test/external inputs are ablated exactly as
        # in training (no augmentation here, so the keep-region is applied
        # directly). Older configs without the field -> no ablation.
        ctx_keep = None
        if context_ablation_active(self.train_args):
            ctx_fill = resolve_context_fill(arr, self.train_args)
            ctx_keep = compute_context_keep(path, self.train_args)   # EDT or sphere, from config

        # Mask loading mirrors DownstreamDataset in finetune.py -- no
        # augmentation here (evaluation is deterministic), so no need for
        # the joint channel-stacking-for-spatial-transform trick used on
        # the train split there, just load (or fall back to all-ones) each
        # requested suffix directly. mask_injection/mask_suffix are read
        # from train_args (the saved training config), never re-specified
        # at eval time -- same principle as pool_type/normalize/everything
        # else this script reads from there rather than trusting a fresh
        # CLI flag that could disagree with what the model was actually
        # trained with.
        #
        # ONE array PER requested suffix (matches --mask_suffix, which can
        # list more than one, e.g. '_mask _vessel') -- required for
        # correctness now that PredictionHead's masked_avg/dual pooling is
        # built with n_mask_channels = len(--mask_suffix): passing back a
        # single-channel mask here when the model was trained with, say,
        # n_mask_channels=2 would silently shape-mismatch inside
        # _masked_avg_pool.
        mask_injection = getattr(self.train_args, "mask_injection", "none")
        # Same code path as training (finetune.load_mask_channels): --mask_thresholds,
        # --mask_dilate_mm, --mask_shape, --mask_union all re-applied from the saved config.
        masks = load_mask_channels(path, self.train_args, arr, self.pool_type)

        arr = arr[np.newaxis, ...]  # (1, D, H, W)
        if ctx_keep is not None:
            arr = apply_context_keep(arr, ctx_keep, ctx_fill)
        mask_channel = np.stack(masks, axis=0)  # (n_masks, D, H, W)

        # Same three-way construction as DownstreamDataset.__getitem__ --
        # see its comments for the full reasoning.
        if mask_injection == "concat":
            x_arr = np.concatenate([arr, mask_channel], axis=0)  # (1 + n_masks, D, H, W)
        elif mask_injection == "mask_only":
            x_arr = mask_channel  # (n_masks, D, H, W)
        else:
            x_arr = arr  # (1, D, H, W)

        x = torch.as_tensor(
            x_arr,
            dtype=torch.float32
        )

        mask_t = torch.as_tensor(
            mask_channel,
            dtype=torch.float32
        )

        # BUG FIX: this used to unconditionally force float(target), which
        # crashes for classification tasks where target has ALREADY been
        # encoded to an integer class index by build_records() -- torch.long
        # is the correct dtype CrossEntropyLoss/argmax expect, matching
        # finetune.py's DownstreamDataset exactly.
        #
        # Multi-target regression (--target_columns at training time) packs
        # one np.ndarray of shape (n_targets,) per record instead of a
        # scalar -- float(target) would raise ("only length-1 arrays can be
        # converted to Python scalars") for any --target_columns of length
        # > 1. Mirrors DownstreamDataset.__getitem__'s own branch exactly,
        # same reasoning: keep the multi-target shape (B, n_targets) intact
        # rather than trying to force it through the scalar path.
        if getattr(self.train_args, "task", "regression") == "classification":
            y = torch.as_tensor(
                int(target),
                dtype=torch.long
            )
        elif isinstance(target, np.ndarray):
            y = torch.as_tensor(
                target,
                dtype=torch.float32
            )
        else:
            y = torch.as_tensor(
                float(target),
                dtype=torch.float32
            )

        return x, mask_t, y, os.path.basename(path)


# -------------------------------------------------------------------------
# Load model
# -------------------------------------------------------------------------

def resolve_pretrain_cfg(train_args):
    """Every fine-tuning config.json is now self-contained regardless of
    --model_type -- for 'pretrained' runs, finetune.py copies the
    architecture/normalization fields from the pretrained run's config.json
    onto its OWN saved config at training time; for scratch/finetuned/ctfm,
    they were always CLI-specified directly (finetuned's ultimately traces
    back through its own --run_dir chain at TRAINING time, but by the time
    that run's config.json was saved, everything needed was already copied
    onto it the same way). Either way, build_arch_cfg(train_args)
    reconstructs everything needed with no dependency on --run_dir (or the
    pretrained run even still existing) at evaluation time.

    Requires the fine-tuning config to have been written by the current
    finetune.py -- use migrate_finetune_config.py to patch configs from
    before this schema existed.
    """
    return build_arch_cfg(train_args)


def load_model(
    train_args,
    pretrain_cfg,
    device,
    finetune_dir,
    checkpoint_name
):

    # BUG FIX: this was hardcoded to 1 (regression-only), never checking
    # --task classification -- meaning evaluate.py always built a
    # single-output head regardless of what the actual checkpoint was
    # trained with. Matches finetune.py's own out_dim logic exactly now.
    #
    # Multi-target regression (--target_columns) needs the SAME out_dim
    # widening finetune.py's build_run() does -- one output per target,
    # via MultiTargetHead below rather than PredictionHead. getattr with a
    # None default means an OLD run's config.json (saved before
    # --target_columns existed) is completely unaffected: multi_target is
    # False and this whole path degrades to exactly the previous behavior.
    multi_target = train_args.task == "regression" and bool(getattr(train_args, "target_columns", None))
    out_dim = (
        train_args.num_classes if train_args.task == "classification"
        else len(train_args.target_columns) if multi_target
        else 1
    )
    # Default to "avg" for older finetune runs whose config.json predates
    # --pool_type entirely -- avoids an AttributeError on old checkpoints.
    pool_type = getattr(train_args, "pool_type", "avg")
    # Default to a single '_mask' suffix for older finetune runs whose
    # config.json predates --mask_suffix (nargs='+') entirely -- must match
    # exactly what the checkpoint's head was actually built with, since it
    # directly sets the pooled-feature width for masked_avg/dual.
    n_mask_channels = effective_n_mask_channels(train_args)   # 1 with --mask_union

    if train_args.model_type == "ctfm":

        try:
            from lighter_zoo import SegResEncoder
        except ImportError:
            raise ImportError(
                "--model_type ctfm needs the lighter_zoo package. Install with: "
                "pip install lighter_zoo --break-system-packages"
            )
        segres_encoder = SegResEncoder.from_pretrained(CTFM_HF_REPO)
        encoder = CTFMEncoder(segres_encoder).to(device)
        print(f"Loaded CT-FM encoder architecture ({CTFM_HF_REPO}) -- its weights will be "
              f"overwritten by the fine-tuned checkpoint below.")

        dummy = torch.zeros(
            (1, 1, train_args.patch_size_vox, train_args.patch_size_vox, train_args.patch_size_vox),
            device=device,
        )
        with torch.no_grad():
            z = encoder(dummy)
        latent_channels = z.shape[1]

        if multi_target:
            head = MultiTargetHead(
                in_channels=latent_channels,
                hidden_dim=train_args.head_hidden_dim,
                n_targets=out_dim,
                pool_type=pool_type,
                dropout=train_args.dropout,
                head_type=getattr(train_args, "head_type", "mlp"),
                n_mask_channels=n_mask_channels,
            )
        else:
            head = PredictionHead(
                in_channels=latent_channels,
                hidden_dim=train_args.head_hidden_dim,
                out_dim=out_dim,
                pool_type=pool_type,
                dropout=train_args.dropout,
                head_type=getattr(train_args, "head_type", "mlp"),
                n_mask_channels=n_mask_channels,
            )
        model = EncoderWithHead(encoder, head)

    elif train_args.model_type in ["pretrained", "scratch", "finetuned"]:
        # NOTE: "finetuned" was previously missing from this list entirely
        # -- evaluating a --model_type finetuned run would have hit the
        # else branch below and raised "Unknown model type". No special
        # handling needed once included here: at EVAL time we're loading
        # the FULL already-fine-tuned EncoderWithHead checkpoint (below),
        # not doing the partial encoder-only warm-start load finetune.py's
        # own --model_type finetuned does at TRAINING time -- architecture
        # reconstruction is identical to pretrained/scratch either way.

        # BUG FIX: this used to call build_model() directly, which never
        # applied the decoder-freeing cleanup finetune.py's training runs
        # do for --encoder_arch ae -- so evaluate.py would build a FULL
        # architecture (decoder included) and then fail with a strict
        # state_dict "missing key(s)" error trying to load a checkpoint
        # that was saved WITHOUT decoder weights. free_decoder_if_unused
        # must run BEFORE the full checkpoint load further below (opposite
        # order from finetune.py's own --model_type pretrained branch,
        # which loads a RAW train_ae.py checkpoint that still HAS decoder
        # weights and must free them only afterward) -- see
        # free_decoder_if_unused's docstring for why the ordering differs.
        full_model = build_architecture(pretrain_cfg)
        free_decoder_if_unused(full_model, pretrain_cfg)

        # BUG FIX: this was previously called with only (full_model,
        # model_type), silently defaulting sparsity="none" regardless of
        # what the model was ACTUALLY trained with -- meaning top-k masking
        # never fired during evaluation, and the head received the full
        # dense latent instead of the sparse one its weights were trained
        # against. Mirrors finetune.py's load_encoder() exactly now.
        sparsity = getattr(pretrain_cfg, "sparsity", "none")
        topk_k = getattr(pretrain_cfg, "topk_k", None)
        # BUG FIX: this used to hardcode reapply=True whenever
        # train_args.model_type != "pretrained", which silently ignored a
        # saved --reapply_topk_sparsity=false for a --model_type finetuned
        # source. finetune.py's own load_encoder() treats "pretrained" and
        # "finetuned" identically here (source_had_weights = model_type in
        # ("pretrained", "finetuned")) -- both warm-start from a checkpoint
        # that already has real trained weights, so both should read the
        # saved flag; only a truly weight-less source ("scratch"/"ctfm")
        # hardcodes True. Mirrors finetune.py's load_encoder() exactly now,
        # for real this time -- the comment above claimed this before but
        # the "finetuned" case was still wrong.
        source_had_weights = train_args.model_type in ("pretrained", "finetuned")
        reapply = (
            getattr(train_args, "reapply_topk_sparsity", True)
            if source_had_weights
            else True
        )

        encoder = PretrainedEncoder(
            full_model,
            "ae",
            sparsity=sparsity,
            topk_k=topk_k,
            reapply_topk_sparsity=reapply,
        )

        if sparsity == "topk":
            print(f"Encoder uses top-k sparsity (topk_k={topk_k}, reapply={reapply})")

        encoder = encoder.to(device)

        dummy = torch.zeros(
            (
                1,
                getattr(train_args, "in_channels", 1),
                train_args.patch_size_vox,
                train_args.patch_size_vox,
                train_args.patch_size_vox
            ),
            device=device
        )

        with torch.no_grad():

            z = encoder(dummy)

        latent_channels = z.shape[1]

        if multi_target:
            head = MultiTargetHead(
                in_channels=latent_channels,
                hidden_dim=train_args.head_hidden_dim,
                n_targets=out_dim,
                pool_type=pool_type,
                dropout=train_args.dropout,
                head_type=getattr(train_args, "head_type", "mlp"),
                n_mask_channels=n_mask_channels,
            )
        else:
            head = PredictionHead(
                in_channels=latent_channels,
                hidden_dim=train_args.head_hidden_dim,
                out_dim=out_dim,
                pool_type=pool_type,
                dropout=train_args.dropout,
                head_type=getattr(train_args, "head_type", "mlp"),
                n_mask_channels=n_mask_channels,
            )

        model = EncoderWithHead(
            encoder,
            head
        )

    elif train_args.model_type == "cnn":
        # --model_type cnn (a plain Simple3DCNN with no encoder/head split)
        # has been REMOVED from finetune.py entirely -- Simple3DCNN no
        # longer exists anywhere to reconstruct this architecture from.
        # Same legacy guard finetune.py's own --model_type finetuned
        # warm-start path uses for exactly this situation.
        raise ValueError(
            f"{finetune_dir}/config.json was trained with the now-removed --model_type "
            f"cnn -- Simple3DCNN was deleted from finetune.py, so there's no way to "
            f"reconstruct this architecture here anymore. Evaluating an old cnn-type "
            f"checkpoint requires an older revision of finetune.py/evaluate.py that still "
            f"defines Simple3DCNN."
        )

    else:

        raise ValueError(
            f"Unknown model type: {train_args.model_type}"
        )

    checkpoint_path = os.path.join(
        finetune_dir,
        checkpoint_name
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    # strict=False + manual inspection, not strict=True: this model was
    # just built with free_decoder_if_unused already applied (decoder
    # freed BEFORE loading, correct for NEW-style checkpoints saved by the
    # current finetune.py, which never had a decoder to begin with). OLD
    # checkpoints -- trained before that optimization existed -- genuinely
    # DO contain decode.* weights, which would show up as "unexpected"
    # against this now-decoder-free model. Rather than requiring the
    # caller to know which vintage a given checkpoint is, tolerate
    # decode.*-only mismatches in EITHER direction (missing or unexpected)
    # and warn loudly about anything else, which would indicate a real
    # architecture mismatch rather than just this specific decoder-freeing
    # version difference.
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    concerning_missing = [k for k in missing_keys if ".decode." not in k]
    concerning_unexpected = [k for k in unexpected_keys if ".decode." not in k]

    if concerning_missing or concerning_unexpected:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} doesn't match the reconstructed architecture, and not "
            f"just in the expected decode.*-freeing way: "
            f"{len(concerning_missing)} unexplained missing key(s), "
            f"{len(concerning_unexpected)} unexplained unexpected key(s) "
            f"(e.g. {(concerning_missing + concerning_unexpected)[:5]}). This looks like a genuine "
            f"architecture mismatch, not just an old/new decoder-freeing checkpoint difference."
        )

    if missing_keys or unexpected_keys:
        print(f"[INFO] Checkpoint vintage mismatch on decode.* weights only (expected, harmless): "
              f"{len(missing_keys)} missing, {len(unexpected_keys)} unexpected -- this checkpoint "
              f"predates/postdates the decoder-freeing optimization relative to this model build, "
              f"but the encoder+head weights that actually matter loaded correctly.")

    model = model.to(device)

    model.eval()

    print(
        f"Loaded checkpoint: {checkpoint_path}"
    )

    return model


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------

def compute_metrics(
    targets,
    preds,
    baseline_mean,
    baseline_median
):

    targets = np.asarray(targets)
    preds = np.asarray(preds)

    errors = preds - targets

    abs_errors = np.abs(errors)

    mae = float(
        abs_errors.mean()
    )

    median_ae = float(
        np.median(abs_errors)
    )

    rmse = float(
        np.sqrt(
            np.mean(errors ** 2)
        )
    )

    ss_res = np.sum(
        errors ** 2
    )

    ss_tot = np.sum(
        (targets - targets.mean()) ** 2
    )

    r2 = (
        float(1.0 - ss_res / ss_tot)
        if ss_tot > 0
        else float("nan")
    )

    # Pearson correlation

    if len(targets) > 1:

        pearson_r, pearson_p = pearsonr(
            targets,
            preds
        )

        spearman_r, spearman_p = spearmanr(
            targets,
            preds
        )

    else:

        pearson_r = pearson_p = float("nan")
        spearman_r = spearman_p = float("nan")

    # Log-space MAE

    log_mae = float(
        np.mean(
            np.abs(
                np.log1p(
                    np.clip(preds, 0, None)
                )
                -
                np.log1p(targets)
            )
        )
    )

    # SMAPE

    denom = (
        np.abs(preds)
        +
        np.abs(targets)
    )

    valid = denom > 1e-8

    smape = float(
        100.0
        *
        np.mean(
            2.0
            *
            abs_errors[valid]
            /
            denom[valid]
        )
    )

    # -------------------------------------------------------------
    # Mean baseline
    #
    # baseline_mean/baseline_median are None when --split external couldn't
    # reconstruct the original training split to compute them (see main());
    # in that case the baseline-derived fields below are all reported as NaN
    # rather than crashing -- the actual model metrics above are unaffected.
    # -------------------------------------------------------------

    if baseline_mean is None:

        mean_mae = mean_rmse = float("nan")

    else:

        mean_preds = np.full_like(
            targets,
            baseline_mean,
            dtype=float
        )

        mean_errors = mean_preds - targets

        mean_mae = float(
            np.mean(
                np.abs(mean_errors)
            )
        )

        mean_rmse = float(
            np.sqrt(
                np.mean(
                    mean_errors ** 2
                )
            )
        )

    # -------------------------------------------------------------
    # Median baseline
    # -------------------------------------------------------------

    if baseline_median is None:

        median_mae = median_rmse = float("nan")

    else:

        median_preds = np.full_like(
            targets,
            baseline_median,
            dtype=float
        )

        median_errors = median_preds - targets

        median_mae = float(
            np.mean(
                np.abs(median_errors)
            )
        )

        median_rmse = float(
            np.sqrt(
                np.mean(
                    median_errors ** 2
                )
            )
        )

    return {

        "n_samples": int(len(targets)),

        "mae": mae,

        "median_absolute_error": median_ae,

        "rmse": rmse,

        "r2": r2,

        "pearson_r": float(pearson_r),

        "pearson_p": float(pearson_p),

        "spearman_r": float(spearman_r),

        "spearman_p": float(spearman_p),

        "log1p_mae": log_mae,

        "smape_percent": smape,

        "mean_baseline_mae": mean_mae,

        "mean_baseline_rmse": mean_rmse,

        "median_baseline_mae": median_mae,

        "median_baseline_rmse": median_rmse,

        "mae_improvement_vs_mean": (
            1.0 - mae / mean_mae
            if mean_mae > 0
            else float("nan")
        ),

        "mae_improvement_vs_median": (
            1.0 - mae / median_mae
            if median_mae > 0
            else float("nan")
        ),
    }


# -------------------------------------------------------------------------
# Categorical confusion matrix (any target, any number of thresholds)
# -------------------------------------------------------------------------

def categorize_by_thresholds(values, thresholds, names):
    """Generic replacement for the old categorize_volume (which was
    hardcoded to exactly 2 thresholds -> 3 categories, named small/medium/
    large) -- supports ANY number of thresholds/categories, since
    different targets have different natural categorical conventions (or
    none at all): volume's small/medium/large 3-way split is one
    convention, but neck width's established clinical convention is a
    BINARY narrow/wide split at 4mm, a structurally different shape, not
    just different numbers.

    thresholds: sorted ascending. names: exactly len(thresholds) + 1
    entries (N thresholds partition the line into N+1 intervals).
    Boundary convention (via np.digitize, right=False): values below the
    first threshold get the first name, values in [thresholds[i-1],
    thresholds[i]) get name i, values >= the last threshold get the last
    name -- i.e. each threshold is the exact boundary value inclusive to
    the category ABOVE it.
    """
    values = np.asarray(values, dtype=np.float64)
    thresholds = sorted(thresholds)

    if len(names) != len(thresholds) + 1:
        raise ValueError(
            f"--category_names needs exactly {len(thresholds) + 1} entries for "
            f"{len(thresholds)} --category_thresholds (one more name than thresholds -- N "
            f"thresholds partition the line into N+1 intervals), got {len(names)}: {names}"
        )

    bin_idx = np.digitize(values, thresholds)
    return np.array([names[i] for i in bin_idx], dtype=object)


def compute_confusion_matrix(true_categories, pred_categories, labels=("small", "medium", "large")):
    df = pd.DataFrame({"true": true_categories, "pred": pred_categories})
    cm = pd.crosstab(df["true"], df["pred"])
    # Reindex to a fixed row/column order and fill in categories with zero
    # occurrences (e.g. if nothing was ever predicted "large") rather than
    # silently dropping them.
    cm = cm.reindex(index=list(labels), columns=list(labels), fill_value=0)
    return cm


def compute_categorical_metrics(cm):
    """cm: confusion matrix DataFrame, rows=true category, columns=predicted
    category. Returns (overall_accuracy, per_class_dict)."""
    labels = cm.index.tolist()
    total = int(cm.values.sum())
    correct = int(np.trace(cm.values))
    accuracy = correct / total if total > 0 else float("nan")

    per_class = {}
    for label in labels:
        tp = int(cm.loc[label, label])
        actual_total = int(cm.loc[label, :].sum())      # row sum
        predicted_total = int(cm.loc[:, label].sum())   # column sum
        recall = tp / actual_total if actual_total > 0 else float("nan")
        precision = tp / predicted_total if predicted_total > 0 else float("nan")
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 and not (np.isnan(precision) or np.isnan(recall))
            else float("nan")
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": actual_total,
        }

    return accuracy, per_class


def save_confusion_matrix_plot(cm, output_path, title="Volume Category Confusion Matrix"):
    values = cm.values
    n = len(cm.index)

    # Row-normalized percentages (each row = one TRUE category, so this
    # answers "of all actual small aneurysms, what % got predicted as
    # each category" -- much easier to read at a glance than raw counts
    # alone, especially if the three categories have very different
    # sample sizes).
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

    # Faint gridlines between cells -- makes it much easier to tell which
    # number belongs to which cell at a glance, especially once each cell
    # has two lines of text in it.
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
            ax.text(
                j, i - 0.12, f"{count}",
                ha="center", va="center",
                color=color, fontsize=15, fontweight="bold",
            )
            ax.text(
                j, i + 0.18, f"({pct:.1f}%)",
                ha="center", va="center",
                color=color, fontsize=10,
            )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Count", fontsize=11)

    fig.text(0.5, 0.01, "Percentages are row-normalized (% of each TRUE category)",
              ha="center", fontsize=9, style="italic", color="dimgray")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(output_path, dpi=200)
    plt.close()


# -------------------------------------------------------------------------
# Quantile/bin evaluation
# -------------------------------------------------------------------------

def compute_bin_metrics(
    targets,
    preds,
    n_bins=5
):

    df = pd.DataFrame({

        "target": targets,
        "prediction": preds

    })

    try:

        df["bin"] = pd.qcut(
            df["target"],
            q=n_bins,
            duplicates="drop"
        )

    except ValueError:

        return pd.DataFrame()

    rows = []

    for bin_name, group in df.groupby(
        "bin",
        observed=True
    ):

        errors = (
            group["prediction"].values
            -
            group["target"].values
        )

        rows.append({

            "volume_range": str(bin_name),

            "n": len(group),

            "target_mean": float(
                group["target"].mean()
            ),

            "target_median": float(
                group["target"].median()
            ),

            "mae": float(
                np.mean(
                    np.abs(errors)
                )
            ),

            "median_absolute_error": float(
                np.median(
                    np.abs(errors)
                )
            ),

            "rmse": float(
                np.sqrt(
                    np.mean(
                        errors ** 2
                    )
                )
            ),

            "bias_mean_error": float(
                np.mean(errors)
            ),

        })

    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Plot
# -------------------------------------------------------------------------

def save_scatter_plot(
    targets,
    preds,
    output_path
):

    targets = np.asarray(targets)
    preds = np.asarray(preds)

    plt.figure(figsize=(7, 7))

    plt.scatter(
        targets,
        preds,
        alpha=0.7
    )

    min_val = min(
        targets.min(),
        preds.min()
    )

    max_val = max(
        targets.max(),
        preds.max()
    )

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--"
    )

    plt.xlabel(
        "True aneurysm volume"
    )

    plt.ylabel(
        "Predicted aneurysm volume"
    )

    plt.title(
        "Predicted vs True Aneurysm Volume"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def run_classification_evaluation(args, train_args, train_records, loader, model):
    """Full evaluation path for --task classification models -- a genuinely
    different flow from regression (no destandardization, no MAE/RMSE/R2,
    no quantile bins), but REUSES compute_confusion_matrix/
    compute_categorical_metrics/save_confusion_matrix_plot directly: those
    were originally built for bucketing a REGRESSION model's continuous
    predictions into categories, but the confusion-matrix machinery itself
    doesn't care where the category labels came from -- works identically
    for a model that predicts categories natively.
    """
    class_names = train_args.class_names_resolved
    print(f"\nClasses: {class_names}")

    # Majority-class baseline (classification's analog of the regression
    # mean/median baselines) -- always predict the most common TRAIN class.
    # BUG FIX: train_records is None when --split external couldn't reconstruct
    # the original training split (see main(), where this is now always defined
    # -- previously it was left undefined entirely on this path, raising
    # UnboundLocalError here). Skip the baseline instead of crashing.
    if train_records is not None:
        train_class_idx = np.array([t for _, t in train_records])
        majority_idx = int(np.bincount(train_class_idx, minlength=len(class_names)).argmax())
        majority_name = class_names[majority_idx]
        majority_baseline_acc = float((train_class_idx == majority_idx).mean())
        print(f"Majority-class baseline (always predict {majority_name!r}): "
              f"train accuracy {majority_baseline_acc:.4f}")
    else:
        majority_baseline_acc = None
        print("Majority-class baseline: skipped (original training split unavailable "
              "for --split external).")

    model.eval()
    all_true_idx, all_pred_idx, all_probs, all_files = [], [], [], []

    with torch.no_grad():
        for x, mask, y, filenames in loader:
            x = x.to(args.device, non_blocking=True)
            mask = mask.to(args.device, non_blocking=True)

            logits = model(x, mask=mask)  # (B, num_classes)
            probs = torch.softmax(logits, dim=1)
            pred_idx = torch.argmax(probs, dim=1)

            all_true_idx.append(y.cpu().numpy())
            all_pred_idx.append(pred_idx.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_files.extend(list(filenames))

    true_idx = np.concatenate(all_true_idx)
    pred_idx = np.concatenate(all_pred_idx)
    probs = np.concatenate(all_probs, axis=0)

    true_names = np.array([class_names[i] for i in true_idx])
    pred_names = np.array([class_names[i] for i in pred_idx])

    accuracy = float((true_idx == pred_idx).mean())

    # Positive class: from the saved training config (resolve_positive_class in
    # finetune.py). Older classification configs predate it -> index 1, flagged.
    pos_idx = getattr(train_args, "positive_class_index", None)
    if len(class_names) == 2 and pos_idx is None:
        pos_idx = 1
        print(f"[WARN] config.json has no positive_class_index (older run) -- using index 1 "
              f"('{class_names[1]}') as the positive class for AUPRC / prob_positive. AUROC and "
              f"Brier do not depend on this choice.")
    prob_metrics = classification_prob_metrics(true_idx, probs, pos_idx)

    print()
    print("=" * 60)
    print("EVALUATION RESULTS (classification)")
    print("=" * 60)
    print(f"n_samples                          : {len(true_idx)}")
    print(f"accuracy                           : {accuracy:.6f}")
    print(f"auroc                              : {prob_metrics['auroc']:.6f}")
    print(f"auprc                              : {prob_metrics['auprc']:.6f}"
          + (f"   (positive class: '{class_names[pos_idx]}')" if len(class_names) == 2 else "   (macro OvR)"))
    print(f"brier                              : {prob_metrics['brier']:.6f}")
    if majority_baseline_acc is not None:
        print(f"majority_baseline_accuracy         : {majority_baseline_acc:.6f}")
        print(f"accuracy_improvement_vs_majority   : {accuracy - majority_baseline_acc:+.6f}")
    else:
        print("majority_baseline_accuracy         : N/A (--split external, train split unavailable)")
        print("accuracy_improvement_vs_majority   : N/A")

    confusion_matrix = compute_confusion_matrix(true_names, pred_names, labels=class_names)
    categorical_accuracy, per_class = compute_categorical_metrics(confusion_matrix)

    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(confusion_matrix.to_string())
    print("\nPer-category precision / recall / f1:")
    for label, cm_stats in per_class.items():
        print(f"  {label:12s}: precision={cm_stats['precision']:.4f}  recall={cm_stats['recall']:.4f}  "
              f"f1={cm_stats['f1']:.4f}  support={cm_stats['support']}")

    # -------------------------------------------------------------
    # Save everything
    # -------------------------------------------------------------

    metrics = {
        "n_samples": int(len(true_idx)),
        "accuracy": accuracy,
        "auroc": prob_metrics["auroc"],
        "auprc": prob_metrics["auprc"],
        "brier": prob_metrics["brier"],
        "positive_class": class_names[pos_idx] if len(class_names) == 2 else None,
        "split": args.split,
        "majority_baseline_accuracy": majority_baseline_acc,
        "accuracy_improvement_vs_majority": (
            accuracy - majority_baseline_acc if majority_baseline_acc is not None else None
        ),
        "categorical_accuracy": categorical_accuracy,
        "class_names": class_names,
        "per_class": per_class,
    }
    with open(os.path.join(args.output_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    confusion_matrix.to_csv(os.path.join(args.output_dir, "confusion_matrix.csv"))
    save_confusion_matrix_plot(
        confusion_matrix,
        os.path.join(args.output_dir, "confusion_matrix.png"),
        title=f"Confusion Matrix ({train_args.target_column})",
    )

    def _stem(f):
        for ext in (".nii.gz", ".npy"):
            if str(f).endswith(ext):
                return str(f)[:-len(ext)]
        return str(f)

    predictions_df = pd.DataFrame({
        "case_id": [_stem(f) for f in all_files],
        "split": args.split,
        "filename": all_files,
    })
    if len(class_names) == 2:
        predictions_df["label"] = (true_idx == pos_idx).astype(int)   # 1 = positive class
        predictions_df["prob_positive"] = probs[:, pos_idx]
    else:
        predictions_df["label"] = true_idx
    predictions_df["true_class"] = true_names
    predictions_df["predicted_class"] = pred_names
    predictions_df["correct"] = true_names == pred_names
    for i, name in enumerate(class_names):
        predictions_df[f"prob_{name}"] = probs[:, i]
    predictions_df.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)

    print(f"\nSaved to {args.output_dir}: evaluation_metrics.json, confusion_matrix.csv/.png, "
          f"predictions.csv")


def dump_multitarget_predictions(args, train_args, model, loader):
    """Runs inference for a multi-target (--target_columns) finetune run and writes a
    long-format predictions_long.csv (one row per record x target) with true_value/
    predicted_value in ORIGINAL units -- the multi-target counterpart to the single-target
    predictions.csv flow above, which does not support --target_columns runs (see the
    ValueError this function's caller replaces, in main(), for why).

    Reads target_standardization.json's LIST-shaped target_mean/target_std/
    log_transform_target/target_columns (finetune.py writes these as lists, not scalars,
    whenever multi_target -- see finetune.py's own comment right above where it writes that
    file) and inverts standardization + log1p exactly as finetune.py's run_epoch does for its
    own held-out test evaluation, column by column, so these predictions are in the same
    units and use the same inversion logic as test_metrics.json's.

    Intended use (out-of-fold ensembling across configs, not across folds of the SAME
    config): run this once per (config, fold) with --split test, --dump_predictions, and
    --output_dir pointed at that fold's own directory (so predictions_long.csv lands next to
    that fold's test_metrics.json). Concatenating one config's 5 fold_*/predictions_long.csv
    files gives exactly one prediction per record covering the WHOLE dataset (standard k-fold
    test rotation -- see split_records_nested_cv's docstring in finetune.py -- means every
    record is in exactly one fold's test set for a given config, so there is nothing to
    ensemble ACROSS FOLDS of one config; each record only ever gets one held-out prediction
    from it). What IS a valid, non-degenerate ensemble: concatenating this SAME record's
    predictions ACROSS DIFFERENT CONFIGS. _kfold_chunks in finetune.py builds the fold
    partition from ONLY (len(records), --seed, --n_folds) -- never from anything
    architecture-related (pooling/head/AE/topk_k) -- and every run in this project shares the
    same --seed (42, the default, never overridden) and --n_folds (5), so every config
    partitions the SAME 105-ish records into the SAME 5 chunks. A given record is therefore
    in fold i's test set for EVERY config, not just one of them -- so averaging that record's
    predicted_value across configs (all of which had it held out, none of which trained on
    it) is a real, independent-models ensemble, not a degenerate one. See
    build_prediction_ensemble.py, which does exactly this concatenation + averaging once
    enough predictions_long.csv files exist.
    """
    target_stats_path = os.path.join(args.finetune_dir, "target_standardization.json")
    with open(target_stats_path, "r") as f:
        target_stats = json.load(f)

    target_mean = np.array(target_stats["target_mean"], dtype=np.float64)
    target_std = np.array(target_stats["target_std"], dtype=np.float64)
    target_columns = target_stats["target_columns"]
    log_transform_target = set(target_stats.get("log_transform_target") or [])
    log_idx = np.array([i for i, c in enumerate(target_columns) if c in log_transform_target], dtype=int)

    n_targets = len(target_columns)
    if target_mean.shape[0] != n_targets or target_std.shape[0] != n_targets:
        raise ValueError(
            f"{target_stats_path}: target_mean/target_std length ({target_mean.shape[0]}/"
            f"{target_std.shape[0]}) doesn't match target_columns length ({n_targets}) -- "
            f"stale/mismatched target_standardization.json?"
        )

    run_label = args.run_label or os.path.basename(os.path.dirname(os.path.normpath(args.finetune_dir)))
    fold = getattr(train_args, "fold", None)

    all_preds, all_targets, all_files = [], [], []
    model.eval()
    with torch.no_grad():
        for x, mask, y, filenames in loader:
            x = x.to(args.device, non_blocking=True)
            mask = mask.to(args.device, non_blocking=True)
            out = model(x, mask=mask)  # (B, n_targets) -- no squeeze, multi-target output
            pred_transformed = out.float().cpu().numpy() * target_std + target_mean
            pred_original = pred_transformed.copy()
            if len(log_idx) > 0:
                pred_original[:, log_idx] = np.expm1(pred_transformed[:, log_idx])
            all_preds.append(pred_original)
            all_targets.append(y.cpu().numpy())  # EvaluationDataset returns raw-unit targets
            all_files.extend(list(filenames))

    preds = np.concatenate(all_preds)      # (N, n_targets)
    targets = np.concatenate(all_targets)  # (N, n_targets)

    if preds.shape[1] != n_targets:
        raise ValueError(
            f"Model output width ({preds.shape[1]}) doesn't match target_standardization.json's "
            f"target_columns length ({n_targets}) -- mismatched checkpoint/config.json pair?"
        )

    n_records = len(all_files)
    rows = {
        "record_id": np.repeat(all_files, n_targets),
        "config": run_label,
        "fold": fold,
        "split": args.split,
        "target": np.tile(target_columns, n_records),
        "true_value": targets.reshape(-1),
        "predicted_value": preds.reshape(-1),
    }
    long_df = pd.DataFrame(rows)

    out_path = os.path.join(args.output_dir, "predictions_long.csv")
    long_df.to_csv(out_path, index=False)
    print(f"\nWrote {len(long_df)} rows ({n_records} records x {n_targets} targets) to {out_path} "
          f"(config={run_label!r}, fold={fold}, split={args.split!r}).")


def main():

    args = parse_args()

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    # -------------------------------------------------------------
    # Load fine-tuning config
    # -------------------------------------------------------------

    finetune_config_path = os.path.join(
        args.finetune_dir,
        "config.json"
    )

    with open(
        finetune_config_path,
        "r"
    ) as f:

        train_args = SimpleNamespace(
            **json.load(f)
        )

    # --target_columns (multi-target regression) is REJECTED here, not
    # silently mishandled: load_model()/EvaluationDataset above ARE
    # multi-target-aware now (they build a MultiTargetHead and pass through
    # (n_targets,) targets correctly), but everything below this point in
    # main() -- compute_metrics, predictions.csv, prediction_scatter.png,
    # the categorical confusion matrix -- still assumes ONE scalar
    # prediction per sample and hasn't been extended to a per-target
    # breakdown. Letting a multi-target run fall through here would either
    # crash confusingly deep in the inference loop (out.squeeze(-1) doesn't
    # reduce a (B, n_targets) tensor to 1-D) or, worse, silently produce a
    # metrics.json that looks plausible but is wrong. finetune.py's own
    # built-in held-out test evaluation already writes a correct per-target
    # test_metrics.json for these runs (aggregate across folds with
    # compare_finetune_runs.py); analyze_global_features.py and
    # analyze_single_sample.py cover the explainability side, picking one
    # target at a time via --target_name and reusing load_model/
    # EvaluationDataset directly -- which is exactly why those two stay
    # multi-target-aware instead of this guard blocking them too.
    multi_target_run = train_args.task == "regression" and bool(getattr(train_args, "target_columns", None))
    if multi_target_run and not args.dump_predictions:
        raise ValueError(
            f"{args.finetune_dir}/config.json was trained with --target_columns "
            f"{list(train_args.target_columns)} (multi-target regression) -- this script's "
            f"metrics/predictions.csv/scatter-plot flow is still single-target-shaped and "
            f"hasn't been extended to a per-target breakdown. Use finetune.py's own held-out "
            f"test_metrics.json (written automatically at the end of training) plus "
            f"compare_finetune_runs.py to aggregate across runs/folds instead, or "
            f"analyze_global_features.py / analyze_single_sample.py (--target_name) for "
            f"per-target explainability. If what you actually want is per-sample predictions "
            f"(e.g. to ensemble across configs), pass --dump_predictions instead of hitting "
            f"this error -- that path is multi-target-aware."
        )

    # -------------------------------------------------------------
    # Load architecture config -- self-contained, no --run_dir needed.
    # -------------------------------------------------------------

    pretrain_cfg = resolve_pretrain_cfg(train_args)

    # -------------------------------------------------------------
    # Override evaluation-specific arguments
    # -------------------------------------------------------------

    # Stashed BEFORE being overwritten below, so that --split external can still
    # reconstruct the ORIGINAL training split later on, purely to compute an
    # honest regression baseline (predict the training-set mean) -- see the
    # baseline computation block further down.
    orig_data_dir = train_args.data_dir
    orig_labels_csv = train_args.labels_csv
    orig_id_column = train_args.id_column
    orig_target_column = train_args.target_column

    train_args.data_dir = args.data_dir
    train_args.labels_csv = args.labels_csv
    train_args.id_column = args.id_column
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

    if train_args.task == "classification" and not hasattr(train_args, "class_names_resolved"):
        raise ValueError(
            f"{args.finetune_dir}/config.json has --task classification but no "
            f"'class_names_resolved' -- this run predates the classification label-encoding fix "
            f"in finetune.py (it would have crashed with 'invalid literal for int()' during "
            f"training if it used non-numeric labels, so this is likely an old/incompatible "
            f"run). Re-train with the current finetune.py, or manually add a "
            f"'class_names_resolved' list -- IN THE EXACT ORDER used during that training run -- "
            f"to its config.json."
        )

    # -------------------------------------------------------------
    # Load target transformation statistics
    #
    # BUG FIX: this block used to run UNCONDITIONALLY, before the
    # multi_target_run branch (dump_multitarget_predictions, further
    # down in main()) ever gets a chance to run -- target_mean =
    # float(target_stats["target_mean"]) crashes with "TypeError:
    # float() argument must be a string or a real number, not 'list'"
    # for any multi-target run, since finetune.py writes target_mean
    # as a LIST there (one entry per --target_columns), not a scalar
    # (see finetune.py's own comment right above where it writes
    # target_standardization.json). Guarded now: multi-target runs skip
    # this scalar-shaped block entirely -- dump_multitarget_predictions
    # loads and parses target_standardization.json itself, with the
    # correct list-shaped handling, so nothing here is needed for that
    # path anyway.
    # -------------------------------------------------------------

    if not multi_target_run:
        target_stats_path = os.path.join(
            args.finetune_dir,
            "target_standardization.json"
        )

        with open(
            target_stats_path,
            "r"
        ) as f:

            target_stats = json.load(f)

        target_mean = float(
            target_stats["target_mean"]
        )

        target_std = float(
            target_stats["target_std"]
        )

        log_transform_target = bool(
            target_stats.get(
                "log_transform_target",
                False
            )
        )

    print()
    print("Evaluation configuration")
    print("------------------------")
    print(f"Model type: {train_args.model_type}")
    print(f"Pool type: {pool_type}")
    print(f"Mask suffix(es): {getattr(train_args, 'mask_suffix', ['_mask'])}")
    print(f"Patch size: {train_args.patch_size_vox}")
    print(f"Seed: {train_args.seed}")
    if args.split == "external":
        print("Split: --split external -- evaluating ALL matched records in --data_dir, "
              "no train/val/test split logic applied")
    elif getattr(train_args, "val_prefix", None):
        print(f"Split: by --val_prefix {list(train_args.val_prefix)}")
    else:
        print(f"Validation split: {train_args.val_split}")
    n_folds_display = getattr(train_args, "n_folds", 0)
    if args.split != "external" and n_folds_display and n_folds_display > 1:
        print(f"Cross-validation: fold {getattr(train_args, 'fold', 0) + 1}/{n_folds_display}")
    if args.split != "external" and getattr(train_args, "test_prefix", None):
        print(f"Held-out test set: by --test_prefix {list(train_args.test_prefix)}")
    elif args.split != "external" and getattr(train_args, "test_split", 0):
        print(f"Held-out test set: --test_split {train_args.test_split}")
    if not multi_target_run:
        print(f"Log target transform: {log_transform_target}")
    else:
        print(f"Multi-target run ({len(train_args.target_columns)} targets) -- per-target "
              f"standardization/log-transform loaded separately in dump_multitarget_predictions.")
    print()

    # -------------------------------------------------------------
    # Reconstruct the EXACT train/val/test split this run used --
    # delegates entirely to finetune.split_all_records(), which builds
    # records (finetune.build_records) and applies the full --val_prefix /
    # --test_prefix / --test_split / rotating-nested-CV / plain-CV /
    # --val_split priority logic build_dataloaders() itself uses during
    # training. Deliberately NOT reimplemented here a second time -- see
    # split_all_records' and split_records_cv's docstrings in finetune.py
    # for why an independent reimplementation of this logic is exactly
    # what has caused real bugs in this codebase before (most recently:
    # this script's own OLD version only knew about a single random
    # --val_split fraction or plain CV, so it silently reconstructed the
    # WRONG split for any run using --val_prefix, --test_prefix, or the
    # default rotating --n_folds CV).
    # -------------------------------------------------------------

    # -------------------------------------------------------------
    # Select evaluation split
    # -------------------------------------------------------------

    if args.split == "external":

        # A genuinely separate dataset (different --data_dir, its own ID/prefix
        # naming scheme -- e.g. an external institution's cohort). The training
        # run's --val_prefix/--test_prefix/--val_split describe how the TRAINING
        # data's filenames were partitioned and have no meaning here -- applying
        # them to a different dataset either matches nothing (as with a prefix
        # that doesn't occur in these filenames, which raises in split_train_val/
        # split_off_test) or, worse, silently matches the wrong records if the
        # naming schemes happen to collide. So this bypasses split_all_records()
        # entirely and just builds every matched record in --data_dir directly.
        eval_records = build_records(train_args)

    else:

        train_records, val_records, test_records = split_all_records(train_args)

        if args.split == "train":

            eval_records = train_records

        elif args.split == "val":

            eval_records = val_records

        elif args.split == "test":

            if len(test_records) == 0:
                raise RuntimeError(
                    f"--split test requested, but {args.finetune_dir} has no held-out test set -- "
                    f"it wasn't trained with --test_prefix/--test_split, nor with --n_folds > 1 "
                    f"and no --test_prefix/--val_prefix (which would rotate one in by default). "
                    f"Use --split val or --split train instead."
                )
            eval_records = test_records

        else:  # "all"

            eval_records = train_records + val_records + test_records

    if args.split == "external":

        # BUG FIX: split_all_records() is skipped entirely for --split external
        # (above), so `train_records` was previously left UNDEFINED on this path.
        # That was harmless as long as only the regression baseline touched it (it
        # had its own local reconstruction, now folded into this shared block), but
        # run_classification_evaluation() below ALSO references train_records
        # unconditionally whenever train_args.task == "classification" -- so a
        # --split external run on a classification model raised
        # "UnboundLocalError: local variable 'train_records' referenced before
        # assignment". Reconstructing it once here, shared by both the regression
        # mean/median baseline and classification's majority-class baseline, from
        # the ORIGINAL data_dir/labels_csv (stashed above, before
        # train_args.data_dir/labels_csv were overwritten to point at the external
        # set). This can fail if the original training data isn't reachable from
        # wherever --split external is being run (moved, deleted, different
        # machine/mount) -- that's fine, the baseline is informative but not
        # required, so just skip it with a clear note rather than crashing.
        try:
            baseline_args = copy.copy(train_args)
            baseline_args.data_dir = orig_data_dir
            baseline_args.labels_csv = orig_labels_csv
            baseline_args.id_column = orig_id_column
            baseline_args.target_column = orig_target_column
            train_records, _, _ = split_all_records(baseline_args)
        except Exception as e:
            print(
                f"[WARN] Could not reconstruct the original training split from "
                f"{orig_data_dir!r} to compute a baseline for --split external "
                f"({type(e).__name__}: {e}) -- skipping the mean/median/majority-class "
                f"baseline comparison. This doesn't affect the actual model evaluation below."
            )
            train_records = None

    print(
        f"Evaluating {len(eval_records)} samples"
    )

    # -------------------------------------------------------------
    # Baselines MUST use training set statistics (regression only --
    # classification's analogous "majority class" baseline is computed
    # inside run_classification_evaluation instead, since "mean of class
    # indices" is meaningless).
    # -------------------------------------------------------------

    baseline_mean, baseline_median = None, None

    if train_args.task == "regression":

        train_targets = None

        if train_records is not None:

            train_targets = np.array(
                [target for _, target in train_records],
                dtype=np.float64
            )

        if train_targets is not None:

            baseline_mean = float(
                train_targets.mean()
            )

            baseline_median = float(
                np.median(train_targets)
            )

            print(
                f"Mean baseline prediction: "
                f"{baseline_mean:.4f}"
            )

            print(
                f"Median baseline prediction: "
                f"{baseline_median:.4f}"
            )

    # -------------------------------------------------------------
    # Dataset
    # -------------------------------------------------------------

    # Fails up front (not mid-evaluation) if the saved --context_ablation
    # needs aneurysm masks that this (e.g. external) data_dir doesn't have.
    validate_context_masks(eval_records, train_args, label="evaluation records")
    validate_injection_masks(eval_records, train_args, label="evaluation records")
    report_region_stats(eval_records, train_args, f"evaluation ({args.split})")

    dataset = EvaluationDataset(
        eval_records,
        pretrain_cfg,
        train_args
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # -------------------------------------------------------------
    # Load model
    # -------------------------------------------------------------

    model = load_model(
        train_args=train_args,
        pretrain_cfg=pretrain_cfg,
        device=args.device,
        finetune_dir=args.finetune_dir,
        checkpoint_name=args.checkpoint_name
    )

    if train_args.task == "classification":
        run_classification_evaluation(args, train_args, train_records, loader, model)
        return

    if multi_target_run:
        dump_multitarget_predictions(args, train_args, model, loader)
        return

    # -------------------------------------------------------------
    # Inference
    # -------------------------------------------------------------

    all_targets = []
    all_preds = []
    all_files = []

    model.eval()

    with torch.no_grad():

        for x, mask, y, filenames in loader:

            x = x.to(
                args.device,
                non_blocking=True
            )

            mask = mask.to(
                args.device,
                non_blocking=True
            )

            out = model(x, mask=mask)

            out = out.squeeze(-1)

            pred_transformed = (
                out
                .float()
                .cpu()
                .numpy()
                *
                target_std
                +
                target_mean
            )

            if log_transform_target:

                preds = np.expm1(
                    pred_transformed
                )

            else:

                preds = pred_transformed

            targets = (
                y
                .cpu()
                .numpy()
            )

            all_preds.append(preds)

            all_targets.append(targets)

            all_files.extend(
                list(filenames)
            )

    preds = np.concatenate(
        all_preds
    )

    targets = np.concatenate(
        all_targets
    )

    # -------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------

    metrics = compute_metrics(
        targets,
        preds,
        baseline_mean,
        baseline_median
    )

    # -------------------------------------------------------------
    # Optional categorical confusion matrix (regression only) -- see
    # --category_thresholds/--category_names. Skipped entirely if neither
    # is given, which is the right default now that this pipeline is used
    # for targets (like neck width) without volume's 3-way convention.
    # -------------------------------------------------------------

    confusion_matrix, categorical_accuracy, categorical_per_class = None, None, None

    if args.category_thresholds is not None:
        if args.category_names is None:
            raise ValueError("--category_names is required when --category_thresholds is given "
                              "(needs one more name than thresholds).")

        true_categories = categorize_by_thresholds(targets, args.category_thresholds, args.category_names)
        pred_categories = categorize_by_thresholds(preds, args.category_thresholds, args.category_names)

        confusion_matrix = compute_confusion_matrix(true_categories, pred_categories, labels=args.category_names)
        categorical_accuracy, categorical_per_class = compute_categorical_metrics(confusion_matrix)

        metrics["categorical_accuracy"] = categorical_accuracy
        metrics["categorical_per_class"] = categorical_per_class

    print()
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for key, value in metrics.items():

        if key == "categorical_per_class":
            continue  # printed separately below, nested dicts don't format well inline

        if isinstance(
            value,
            float
        ):

            print(
                f"{key:35s}: {value:.6f}"
            )

        else:

            print(
                f"{key:35s}: {value}"
            )

    if confusion_matrix is not None:
        print()
        print(f"Category confusion matrix (thresholds={args.category_thresholds}, "
              f"names={args.category_names}):")
        print("(rows = true category, columns = predicted category)")
        print()
        print(confusion_matrix.to_string())
        print()
        print("Per-category precision / recall / f1:")
        for label, class_metrics in categorical_per_class.items():
            print(f"  {label:8s}: precision={class_metrics['precision']:.4f}  "
                  f"recall={class_metrics['recall']:.4f}  f1={class_metrics['f1']:.4f}  "
                  f"support={class_metrics['support']}")
    else:
        print()
        print("No --category_thresholds given -- regression metrics only, no categorical "
              "confusion matrix.")

    # -------------------------------------------------------------
    # Save metrics
    # -------------------------------------------------------------

    metrics_path = os.path.join(
        args.output_dir,
        "evaluation_metrics.json"
    )

    with open(
        metrics_path,
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    if confusion_matrix is not None:
        confusion_matrix_path = os.path.join(args.output_dir, "confusion_matrix.csv")
        confusion_matrix.to_csv(confusion_matrix_path)

        confusion_matrix_plot_path = os.path.join(args.output_dir, "confusion_matrix.png")
        save_confusion_matrix_plot(
            confusion_matrix,
            confusion_matrix_plot_path,
            title=f"Confusion Matrix ({train_args.target_column})",
        )

    # -------------------------------------------------------------
    # Save predictions
    # -------------------------------------------------------------

    prediction_df = pd.DataFrame({

        "filename": all_files,

        "target": targets,

        "prediction": preds,

        "error": preds - targets,

        "absolute_error": np.abs(
            preds - targets
        ),

        "log1p_target": np.log1p(
            targets
        ),

        "log1p_prediction": np.log1p(
            np.clip(
                preds,
                0,
                None
            )
        ),

    })

    prediction_path = os.path.join(
        args.output_dir,
        "predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    # -------------------------------------------------------------
    # Metrics by volume quantile
    # -------------------------------------------------------------

    bin_df = compute_bin_metrics(
        targets,
        preds,
        n_bins=5
    )

    if len(bin_df) > 0:

        bin_path = os.path.join(
            args.output_dir,
            "bin_metrics.csv"
        )

        bin_df.to_csv(
            bin_path,
            index=False
        )

        print()
        print("Performance by target quantile:")
        print()

        print(
            bin_df.to_string(
                index=False
            )
        )

    # -------------------------------------------------------------
    # Scatter plot
    # -------------------------------------------------------------

    scatter_path = os.path.join(
        args.output_dir,
        "prediction_scatter.png"
    )

    save_scatter_plot(
        targets,
        preds,
        scatter_path
    )

    print()
    print(
        f"Saved results to: "
        f"{args.output_dir}"
    )


if __name__ == "__main__":

    main()