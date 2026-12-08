"""
Train a MONAI AutoEncoder (plain, deterministic -- no KL / no sampling) to
reconstruct intracranial aneurysm (IA) patches, with the goal of later
reusing the encoder for downstream prediction/classification tasks.

(The VAE / AutoencoderKL option and its KL-related flags were removed:
--kl_weight, --kl_warmup_epochs, --latent_channels, --norm_num_groups and
--attention_levels no longer exist. --model_type is kept only so existing
launch scripts that pass `--model_type ae` keep working; 'ae' is the only
accepted value.)

Design choices, and why:

  - Plain pixel-wise reconstruction loss (L1/MSE) is dominated by the large,
    smooth brain-tissue background surrounding the small aneurysm/vessel
    region. A model can get an excellent overall loss while blurring away
    the one structure you actually care about. Two optional weighting
    schemes counteract this:
      * --spatial_weight: upweights voxels near the patch center (where the
        aneurysm sits, since every patch was cropped centered on it).
      * --intensity_weight: additionally upweights bright (contrast-enhanced
        vessel/aneurysm) voxels within the patch.
    Both are togglable independently via CLI flags.

  - --structure_weight adds an SSIM-based term alongside L1/MSE. Pixelwise
    losses alone tend to produce blurry reconstructions of small structures;
    SSIM is sensitive to local structure/contrast and pushes toward sharper,
    more structurally faithful output. Set to 0 to disable.

  - --input_source {image, mask, vessel, mask_vessel} chooses WHAT the
    autoencoder sees and reconstructs:
        image (default)  the CTA patch (1 channel), exactly as before.
        mask             the binary IA mask  '<stem>_mask.npy'            (1 channel)
        vessel           the vessel map      '<stem><--vessel_suffix>.npy' (1 channel, soft [0,1])
        mask_vessel      both, stacked in that order                      (2 channels)
    For anything but 'image' the CTA intensities are never read for the
    model input: the encoder input IS the mask/vessel channel(s), and the
    reconstruction target is those same channel(s) (decoder outputs are
    logits, trained with Dice + BCE -- the same seg_loss the aux heads use --
    because plain L1/MSE on a sparse binary mask collapses toward "all
    background"). Consequences, all enforced/printed at startup rather than
    silently ignored:
      * --normalize/--norm_hu_* have no effect (nothing is HU-windowed).
      * --recon_loss, --structure_weight (SSIM), --spatial_weight* and
        --intensity_weight only re-weight/replace the CTA reconstruction
        loss, so they are ignored. --recon_weight still scales the
        reconstruction (Dice+BCE) term.
      * intensity augmentations (noise / contrast / smooth) are dropped:
        they are defined for HU-normalised CTA, not for label maps.
        Spatial ones (flip / affine / affine_rigid) still apply, jointly to
        every channel -- same as finetune.py's --mask_injection mask_only.
      * --aux_heads ia (with a mask input) or vessel (with a vessel input)
        is rejected: that head would just predict its own input.
      * --filter_degenerate still works and still reads the CTA patch (it is
        a check on the CROP, not on the model input).
    Downstream, finetune.py reads the saved `input_source` / `input_suffixes`
    / `in_channels` from this run's config.json and automatically feeds the
    matching mask/vessel channels (see finetune.py --mask_injection mask_only).

  - --normalize hu_window (the default) clips raw HU to a fixed clinical
    window (--norm_hu_min/--norm_hu_max) and rescales to [0, 1] before the
    model ever sees the data. This is applied identically to train AND val
    patches (it's deterministic preprocessing, not augmentation). A fixed
    HU window is preferred here over per-dataset z-scoring: HU is already a
    physically calibrated unit, so a fixed window is reproducible and won't
    drift as you add more patches later -- and critically, the SAME window
    must be reused unchanged when you later run the downstream classifier
    on the trained encoder. Pass --normalize none to keep raw HU values
    (not recommended -- see loss-scale note in weighted_recon_loss).

  - --filter_degenerate excludes patches that are mostly background/air
    AFTER clipping to the normalization window -- i.e. patches where the
    model would see almost nothing but a flat floor value. Useful for
    excluding crops centered near the skull base / sinuses (bone+air
    dominated) or genuinely mis-centered crops. Off by default so it
    doesn't silently shrink your dataset; enable explicitly once you've
    decided on threshold values (see qa_check_patches.py for the same idea
    applied as a standalone report before training).

  - The model is MONAI's plain AutoEncoder (deterministic spatial latent, no
    KL). Combine with --sparsity topk for the standard sparse-autoencoder
    recipe from the interpretability literature -- the intended path for
    sparse experiments. The actual submodule names (self.encode,
    self.intermediate, self.decode) were confirmed directly from MONAI
    source. The latent is the output of the LAST --channels stage, at
    whatever width that is (e.g. 64 channels for the default 32,64,64).

  - --aux_heads {ia, vessel, axis} turns the autoencoder into a MULTI-TASK
    autoencoder: one shared encoder/bottleneck, ONE decoder with extra output
    channels, so the same latent has to (a) reconstruct the image and (b)
    segment / describe the structures the downstream tasks care about.
    Output channel layout (always in this order, only enabled heads present):
        [0]      image reconstruction                    (always)
        [1]      IA mask logit            (--aux_heads ia)
        [next]   vessel-map logit         (--aux_heads vessel)
        [next 3] vessel axis direction    (--aux_heads axis)
    Why: reconstruction alone lets the encoder spend capacity on intensity /
    texture. Forcing the SAME bottleneck to also segment the aneurysm and its
    parent vessel forces it to encode their geometry AND the relationship
    between them (neck, angle, artery diameter) -- exactly what the
    downstream morphology-regression tasks need.
      * The decoder deliberately has NO skip connections (plain MONAI
        AutoEncoder), so all mask/axis information must pass through the
        bottleneck you later fine-tune from. Do not add U-Net skips.
      * The encoder input stays 1-channel (image only). Masks are targets,
        never inputs; downstream you can still supply masks by dual pooling.
      * Encoder parameter names (encode.*, intermediate.*) are unchanged, so
        existing finetune-side load_encoder code keeps working. Only the
        decoder's tail differs: with aux heads the AE decodes to a full-width
        feature map and a 1x1x1 conv (`decode.heads`) emits all output
        channels (see build_model for why MONAI's own last layer isn't used).
      * Companion files, next to each <id>.npy patch (same shape, same
        orientation/voxel grid as the patch):
            <id>_mask.npy    binary IA mask, (D,H,W)            [ia head, or --spatial_weight_source mask*]
            <id>_vessel.npy  vesselness / vessel prob. in [0,1], (D,H,W)  [vessel head, axis head, mask_vessel]
            <id>_axis.npy    unit vessel-axis vectors, (3,D,H,W)          [axis head]
        --aux_heads axis: the 3 components MUST be in the patch's array-axis
        order (component 0 along axis 0 = D, 1 along H, 2 along W), in voxel
        units (assumes isotropic voxels, like the rotation augmentation). The
        sign of each vector is irrelevant (it's an axis, not a direction);
        the natural output of a Hessian eigen-decomposition is fine. The axis
        loss is 1 - cos^2 between predicted and target axis, weighted by
        vesselness, so it is sign-invariant and only counts vessel voxels.
      * Because the axis target is a rotation-COVARIANT field, spatial
        augmentation can't just resample it like a scalar image. When the
        axis head is on, a custom rigid augmenter (flip / rotation /
        translation [/ scale]) is used, which also rotates the target field
        (as the sign-invariant tensor v v^T) consistently with the image.
      * Losses: recon (as before) + ia_w * (Dice + BCE) + vessel_w * (Dice +
        BCE, soft targets OK) + axis_w * axis loss. Vessel labels from Frangi
        are pseudo-labels, hence the lower default weight (0.5).
      * --init_from loads a previous checkpoint (e.g. the RSNA-pretrained AE)
        and skips any tensor whose shape doesn't match (the final decoder
        layer), so the same weights can seed a multi-task run.

Usage example:
    python train_ae.py \
        --patch_dir RSNA_data/patches \
        --output_dir runs/ae_v1 \
        --val_split 0.15 \
        --augmentations flip affine noise \
        --spatial_weight --intensity_weight \
        --structure_weight 0.1 \
        --filter_degenerate --degenerate_hu_threshold -90 --degenerate_max_fraction 0.9 \
        --epochs 300 --batch_size 32

    # Sparse autoencoder variant (classic recipe: plain AE + top-k):
    python train_ae.py \
        --patch_dir RSNA_data/patches --output_dir runs/sparse_ae_v1 \
        --sparsity topk --topk_k 32 \
        --filter_degenerate --degenerate_hu_threshold -90 --degenerate_max_fraction 0.9 \
        --epochs 300 --batch_size 32

    # Mask-guided reconstruction, continuing from RSNA-pretrained weights,
    # on data with real per-patch segmentation masks (bo_original dataset,
    # extract_bo_original_dataset.py's paired <id>.npy / <id>_mask.npy
    # output). Ground-truth mask replaces the synthetic Gaussian:
    python train_ae.py \
        --patch_dir bo_original_patches --output_dir runs/ae_bo_maskweighted \
        --spatial_weight --spatial_weight_source mask --mask_blur_sigma_vox 1.0 \
        --intensity_weight \
        --epochs 300 --batch_size 32

    # Multi-task AE on BO data: reconstruction + IA mask + vessel map (+ axis).
    # Needs <id>_mask.npy and <id>_vessel.npy (and <id>_axis.npy for 'axis')
    # next to each patch. Larger translation jitter discourages the IA head
    # from just learning "the blob is always at the center".
    python train_ae.py \
        --patch_dir bo_original_patches --output_dir runs/ae_mt_v1 \
        --channels 32,64,64 --strides 2,2,2 \
        --aux_heads ia vessel axis --ia_weight 1.0 --vessel_weight 0.5 --axis_weight 0.25 \
        --spatial_weight --spatial_weight_source mask_vessel \
        --augmentations flip affine_rigid noise --translate_vox 8 \
        --val_split 0.15 --epochs 300 --batch_size 16

    # Same, but seeded from the RSNA-pretrained AE (ablation):
    python train_ae.py ... --init_from runs/rsna_ae/best_model.pt

    # MASK-ONLY autoencoder (no CTA input): encoder sees the IA mask and the
    # vessel map as 2 input channels and reconstructs them. Use
    # --input_source mask or vessel for a single channel. Spatial
    # augmentations only (intensity ones are dropped automatically).
    python train_ae.py \
        --patch_dir bo_original_patches --output_dir runs/ae_bo_maskvessel_only \
        --input_source mask_vessel --vessel_suffix _vesselness_v2 \
        --channels 32,64,64 --strides 2,2,2 \
        --augmentations flip affine_rigid --translate_vox 4 \
        --val_prefix Ts --epochs 300 --batch_size 16
"""

import os
import re
import glob
import json
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from monai.networks.nets import AutoEncoder
from monai.losses import SSIMLoss
from monai.transforms import (
    Compose,
    RandFlip,
    RandAffine,
    RandGaussianNoise,
    RandAdjustContrast,
    RandGaussianSmooth,
)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

INPUT_SOURCES = ["image", "mask", "vessel", "mask_vessel"]


def _model_type_arg(value):
    """argparse `type` for --model_type: accepts 'ae' only, with a clear message
    for the removed 'vae' instead of argparse's generic 'invalid choice'."""
    v = str(value).strip().lower()
    if v == "ae":
        return "ae"
    if v == "vae":
        raise argparse.ArgumentTypeError(
            "--model_type vae (MONAI AutoencoderKL) has been removed from train_ae.py, together "
            "with --kl_weight/--kl_warmup_epochs/--latent_channels/--norm_num_groups/"
            "--attention_levels. Use the default plain AutoEncoder (omit --model_type, or pass "
            "--model_type ae)."
        )
    raise argparse.ArgumentTypeError(f"invalid --model_type {value!r}: only 'ae' is supported")


def resolve_input_source(args):
    """Returns (input_suffixes, in_channels) for args.input_source.
    image -> ([], 1): the CTA patch, no companion files read as model input.
    Otherwise the encoder input channels ARE these companion files, in this
    fixed order (IA mask first, then vessel map)."""
    src = getattr(args, "input_source", "image")
    if src == "image":
        return [], 1
    if src == "mask":
        return ["_mask"], 1
    if src == "vessel":
        return [args.vessel_suffix], 1
    if src == "mask_vessel":
        return ["_mask", args.vessel_suffix], 2
    raise ValueError(f"unknown --input_source {src!r}")


def parse_args():
    p = argparse.ArgumentParser(description="Train a MONAI AutoEncoder on IA patches (CTA and/or mask/vessel inputs).")

    # Data
    p.add_argument("--patch_dir", type=str, default="RSNA_data/patches",
                    help="Directory of .npy patch files (output of extract_ia_patches.py)")
    p.add_argument("--val_split", type=float, default=0.0,
                    help="Fraction of patches held out for validation (0.0 = all train). "
                         "Random split; ignored (with a warning) if --val_prefix is given.")
    p.add_argument("--val_prefix", type=str, nargs="+", default=None,
                    help="Use the official split encoded in the file names instead of a random one: "
                         "every patch whose file name STARTS WITH one of these prefixes becomes "
                         "validation, everything else is train. E.g. --val_prefix Ts for BO's "
                         "Tr<ID>.npy / Ts<ID>.npy naming.")
    p.add_argument("--exclude_prefix", type=str, nargs="+", default=None,
                    help="Drop every patch whose file name starts with one of these prefixes from "
                         "BOTH train and val (e.g. --exclude_prefix Ts to keep BO's Ts files "
                         "completely untouched as a held-out test set). Can be combined with "
                         "--val_split to carve a random validation set out of the remaining files.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)

    # Augmentation (any combination, or 'none')
    p.add_argument("--augmentations", type=str, nargs="+",
                    choices=["none", "flip", "affine", "affine_rigid", "noise", "contrast", "smooth"],
                    default=["none"],
                    help="Which augmentations to apply to TRAIN patches. "
                         "Pass multiple, e.g. --augmentations flip affine noise")
    p.add_argument("--translate_vox", type=float, default=4.0,
                    help="Max random translation (voxels, per axis) for affine / affine_rigid. "
                         "Default 4 reproduces the previous behaviour. Consider ~8 for multi-task "
                         "pretraining so the IA head can't rely on 'the aneurysm is always at the center'.")
    p.add_argument("--noise_std", type=float, default=None,
                    help="Std-dev for RandGaussianNoise (only used if 'noise' is in --augmentations). "
                         "If unset, defaults to 0.02 when --normalize hu_window is active "
                         "(i.e. ~2%% of the [0,1] range), or 15.0 for raw HU.")

    # Intensity normalization (deterministic preprocessing, applied to train AND val)
    p.add_argument("--normalize", type=str, choices=["hu_window", "none"], default="hu_window",
                    help="hu_window: clip to [norm_hu_min, norm_hu_max] and rescale to [0,1]. "
                         "none: keep raw HU (not recommended, see docstring).")
    p.add_argument("--norm_hu_min", type=float, default=-100.0,
                    help="HU value mapped to 0.0 after normalization")
    p.add_argument("--norm_hu_max", type=float, default=700.0,
                    help="HU value mapped to 1.0 after normalization")

    # Filter out patches that are mostly background/air after clipping.
    # Uses percent-of-voxels-below-threshold (post-clip) rather than mean or
    # median: mean can be skewed by a few extreme outlier voxels even after
    # clipping is meant to bound them, and median is a single point estimate
    # that doesn't capture HOW MUCH of the patch is background. Percent of
    # voxels below a threshold directly answers "how much of this patch is
    # actually background vs. tissue", robust to outliers, and mirrors the
    # air_fraction metric already validated in qa_check_patches.py.
    p.add_argument("--filter_degenerate", action="store_true",
                    help="Exclude patches that are mostly background/air (post-clip) from training/val")
    p.add_argument("--degenerate_hu_threshold", type=float, default=0.0,
                    help="Post-clip HU value at/below which a voxel counts as 'background' "
                         "for filtering purposes. 0.0 = literally negative HU. Use something "
                         "closer to your --norm_hu_min (e.g. -100) to only catch true air/"
                         "sentinel padding rather than borderline low-density tissue like fat.")
    p.add_argument("--degenerate_max_fraction", type=float, default=0.9,
                    help="Exclude a patch if MORE than this fraction of its (post-clip) voxels "
                         "are <= --degenerate_hu_threshold")

    # Loss toggles
    p.add_argument("--recon_loss", type=str, choices=["l1", "mse"], default="l1")
    p.add_argument("--spatial_weight", action="store_true",
                    help="Enable spatially-weighted reconstruction loss (upweight patch center)")
    p.add_argument("--spatial_weight_source", type=str, choices=["gaussian", "mask", "mask_vessel"], default="gaussian",
                    help="gaussian (default): synthetic Gaussian centered on the patch, as before -- "
                         "the only option that made sense when all we had was a center coordinate. "
                         "mask: use a REAL per-sample segmentation mask as the weight instead, loaded "
                         "from a '<patch_stem>_mask.npy' companion file next to each patch (exactly "
                         "what extract_bo_original_dataset.py produces). Ground truth beats an assumed "
                         "Gaussian whenever it's actually available. Requires every file in --patch_dir "
                         "to have a matching _mask.npy -- this is checked upfront and fails loudly "
                         "rather than silently falling back to gaussian for missing ones, since a "
                         "silent fallback would defeat the point of asking for mask supervision. "
                         "mask_vessel: like 'mask', but the weight is the voxel-wise MAX of the "
                         "(blurred) IA mask and the vessel map from '<stem>_vessel.npy', so both the "
                         "aneurysm and the vessel tree are upweighted in the reconstruction loss.")
    p.add_argument("--mask_blur_sigma_vox", type=float, default=1.0,
                    help="Only used when --spatial_weight_source mask. Gaussian-blurs the binary mask "
                         "by this many voxels before using it as a weight, giving a soft falloff at the "
                         "aneurysm boundary rather than a razor-sharp binary cutoff (which risks "
                         "over-penalizing near-boundary reconstruction error). 0.0 = exact binary mask, "
                         "no smoothing.")
    p.add_argument("--spatial_sigma_frac", type=float, default=0.25,
                    help="Gaussian sigma for spatial weighting, as a fraction of the patch's min dimension. "
                         "Only used when --spatial_weight_source gaussian.")
    p.add_argument("--spatial_floor", type=float, default=0.2,
                    help="Minimum weight at the patch periphery (0-1); keeps some signal from the "
                         "background. Used for both gaussian and mask sources.")
    p.add_argument("--intensity_weight", action="store_true",
                    help="Enable intensity-aware weighting (upweight bright/vascular voxels). "
                         "Can be combined with --spatial_weight.")
    p.add_argument("--intensity_floor", type=float, default=0.3,
                    help="Minimum weight for the darkest voxels (0-1)")
    p.add_argument("--intensity_val_min", type=float, default=None,
                    help="Value (in whatever scale the model actually sees, i.e. post-normalization) "
                         "mapped to the intensity-weight floor. If unset, defaults to 0.0 when "
                         "--normalize hu_window is active, or -100.0 for raw HU.")
    p.add_argument("--intensity_val_max", type=float, default=None,
                    help="Value (post-normalization) mapped to the intensity-weight ceiling (1.0). "
                         "If unset, defaults to 1.0 when --normalize hu_window is active, "
                         "or 700.0 for raw HU.")
    p.add_argument("--structure_weight", type=float, default=0.0,
                    help="Weight for an SSIM-based structure-sensitive loss term added to recon loss. "
                         "0.0 disables it.")
    p.add_argument("--ssim_data_range", type=float, default=None,
                    help="Dynamic range SSIM expects the data in. If unset, defaults to 1.0 when "
                         "--normalize hu_window is active, or 1000.0 (approx. raw HU spread) otherwise.")
    # What the autoencoder sees / reconstructs (see module docstring).
    p.add_argument("--input_source", type=str, choices=INPUT_SOURCES, default="image",
                    help="image (default): the CTA patch, 1 channel -- unchanged behaviour. "
                         "mask: the binary IA mask '<stem>_mask.npy' only. vessel: the vessel map "
                         "'<stem><--vessel_suffix>.npy' only. mask_vessel: both, as 2 input "
                         "channels (mask first, then vessel). For mask/vessel/mask_vessel there is "
                         "NO CTA input: the encoder input and the reconstruction target are those "
                         "channel(s), reconstructed with Dice+BCE. --normalize/--recon_loss/"
                         "--structure_weight/--spatial_weight*/--intensity_weight and the "
                         "intensity augmentations (noise/contrast/smooth) are ignored/dropped in "
                         "this mode (a warning is printed for each one that was actually set). "
                         "Requires the corresponding companion file(s) next to every patch.")

    # Multi-task auxiliary heads (see docstring). Default: none = old behaviour.
    p.add_argument("--aux_heads", type=str, nargs="+", choices=["ia", "vessel", "axis"], default=[],
                    help="Extra decoder output heads: ia (IA mask), vessel (vessel map), "
                         "axis (vessel axis direction field). Reconstruction is always on.")
    p.add_argument("--recon_weight", type=float, default=1.0,
                    help="Multiplier on the reconstruction terms (recon loss + --structure_weight SSIM term). "
                         "1.0 = unchanged. Lower it (e.g. 0.3) or set 0 for a purely mask-supervised encoder. "
                         "NOTE: --spatial_weight only re-weights the recon loss, so it has no effect at 0.")
    p.add_argument("--ia_weight", type=float, default=1.0, help="Weight of the IA-mask (Dice+BCE) loss")
    p.add_argument("--vessel_weight", type=float, default=0.5,
                    help="Weight of the vessel-map (Dice+BCE) loss. Lower than IA by default since "
                         "Frangi-derived labels are noisy pseudo-labels.")
    p.add_argument("--axis_weight", type=float, default=0.25, help="Weight of the vessel-axis loss")
    p.add_argument("--vessel_suffix", type=str, default="_vessel",
                    help="Suffix of the vessel / vesselness file next to each patch: '<stem><suffix>.npy'. "
                         "Default '_vessel'. Use e.g. '_vesselness' or '_vesselness_v2' to train on the maps "
                         "written by generate_vesselness_mask.py without renaming them. Files with this "
                         "suffix are never treated as patches.")
    p.add_argument("--vessel_target", type=str, choices=["soft", "binary"], default="soft",
                    help="soft: train the vessel head on the continuous vesselness values in [0,1] "
                         "(BCE accepts soft targets; avoids an arbitrary threshold). binary: "
                         "threshold at --vessel_threshold first.")
    p.add_argument("--vessel_threshold", type=float, default=0.5,
                    help="Threshold for --vessel_target binary, and for the vessel Dice metric.")
    p.add_argument("--init_from", type=str, default=None,
                    help="Optional state_dict (.pt) to initialise from, e.g. an RSNA-pretrained AE. "
                         "Tensors whose name or shape doesn't match (e.g. the final decoder layer when "
                         "adding heads) are skipped and reported.")

    # Model architecture
    p.add_argument("--model_type", type=_model_type_arg, default="ae",
                    help="Kept ONLY so existing launch scripts that pass `--model_type ae` keep "
                         "working. 'ae' (MONAI AutoEncoder) is the only supported value; 'vae' "
                         "(AutoencoderKL) was removed.")
    p.add_argument("--channels", type=str, default="32,64,64",
                    help="Comma-separated encoder/decoder channel widths, e.g. '32,64,64'. The "
                         "last value is the latent channel count.")
    p.add_argument("--num_res_blocks", type=int, default=1)
    p.add_argument("--strides", type=str, default="2,2,2",
                    help="Comma-separated downsampling strides, one per channel stage.")

    # Sparsity (applies to the latent): the classic sparse-autoencoder recipe
    # is plain AE + --sparsity topk.
    p.add_argument("--sparsity", type=str, choices=["none", "l1", "topk"], default="none",
                    help="none: no extra sparsity pressure on the latent (default). "
                         "l1: adds --sparsity_weight * mean(|latent|) to the loss (soft sparsity). "
                         "topk: architecturally zeros all but the top --topk_k latent activations "
                         "(by magnitude) per sample before decoding (hard sparsity).")
    p.add_argument("--sparsity_weight", type=float, default=1e-3,
                    help="Weight for the L1 sparsity term. Only used when --sparsity l1.")
    p.add_argument("--topk_k", type=int, default=32,
                    help="Number of latent units kept active per sample (out of the full flattened "
                         "C' * D' * H' * W' of the latent). Only used when --sparsity topk. "
                         "Print at startup shows the total latent size for reference when choosing this.")

    # Optimization
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--amp_dtype", type=str, choices=["bf16", "fp16", "none"], default="bf16")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--early_stopping_patience", type=int, default=0,
                    help="Stop training if the monitored loss (val total if a val split exists, "
                         "else train total -- same quantity best_model.pt is already checkpointed "
                         "against) doesn't improve for this many epochs (0 = disabled, run all "
                         "--epochs). Same flag name/semantics as finetune.py's own "
                         "--early_stopping_patience. Particularly useful for a --sparsity topk "
                         "CONTINUATION run (--init_from a converged dense checkpoint): the loss "
                         "spikes right when top-k switches on and needs to re-converge, so watch "
                         "that it actually plateaus (e.g. via a moderate patience like 20-30) "
                         "rather than guessing a fixed --epochs up front -- see also "
                         "--track_topk_activity for a second, complementary signal that the "
                         "continuation has settled.")
    p.add_argument("--track_topk_activity", type=lambda s: s.lower() != "false", default=True,
                    help="Only relevant for --sparsity topk. Each epoch, track what fraction of "
                         "the flattened latent's units are NEVER selected into any sample's "
                         "top-k that epoch ('dead' units -- they receive zero gradient all epoch, "
                         "a known failure mode of top-k sparse autoencoders). Printed each epoch "
                         "and saved to history.csv as train_dead_frac/val_dead_frac. Negligible "
                         "overhead (one extra add per batch); default on. Set to false to skip.")

    # Output
    p.add_argument("--output_dir", type=str, default="runs/ae_run")
    p.add_argument("--save_every", type=int, default=25,
                    help="Save a checkpoint every N epochs, in addition to best/last")

    args = p.parse_args()

    # Resolve sentinel (None) defaults so they match whatever intensity scale
    # the model actually sees post-normalization.
    is_normalized = (args.normalize == "hu_window")
    if args.intensity_val_min is None:
        args.intensity_val_min = 0.0 if is_normalized else -100.0
    if args.intensity_val_max is None:
        args.intensity_val_max = 1.0 if is_normalized else 700.0
    if args.ssim_data_range is None:
        args.ssim_data_range = 1.0 if is_normalized else 1000.0
    if args.noise_std is None:
        args.noise_std = 0.02 if is_normalized else 15.0

    args.aux_heads = sorted(set(args.aux_heads), key=["ia", "vessel", "axis"].index)
    if args.spatial_weight_source in ("mask", "mask_vessel") and not args.spatial_weight:
        print(f"[WARN] --spatial_weight_source {args.spatial_weight_source} has no effect without "
              f"--spatial_weight.")

    # ---- --input_source: what the encoder sees (saved to config.json so
    # finetune.py can feed the matching channels downstream) ----
    args.input_suffixes, args.in_channels = resolve_input_source(args)
    if args.input_source != "image":
        # Aux heads that would just predict their own input are rejected.
        if "ia" in args.aux_heads and "_mask" in args.input_suffixes:
            p.error("--aux_heads ia is redundant with --input_source "
                    f"{args.input_source}: the IA head would be trained to predict its own input "
                    "channel (the reconstruction output already IS the mask). Drop 'ia'.")
        if "vessel" in args.aux_heads and args.vessel_suffix in args.input_suffixes:
            p.error("--aux_heads vessel is redundant with --input_source "
                    f"{args.input_source}: the vessel head would be trained to predict its own input "
                    "channel (the reconstruction output already IS the vessel map). Drop 'vessel'.")

        # Everything that only re-weights/replaces the CTA reconstruction loss
        # is a no-op here -- say so for each one that was actually set, rather
        # than letting a run silently differ from what the command line says.
        ignored = []
        if args.spatial_weight:
            ignored.append("--spatial_weight")
            args.spatial_weight = False
        if args.intensity_weight:
            ignored.append("--intensity_weight")
            args.intensity_weight = False
        if args.structure_weight > 0.0:
            ignored.append(f"--structure_weight {args.structure_weight}")
            args.structure_weight = 0.0
        if args.recon_loss != "l1":
            ignored.append(f"--recon_loss {args.recon_loss}")
        if ignored:
            print(f"[WARN] --input_source {args.input_source}: ignoring {', '.join(ignored)} "
                  f"(they only apply to the CTA reconstruction loss; the mask/vessel "
                  f"reconstruction always uses Dice+BCE).")
        if args.normalize != "hu_window" or args.norm_hu_min != -100.0 or args.norm_hu_max != 700.0:
            print(f"[WARN] --input_source {args.input_source}: --normalize/--norm_hu_min/"
                  f"--norm_hu_max have no effect on the mask/vessel input.")
        dropped_aug = [a for a in args.augmentations if a in ("noise", "contrast", "smooth")]
        if dropped_aug:
            args.augmentations = [a for a in args.augmentations if a not in dropped_aug] or ["none"]
            print(f"[WARN] --input_source {args.input_source}: dropped intensity augmentation(s) "
                  f"{dropped_aug} (defined for HU-normalised CTA, not label maps). Remaining "
                  f"augmentations: {args.augmentations}")
        print(f"[input] --input_source {args.input_source}: encoder input = {args.input_suffixes} "
              f"({args.in_channels} channel{'s' if args.in_channels != 1 else ''}), no CTA input.")

    return args


# --------------------------------------------------------------------------
# Multi-task bookkeeping: which companion files / output channels are needed
# --------------------------------------------------------------------------

COMPANION_SUFFIXES = ("_mask", "_vessel", "_axis")   # '<stem><suffix>.npy' next to each patch
HEAD_NUM_CHANNELS = {"ia": 1, "vessel": 1, "axis": 3}


def uses_spatial_mask_weight(args):
    return args.spatial_weight and args.spatial_weight_source in ("mask", "mask_vessel")


def need_ia_file(args):
    return "ia" in args.aux_heads or uses_spatial_mask_weight(args)


def need_vessel_file(args):
    return ("vessel" in args.aux_heads or "axis" in args.aux_heads
            or (args.spatial_weight and args.spatial_weight_source == "mask_vessel"))


def need_axis_file(args):
    return "axis" in args.aux_heads


def n_recon_channels(args):
    """Decoder channels devoted to reconstruction: 1 for the CTA image (the
    default, and what every cfg object without an `input_source` means), or
    one per mask/vessel input channel for --input_source mask/vessel/
    mask_vessel (each input channel is reconstructed, as a logit)."""
    if getattr(args, "input_source", "image") == "image":
        return 1
    return int(getattr(args, "in_channels", 1))


def head_slices(args):
    """Output-channel slices of the decoder output, in the fixed order
    recon, ia, vessel, axis (only enabled heads present). Returns
    (dict name -> slice, total_out_channels)."""
    n_rec = n_recon_channels(args)
    slices, c = {"recon": slice(0, n_rec)}, n_rec
    for name in ("ia", "vessel", "axis"):
        if name in args.aux_heads:
            n = HEAD_NUM_CHANNELS[name]
            slices[name] = slice(c, c + n)
            c += n
    return slices, c


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Dataset / DataLoader
# --------------------------------------------------------------------------

SYM_IDX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))   # xx, yy, zz, xy, xz, yz


def axis_field_to_tensor6(axis_vec, vesselness):
    """(3,D,H,W) axis vectors + (D,H,W) vesselness -> (6,D,H,W) vesselness-
    weighted second-moment tensor T = s * v v^T, stored as its 6 unique
    components (xx, yy, zz, xy, xz, yz).

    Why a tensor instead of the raw vector: a vessel AXIS has no sign
    (v and -v are the same line), so linearly interpolating a raw vector
    field during augmentation would cancel opposite-sign neighbours toward
    zero. v v^T is sign-invariant and interpolates linearly without that
    problem; its trace is the vesselness s, which doubles as the loss weight.
    """
    v = axis_vec.astype(np.float32)
    norm = np.sqrt((v ** 2).sum(axis=0, keepdims=True))
    v = v / np.maximum(norm, 1e-6)
    s = np.clip(vesselness, 0.0, 1.0)
    return np.stack([s * v[i] * v[j] for i, j in SYM_IDX], axis=0).astype(np.float32)


def _sym6_to_full(t6):
    """(6,...) -> (3,3,...) symmetric tensor (torch or numpy)."""
    xx, yy, zz, xy, xz, yz = t6
    rows = [[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]
    stack = torch.stack if torch.is_tensor(t6) else np.stack
    return stack([stack(r, 0) for r in rows], 0)


class RigidAugment3D:
    """Flip / rotation / translation (/ isotropic scale) augmentation for a
    stacked (C, D, H, W) array that ALSO contains a rotation-covariant tensor
    field (the vessel-axis tensor from axis_field_to_tensor6). Used only when
    the axis head is enabled; otherwise the MONAI transforms are used.

    Everything is applied with one affine resampling (torch grid_sample,
    bilinear, border padding -- same boundary behaviour as the MONAI path).
    The tensor-field channels are additionally rotated: if the sampling map
    is p_in = s * Q p_out + t (Q orthogonal, includes any flips), image
    content moves by Q^T, so the second-moment tensor transforms as
    T' = Q^T T Q. (Isotropic scale doesn't change directions.)

    Voxels are assumed isotropic; coordinates are in array-axis order
    (d, h, w), matching the axis vectors' component order.
    """

    def __init__(self, aug_names, translate_vox=4.0, rotate_rad=0.15, scale_range=0.05, prob=0.7):
        self.flip = "flip" in aug_names
        self.do_affine = ("affine" in aug_names) or ("affine_rigid" in aug_names)
        # Scale only for 'affine' (same convention as the MONAI path; see
        # build_spatial_transforms docstring on why affine_rigid has none).
        self.scale_range = scale_range if "affine" in aug_names else 0.0
        self.translate_vox = translate_vox
        self.rotate_rad = rotate_rad
        self.prob = prob

    @staticmethod
    def _rotation_matrix(ax, ay, az):
        cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return rz @ ry @ rx

    def sample_params(self):
        """Returns (Q 3x3 orthogonal, s scalar, t (3,) voxels)."""
        q, s, t = np.eye(3), 1.0, np.zeros(3)
        if self.flip:
            signs = np.where(np.random.rand(3) < 0.5, -1.0, 1.0)
            q = q @ np.diag(signs)
        if self.do_affine and np.random.rand() < self.prob:
            ang = np.random.uniform(-self.rotate_rad, self.rotate_rad, size=3)
            q = self._rotation_matrix(*ang) @ q
            t = np.random.uniform(-self.translate_vox, self.translate_vox, size=3)
            if self.scale_range > 0:
                s = 1.0 + np.random.uniform(-self.scale_range, self.scale_range)
        return q, s, t

    def apply(self, x, q, s, t, tensor_channels=None):
        """Deterministic core (separated out so it can be unit-tested).
        x: np (C,D,H,W). tensor_channels: slice of the 6 T channels or None."""
        c, d, h, w = x.shape
        xt = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)[None]
        dims = (d, h, w)
        axes = [torch.arange(n, dtype=torch.float32) - (n - 1) / 2.0 for n in dims]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)          # (D,H,W,3) [d,h,w]
        a = torch.as_tensor(s * q, dtype=torch.float32)
        c_in = coords @ a.T + torch.as_tensor(t, dtype=torch.float32)               # p_in = A p_out + t
        norm = torch.tensor([n / 2.0 for n in dims], dtype=torch.float32)
        grid = (c_in / norm)[..., [2, 1, 0]][None]                                  # grid_sample wants (x,y,z)=(w,h,d)
        out = F.grid_sample(xt, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]

        if tensor_channels is not None:
            qt = torch.as_tensor(q, dtype=torch.float32)
            full = _sym6_to_full(out[tensor_channels])                              # (3,3,D,H,W)
            full = torch.einsum("ai,abxyz,bj->ijxyz", qt, full, qt)                # T' = Q^T T Q
            out[tensor_channels] = torch.stack([full[i, j] for i, j in SYM_IDX], dim=0)
        return out.numpy()

    def __call__(self, x, tensor_channels=None):
        q, s, t = self.sample_params()
        return self.apply(x, q, s, t, tensor_channels)


def build_spatial_transforms(aug_names, translate_vox=4.0, rotate_vectors=False):
    """Spatial-only augmentations (flip/affine/affine_rigid). These get
    applied jointly to a stacked [patch, spatial_weight] array so the
    weight map is carried along through any rotation/translation --
    otherwise a fixed weight template would drift out of alignment with
    the aneurysm after affine augmentation. Returns None if no spatial aug
    requested.

    affine vs affine_rigid: 'affine' includes a +/-5% random SCALE
    perturbation (scale_range below) -- completely safe for THIS module's
    own reconstruction pretraining (the "target" IS the augmented image
    itself, so there's no separate label to mismatch), but NOT safe for
    finetune.py fine-tuning on a target that's a physical SIZE measurement
    (volume, diameter, neck width, etc.) -- scaling the image changes the
    aneurysm's APPARENT size in that patch without correspondingly
    adjusting the (fixed, unmodified) label, silently introducing a
    systematic image/label mismatch specifically for size-based
    regression targets. 'affine_rigid' is rotation + translation only
    (scale_range explicitly zeroed), safe for size-based regression
    targets while still getting most of affine's benefit. Classification
    targets, or regression targets that AREN'T a raw physical measurement,
    can safely use either.

    rotate_vectors=True (needed when the vessel-axis head is on) returns a
    RigidAugment3D instead of a MONAI Compose: it applies the same kinds of
    transform but also rotates the axis tensor field consistently. Its
    __call__ signature is (stacked, tensor_channels) and it returns a plain
    numpy array.
    """
    if not aug_names or aug_names == ["none"]:
        return None

    if rotate_vectors:
        if not any(a in aug_names for a in ("flip", "affine", "affine_rigid")):
            return None
        return RigidAugment3D(aug_names, translate_vox=translate_vox)

    tfs = []
    if "flip" in aug_names:
        tfs.append(RandFlip(prob=0.5, spatial_axis=0))
        tfs.append(RandFlip(prob=0.5, spatial_axis=1))
        tfs.append(RandFlip(prob=0.5, spatial_axis=2))
    if "affine" in aug_names:
        tfs.append(RandAffine(
            prob=0.7,
            rotate_range=(0.15, 0.15, 0.15),   # radians, ~8.6 degrees max per axis
            translate_range=(translate_vox,) * 3,   # voxels; keeps aneurysm off-center sometimes
            scale_range=(0.05, 0.05, 0.05),
            padding_mode="border",
        ))
    if "affine_rigid" in aug_names:
        tfs.append(RandAffine(
            prob=0.7,
            rotate_range=(0.15, 0.15, 0.15),   # radians, ~8.6 degrees max per axis
            translate_range=(translate_vox,) * 3,   # voxels; keeps aneurysm off-center sometimes
            scale_range=(0.0, 0.0, 0.0),       # explicitly NO scale -- see docstring
            padding_mode="border",
        ))
    return Compose(tfs) if tfs else None


def build_intensity_transforms(aug_names, noise_std=0.02):
    """Intensity-only augmentations. Applied ONLY to the patch (never to the
    spatial weight map -- noise/contrast/smoothing on a weight map would be
    meaningless). `noise_std` should match whatever scale normalization
    leaves the data in (~0.02 for [0,1]-normalized, ~15.0 for raw HU)."""
    if not aug_names or aug_names == ["none"]:
        return None

    tfs = []
    if "noise" in aug_names:
        tfs.append(RandGaussianNoise(prob=0.3, mean=0.0, std=noise_std))
    if "contrast" in aug_names:
        tfs.append(RandAdjustContrast(prob=0.3, gamma=(0.8, 1.2)))
    if "smooth" in aug_names:
        tfs.append(RandGaussianSmooth(
            prob=0.2, sigma_x=(0.25, 1.0), sigma_y=(0.25, 1.0), sigma_z=(0.25, 1.0)
        ))

    return Compose(tfs) if tfs else None


def make_spatial_weight_np(shape_dhw, sigma_frac=0.25, floor=0.2):
    """Gaussian weight map centered on the patch, shape (D, H, W), as a plain
    numpy array (used inside the Dataset so it can be stacked with the patch
    and carried through spatial augmentation -- see IAPatchDataset)."""
    d, h, w = shape_dhw
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    center = np.array([d / 2.0, h / 2.0, w / 2.0])
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    sigma = sigma_frac * min(d, h, w)
    weight = np.exp(-dist2 / (2 * sigma ** 2))
    weight = floor + (1.0 - floor) * weight
    return weight.astype(np.float32)


def get_companion_path(patch_path, suffix):
    """<patch_stem>.npy -> <patch_stem><suffix>.npy (suffix in COMPANION_SUFFIXES),
    matching extract_bo_original_dataset.py's '_mask' naming."""
    assert patch_path.endswith(".npy"), f"expected a .npy patch path, got {patch_path}"
    return patch_path[:-len(".npy")] + suffix + ".npy"


def get_mask_path(patch_path):
    """<patch_stem>.npy -> <patch_stem>_mask.npy (kept for backwards compatibility)."""
    return get_companion_path(patch_path, "_mask")


def load_companion(patch_path, suffix, shape_dhw):
    """Load a companion array (float32) and check it matches the patch grid.
    '_axis' has a leading vector dim (3, D, H, W); the others are (D, H, W)."""
    path = get_companion_path(patch_path, suffix)
    arr = np.load(path).astype(np.float32)
    expected = (3, *shape_dhw) if suffix == "_axis" else tuple(shape_dhw)
    if arr.shape != expected:
        raise ValueError(f"{suffix[1:]} array shape {arr.shape} doesn't match expected {expected} for {path}")
    return arr


def mask_to_weight(mask, floor=0.2, blur_sigma_vox=1.0, extra=None):
    """Binary/soft mask (D,H,W) -> weight map floor + (1-floor)*w, shape (D,H,W).
    Ground-truth counterpart to make_spatial_weight_np (same shape of weight,
    so it combines identically with --intensity_weight and everything
    downstream). `extra` (e.g. the vessel map, already in [0,1]) is merged in
    with a voxel-wise MAX after the IA mask has been blurred."""
    mask = mask.astype(np.float32)
    if blur_sigma_vox > 0:
        try:
            from scipy.ndimage import gaussian_filter
        except ImportError:
            raise ImportError(
                "--mask_blur_sigma_vox > 0 needs scipy (gaussian_filter). "
                "Install with: pip install scipy --break-system-packages, "
                "or pass --mask_blur_sigma_vox 0 to use the exact binary mask."
            )
        mask = gaussian_filter(mask, sigma=blur_sigma_vox)

    mask = np.clip(mask, 0.0, 1.0)
    if extra is not None:
        mask = np.maximum(mask, np.clip(extra, 0.0, 1.0))
    return (floor + (1.0 - floor) * mask).astype(np.float32)


def load_mask_weight(patch_path, shape_dhw, floor=0.2, blur_sigma_vox=1.0):
    """Loads the real segmentation mask paired with this patch and turns it
    into a weight map (see mask_to_weight). Kept as a convenience wrapper."""
    return mask_to_weight(load_companion(patch_path, "_mask", shape_dhw), floor, blur_sigma_vox)


def validate_companions_available(file_paths, suffixes, split_name="train"):
    """Called upfront whenever any companion file (IA mask / vessel map /
    axis field) is needed. Fails loudly if any file is missing, rather than
    silently falling back (e.g. to a gaussian weight or a zero target) --
    a silent fallback would defeat the entire point of asking for the
    supervision, and might not be noticed until much later."""
    for suffix in suffixes:
        missing = [f for f in file_paths if not os.path.exists(get_companion_path(f, suffix))]
        if len(missing) > 0:
            raise FileNotFoundError(
                f"A '<stem>{suffix}.npy' file is required next to every patch for the selected "
                f"options, but {len(missing)} / {len(file_paths)} {split_name} files are missing one "
                f"(e.g. {missing[:5]}). Generate the missing files, or drop the option that needs them "
                f"(--aux_heads / --spatial_weight_source)."
            )
        print(f"[companions] {split_name}: all {len(file_paths)} files have a matching '{suffix}' file")


class IAPatchDataset(Dataset):
    """Loads .npy IA patches (shape (D, H, W), raw HU float32), applies
    deterministic intensity normalization (same for train AND val -- this is
    preprocessing, not augmentation), then optional augmentation.

    Everything that must stay spatially aligned with the patch is stacked as
    extra channels and carried through any spatial (flip/affine)
    augmentation IDENTICALLY to the patch:
      - the reconstruction weight map (synthetic Gaussian, or derived from the
        real IA mask / vessel map -- see spatial_weight_source),
      - the IA mask target      (load_ia),
      - the vessel-map target   (load_vessel),
      - the vessel-axis tensor field (load_axis; needs a RigidAugment3D
        spatial transform so the field is rotated properly, not just
        resampled -- enforced below).
    Intensity-only augmentations (noise/contrast/smooth) are then applied to
    the patch alone.

    input_suffixes (default empty = the CTA patch is the model input, exactly
    as before): when non-empty (e.g. ["_mask"], ["_vessel"], or
    ["_mask", "_vessel"]), the CTA file is NOT loaded for the model input at
    all -- "image" becomes the stacked companion channel(s), in this order,
    each clipped to [0, 1] (same preprocessing finetune.py's load_mask_array
    applies to the same files downstream, so train/finetune inputs match).
    The patch shape is then taken from the first companion file. HU
    normalization and intensity augmentation are skipped (they are CTA-only).

    Returns a dict of tensors:
        "image"  (n_in, D, H, W) -- always; n_in = 1 for the CTA patch, else len(input_suffixes)
        "weight" (1, D, H, W)   -- always (all ones if spatial_weight is off)
        "ia"     (1, D, H, W)   -- if load_ia
        "vessel" (1, D, H, W)   -- if load_vessel  (soft values in [0,1])
        "axis"   (6, D, H, W)   -- if load_axis (vesselness-weighted v v^T, see axis_field_to_tensor6)
    """

    def __init__(self, file_paths, spatial_transform=None, intensity_transform=None,
                 normalize="hu_window", norm_hu_min=-100.0, norm_hu_max=700.0,
                 spatial_weight=False, spatial_weight_source="gaussian",
                 spatial_sigma_frac=0.25, spatial_floor=0.2, mask_blur_sigma_vox=1.0,
                 load_ia=False, load_vessel=False, load_axis=False, vessel_suffix="_vessel",
                 input_suffixes=()):
        self.file_paths = file_paths
        self.vessel_suffix = vessel_suffix
        self.input_suffixes = tuple(input_suffixes)
        self.spatial_transform = spatial_transform
        self.intensity_transform = intensity_transform
        self.normalize = normalize
        self.norm_hu_min = norm_hu_min
        self.norm_hu_max = norm_hu_max
        self.spatial_weight = spatial_weight
        self.spatial_weight_source = spatial_weight_source
        self.spatial_sigma_frac = spatial_sigma_frac
        self.spatial_floor = spatial_floor
        self.mask_blur_sigma_vox = mask_blur_sigma_vox
        self.load_ia = load_ia
        self.load_vessel = load_vessel
        self.load_axis = load_axis
        self._base_weight_cache = None  # (shape, array) -- gaussian source only, same shape every time

        if load_axis and spatial_transform is not None and not isinstance(spatial_transform, RigidAugment3D):
            raise ValueError("load_axis=True needs a RigidAugment3D spatial transform (it rotates the "
                             "axis field); build_spatial_transforms(..., rotate_vectors=True) gives one.")

        # What must actually be read from disk for each sample.
        weight_needs_mask = spatial_weight and spatial_weight_source in ("mask", "mask_vessel")
        weight_needs_vessel = spatial_weight and spatial_weight_source == "mask_vessel"
        self._read_ia = load_ia or weight_needs_mask
        self._read_vessel = load_vessel or load_axis or weight_needs_vessel

    def __len__(self):
        return len(self.file_paths)

    def _get_gaussian_base_weight(self, shape_dhw):
        if self._base_weight_cache is None or self._base_weight_cache[0] != shape_dhw:
            w = make_spatial_weight_np(shape_dhw, self.spatial_sigma_frac, self.spatial_floor)
            self._base_weight_cache = (shape_dhw, w)
        return self._base_weight_cache[1]

    def _get_base_weight(self, shape_dhw, ia, vessel):
        if self.spatial_weight_source == "mask":
            return mask_to_weight(ia, self.spatial_floor, self.mask_blur_sigma_vox)
        if self.spatial_weight_source == "mask_vessel":
            return mask_to_weight(ia, self.spatial_floor, self.mask_blur_sigma_vox, extra=vessel)
        return self._get_gaussian_base_weight(shape_dhw)  # unchanged from before

    def __getitem__(self, idx):
        path = self.file_paths[idx]

        if self.input_suffixes:
            # Mask/vessel input: no CTA read, no HU window. Shape comes from
            # the first companion file; the rest are checked against it.
            first = np.load(get_companion_path(path, self.input_suffixes[0])).astype(np.float32)
            shape = first.shape
            in_chans = [first]
            for suffix in self.input_suffixes[1:]:
                in_chans.append(load_companion(path, suffix, shape))
            in_arr = np.clip(np.stack(in_chans, axis=0), 0.0, 1.0).astype(np.float32)  # (n_in, D, H, W)
        else:
            arr = np.load(path).astype(np.float32)
            if self.normalize == "hu_window":
                arr = np.clip(arr, self.norm_hu_min, self.norm_hu_max)
                arr = (arr - self.norm_hu_min) / (self.norm_hu_max - self.norm_hu_min)
            shape = arr.shape
            in_arr = arr[None]                                                          # (1, D, H, W)
        n_in = in_arr.shape[0]

        ia = load_companion(path, "_mask", shape) if self._read_ia else None
        vessel = load_companion(path, self.vessel_suffix, shape) if self._read_vessel else None
        if vessel is not None:
            vessel = np.clip(vessel, 0.0, 1.0)

        if self.spatial_weight:
            base_weight = self._get_base_weight(shape, ia, vessel)
        else:
            base_weight = np.ones(shape, dtype=np.float32)

        # Stack everything that must stay aligned with the patch.
        chans = [in_arr, base_weight[None]]
        layout, c = {"image": slice(0, n_in), "weight": slice(n_in, n_in + 1)}, n_in + 1
        if self.load_ia:
            chans.append(ia[None]); layout["ia"] = slice(c, c + 1); c += 1
        if self.load_vessel:
            chans.append(vessel[None]); layout["vessel"] = slice(c, c + 1); c += 1
        if self.load_axis:
            t6 = axis_field_to_tensor6(load_companion(path, "_axis", shape), vessel)
            chans.append(t6); layout["axis"] = slice(c, c + 6); c += 6
        stacked = np.concatenate(chans, axis=0)

        if self.spatial_transform is not None:
            if isinstance(self.spatial_transform, RigidAugment3D):
                stacked = self.spatial_transform(stacked, tensor_channels=layout.get("axis"))
            else:
                stacked = np.asarray(self.spatial_transform(stacked))

        out = {k: stacked[s] for k, s in layout.items()}
        if self.intensity_transform is not None and not self.input_suffixes:
            out["image"] = np.asarray(self.intensity_transform(out["image"]))

        return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32) for k, v in out.items()}


_COMPANION_RE = re.compile(r"_(mask|vessel|vesselness|axis|artery)(_[A-Za-z0-9]+)*$")   # also versioned: _vesselness_v2


def is_companion_file(path, extra_suffixes=()):
    """True for '<stem>_mask.npy', '<stem>_vessel.npy', '<stem>_vesselness.npy', '<stem>_vesselness_v2.npy',
    '<stem>_axis.npy', ... and for any '<stem><suffix>.npy' with a suffix in extra_suffixes.

    Strips '.npy' or '.nii.gz' before matching -- without stripping '.gz'
    too, '<stem>_mask.nii.gz' would never match (the regex anchors on
    end-of-string with '$', and '.nii.gz' would still be trailing). This
    only mattered once finetune.py started reusing this function for its
    own build_records(), which (unlike train_ae.py's own patch_dir) also
    supports .nii.gz patches.
    """
    base = os.path.basename(path)
    if base.endswith(".npy"):
        stem = base[:-len(".npy")]
    elif base.endswith(".nii.gz"):
        stem = base[:-len(".nii.gz")]
    else:
        stem = base
    return bool(_COMPANION_RE.search(stem)) or any(stem.endswith(x) for x in extra_suffixes if x)


def split_files(patch_dir, val_split, seed, val_prefix=None, exclude_prefix=None, extra_companion_suffixes=()):
    # Exclude '_mask.npy' companion files (extract_bo_original_dataset.py
    # saves image and mask patches side by side in the same directory) --
    # only the image patches themselves should end up in this list.
    files = sorted(
        f for f in glob.glob(os.path.join(patch_dir, "*.npy"))
        if not is_companion_file(f, extra_companion_suffixes)   # _mask / _vessel / _vesselness[_v2] / _axis ...
    )
    if len(files) == 0:
        raise RuntimeError(f"No .npy patches found in {patch_dir}")

    # Optional split by file-name prefix (e.g. BO's official Tr<ID> / Ts<ID>).
    if exclude_prefix:
        prefixes = tuple(exclude_prefix)
        n_before = len(files)
        files = [f for f in files if not os.path.basename(f).startswith(prefixes)]
        print(f"[split] --exclude_prefix {list(prefixes)}: excluded {n_before - len(files)} files "
              f"(not used for train or val)")
        if len(files) == 0:
            raise RuntimeError(f"--exclude_prefix {list(prefixes)} removed every patch in {patch_dir}")

    if val_prefix:
        prefixes = tuple(val_prefix)
        val_files = [f for f in files if os.path.basename(f).startswith(prefixes)]
        train_files = [f for f in files if not os.path.basename(f).startswith(prefixes)]
        if len(val_files) == 0 or len(train_files) == 0:
            raise RuntimeError(
                f"--val_prefix {list(prefixes)} gave {len(val_files)} val / {len(train_files)} train "
                f"files -- check the prefix against the actual file names, e.g. "
                f"{[os.path.basename(f) for f in files[:3]]}")
        if val_split > 0:
            print(f"[WARN] --val_split {val_split} is ignored because --val_prefix was given.")
        print(f"[split] by prefix {list(prefixes)}: {len(train_files)} train, {len(val_files)} val")
        return train_files, val_files

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(files))
    n_val = int(round(len(files) * val_split))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_files = [files[i] for i in train_idx]
    val_files = [files[i] for i in val_idx]
    return train_files, val_files


def filter_degenerate_files(files, norm_hu_min, norm_hu_max, hu_threshold, max_fraction,
                             output_dir=None, split_name="train"):
    """Exclude patches whose post-clip content is mostly background/air.
    Clips each patch to [norm_hu_min, norm_hu_max] (the SAME window used for
    actual model input, so this reflects what the model will actually see,
    not raw pre-clip stats), then computes the fraction of voxels
    <= hu_threshold. Drops any patch above max_fraction.
    """
    kept, dropped = [], []
    for f in files:
        arr = np.load(f).astype(np.float32)
        clipped = np.clip(arr, norm_hu_min, norm_hu_max)
        frac_background = float((clipped <= hu_threshold).mean())
        if frac_background > max_fraction:
            dropped.append((f, frac_background))
        else:
            kept.append(f)

    print(f"[filter_degenerate] {split_name}: dropped {len(dropped)} / {len(files)} patches "
          f"(>{100*max_fraction:.0f}% of voxels <= {hu_threshold} HU post-clip)")

    if output_dir is not None and len(dropped) > 0:
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, f"dropped_{split_name}_patches.csv")
        pd.DataFrame(dropped, columns=["filepath", "background_fraction"]).to_csv(report_path, index=False)
        print(f"[filter_degenerate] dropped-patch list saved to {report_path}")

    return kept


def _worker_init_fn(worker_id):
    """Reseed each DataLoader worker's MONAI Randomizable transforms every epoch.

    BUG FIX: MONAI Randomizable transforms (RandFlip, RandAffine, RandGaussianNoise,
    RandAdjustContrast, RandGaussianSmooth -- built ONCE in build_spatial_transforms/
    build_intensity_transforms, in the main process) each hold a private numpy
    RandomState seeded once at construction. With --num_workers > 0, PyTorch re-forks
    worker processes from that SAME unadvanced parent-process copy of the transforms
    at the start of every epoch, so without an explicit reseed here, every worker
    replays the IDENTICAL augmentation decision sequence every single epoch -- only
    which physical patch lands in which sequence slot changes epoch to epoch, via the
    (correctly reseeded) shuffle sampler. Confirmed via live reproduction: a
    standalone RandFlip(prob=0.5) inside a DataLoader(num_workers=2) produced the
    bit-for-bit identical flip pattern across 3 consecutive epochs; the same setup
    with num_workers=0 (no forking, transforms advance naturally in the main process)
    varied genuinely every epoch. This means every AE pretraining run in this
    project so far (dense and sparse alike, whenever num_workers>0 -- the default) has
    trained on far less augmentation diversity than --augmentations intended.

    torch.initial_seed() is already unique per worker AND per epoch (PyTorch draws a
    fresh base_seed from the DataLoader's own generator every time __iter__() is
    called, i.e. every epoch, and derives each worker's seed from it) -- deriving the
    reseed from it, rather than a fixed value, is what actually restores genuine
    epoch-to-epoch and worker-to-worker variation instead of just moving the freeze to
    a different fixed pattern.
    """
    worker_info = torch.utils.data.get_worker_info()
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
    dataset = worker_info.dataset
    for attr in ("spatial_transform", "intensity_transform"):
        tf = getattr(dataset, attr, None)
        if tf is not None and hasattr(tf, "set_random_state"):
            tf.set_random_state(seed=seed)


def build_dataloaders(args):
    train_files, val_files = split_files(
        args.patch_dir, args.val_split, args.seed,
        val_prefix=args.val_prefix, exclude_prefix=args.exclude_prefix,
        extra_companion_suffixes=(args.vessel_suffix,),
    )
    print(f"Dataset: {len(train_files)} train patches, {len(val_files)} val patches")

    if args.filter_degenerate:
        train_files = filter_degenerate_files(
            train_files, args.norm_hu_min, args.norm_hu_max,
            args.degenerate_hu_threshold, args.degenerate_max_fraction,
            output_dir=args.output_dir, split_name="train",
        )
        if len(val_files) > 0:
            val_files = filter_degenerate_files(
                val_files, args.norm_hu_min, args.norm_hu_max,
                args.degenerate_hu_threshold, args.degenerate_max_fraction,
                output_dir=args.output_dir, split_name="val",
            )
        print(f"After filtering: {len(train_files)} train patches, {len(val_files)} val patches")

    # Checked AFTER filtering (against the final file lists actually used),
    # and fails loudly rather than falling back silently -- see
    # validate_companions_available's docstring for why.
    input_suffixes = tuple(getattr(args, "input_suffixes", ()) or ())
    needed = []
    if need_ia_file(args):
        needed.append("_mask")
    if need_vessel_file(args):
        needed.append(args.vessel_suffix)
    if need_axis_file(args):
        needed.append("_axis")
    for suffix in input_suffixes:      # --input_source mask/vessel/mask_vessel: these ARE the model input
        if suffix not in needed:
            needed.append(suffix)
    if needed:
        validate_companions_available(train_files, needed, split_name="train")
        if len(val_files) > 0:
            validate_companions_available(val_files, needed, split_name="val")

    train_spatial_tf = build_spatial_transforms(
        args.augmentations, translate_vox=args.translate_vox, rotate_vectors=need_axis_file(args),
    )
    train_intensity_tf = build_intensity_transforms(args.augmentations, noise_std=args.noise_std)

    head_kwargs = dict(
        load_ia="ia" in args.aux_heads, load_vessel="vessel" in args.aux_heads,
        load_axis="axis" in args.aux_heads,
    )

    train_ds = IAPatchDataset(
        train_files,
        spatial_transform=train_spatial_tf, intensity_transform=train_intensity_tf,
        normalize=args.normalize, norm_hu_min=args.norm_hu_min, norm_hu_max=args.norm_hu_max,
        spatial_weight=args.spatial_weight, spatial_weight_source=args.spatial_weight_source,
        spatial_sigma_frac=args.spatial_sigma_frac, spatial_floor=args.spatial_floor,
        mask_blur_sigma_vox=args.mask_blur_sigma_vox, vessel_suffix=args.vessel_suffix,
        input_suffixes=input_suffixes, **head_kwargs,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=True,
        worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
    )

    val_loader = None
    if len(val_files) > 0:
        # No augmentation for validation, but SAME normalization (and the
        # same static, un-augmented weight source/settings) as train.
        val_ds = IAPatchDataset(
            val_files,
            spatial_transform=None, intensity_transform=None,
            normalize=args.normalize, norm_hu_min=args.norm_hu_min, norm_hu_max=args.norm_hu_max,
            spatial_weight=args.spatial_weight, spatial_weight_source=args.spatial_weight_source,
            spatial_sigma_frac=args.spatial_sigma_frac, spatial_floor=args.spatial_floor,
            mask_blur_sigma_vox=args.mask_blur_sigma_vox, vessel_suffix=args.vessel_suffix,
            input_suffixes=input_suffixes, **head_kwargs,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, drop_last=False, pin_memory=True,
            worker_init_fn=_worker_init_fn if args.num_workers > 0 else None,
        )

    return train_loader, val_loader


# --------------------------------------------------------------------------
# Weighting schemes for the reconstruction loss
# --------------------------------------------------------------------------
# NOTE: the spatial weight map is now built per-sample inside IAPatchDataset
# (see make_spatial_weight_np above) so it can be carried through spatial
# augmentation jointly with the patch. This module-level function only
# handles the intensity-aware component, which operates on live batch data
# and therefore doesn't have the same alignment problem.



def make_intensity_weight(target, floor=0.3, val_min=0.0, val_max=1.0):
    """Per-voxel weight from intensity, shape matches target (B,1,D,H,W).
    Brighter (more contrast-enhanced / vascular) voxels get more weight.
    val_min/val_max should match whatever scale `target` is actually in
    (i.e. post-normalization values if --normalize hu_window is active)."""
    norm = (target - val_min) / max(val_max - val_min, 1e-6)
    norm = norm.clamp(0.0, 1.0)
    return floor + (1.0 - floor) * norm


def weighted_recon_loss(recon, target, weight, loss_type="l1"):
    """weight: broadcastable to (B, 1, D, H, W). Normalized per-sample so the
    loss scale stays comparable whether or not weighting is enabled."""
    if loss_type == "l1":
        elementwise = torch.abs(recon - target)
    else:
        elementwise = (recon - target) ** 2

    weighted = elementwise * weight
    weight_expanded = weight.expand_as(elementwise)
    per_sample_num = weighted.flatten(1).sum(dim=1)
    per_sample_den = weight_expanded.flatten(1).sum(dim=1).clamp_min(1e-8)
    return (per_sample_num / per_sample_den).mean()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def build_model(args):
    channels = tuple(int(c) for c in args.channels.split(","))
    # Decoder output channels: recon (+ IA + vessel + 3 axis, whichever heads
    # are enabled). Only the LAST decoder layer depends on this; the encoder
    # (and therefore anything you transfer downstream) is unaffected.
    _, n_out_channels = head_slices(args)

    # MONAI's AutoEncoder has no separate narrow-bottleneck / projection
    # layer: its "latent" is just the raw output of the last --channels stage
    # (e.g. 64 channels for the default 32,64,64).
    strides = tuple(int(s) for s in args.strides.split(","))
    if len(strides) != len(channels):
        raise ValueError(
            f"--strides must have one entry per --channels stage "
            f"({len(channels)} expected, got {len(strides)})"
        )
    # MONAI's AutoEncoder ends in convT(-> out_channels) + InstanceNorm +
    # PReLU + a residual unit, i.e. its very last stage runs at
    # `out_channels` width. That's harmless for a single CTA reconstruction
    # channel (the original setup, kept bit-for-bit when no aux heads are
    # requested), but with several head channels it would squeeze every head
    # through a tiny, instance-normalised few-channel feature map. So when
    # aux heads are on -- or when the reconstruction itself is a set of
    # mask/vessel logits (--input_source != image) -- the AutoEncoder decodes
    # to a full-width feature map (channels[0]) and a 1x1x1 conv 'heads'
    # layer, appended to model.decode, produces the final output channels.
    # (encode.* / intermediate.* parameter names are unaffected.)
    multi_head = n_out_channels > 1 or getattr(args, "input_source", "image") != "image"
    model = AutoEncoder(
        spatial_dims=3,
        in_channels=getattr(args, "in_channels", 1),
        out_channels=channels[0] if multi_head else 1,
        channels=channels,
        strides=strides,
        num_res_units=args.num_res_blocks,
    )
    if multi_head:
        model.decode.add_module("heads", nn.Conv3d(channels[0], n_out_channels, kernel_size=1))
    return model


def load_init_weights(model, path, device="cpu"):
    """Partially load a state_dict (e.g. the RSNA-pretrained AE) into `model`,
    skipping tensors that are missing or whose shape differs -- in practice
    the final decoder layer when extra output heads were added. Reports
    exactly what was loaded/skipped so a silent mismatch (e.g. wrong
    --channels, which would skip almost everything) is impossible to miss."""
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped_shape = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
    skipped_unknown = [k for k in state if k not in own]
    model.load_state_dict(ok, strict=False)
    print(f"[init_from] {path}: loaded {len(ok)}/{len(own)} tensors "
          f"(shape mismatch: {len(skipped_shape)}, not in model: {len(skipped_unknown)})")
    if skipped_shape:
        print(f"[init_from]   shape-mismatch (kept randomly initialised): {skipped_shape}")
    if len(ok) < 0.5 * len(own):
        print("[WARN] [init_from] fewer than half of the model's tensors were loaded -- "
              "check that --channels / --strides / --model_type match the checkpoint.")


def infer_latent_shape(model, args, patch_shape):
    """Run a dummy forward pass through just the encoder to report the
    latent's actual spatial shape -- useful for sanity-checking --topk_k
    against the true (possibly large) flattened latent size."""
    dummy = torch.zeros((1, getattr(args, "in_channels", 1), *patch_shape), device=args.device)
    with torch.no_grad():
        latent = model.intermediate(model.encode(dummy))
    return tuple(latent.shape[1:])  # drop batch dim -> (C', D', H', W')


def apply_topk_sparsity(z, k, activity_accumulator=None):
    """Zero out everything except the top-k activations (by magnitude) in
    the FLATTENED latent, independently per sample. Keeps original signed
    values for the selected units (the decoder needs real values, not just
    a mask). Gradients flow normally through the selected units; unselected
    units get zero gradient for this step (standard hard-sparsity masking).

    activity_accumulator: optional 1D float tensor, length == the flattened
    per-sample latent size (total_latent_size). When given, this call adds
    (in place, no-grad) how many samples in THIS batch selected each flat
    position into their top-k. Accumulated across a whole epoch by the
    caller (run_epoch), a position that ends the epoch still at count 0 was
    never selected for any sample all epoch -- a "dead" unit, which
    received zero gradient the entire epoch and is a known failure mode of
    top-k sparse autoencoders (see --track_topk_activity). Purely a
    diagnostic side effect -- never affects the returned tensor or any
    gradient.
    """
    b = z.shape[0]
    flat = z.reshape(b, -1)
    k = min(k, flat.shape[1])
    _, topk_idx = flat.abs().topk(k, dim=1)
    mask = torch.zeros_like(flat)
    mask.scatter_(1, topk_idx, 1.0)
    if activity_accumulator is not None:
        with torch.no_grad():
            activity_accumulator += mask.sum(dim=0)
    return (flat * mask).reshape(z.shape)


def forward_model(model, patch, args, activity_accumulator=None):
    """Forward pass, returning (decoder_output, sparsity_loss).
    decoder_output has head_slices(args)'s channels -- the first
    n_recon_channels(args) are the reconstruction (the CTA image, or the
    mask/vessel logits for --input_source != image); any auxiliary heads
    follow (use head_slices to separate them).
    sparsity_loss is the L1 penalty (0 unless --sparsity l1); top-k sparsity
    is architectural (applied to the latent itself) and contributes no
    separate loss term.

    activity_accumulator: passed straight through to apply_topk_sparsity
    (see its docstring) -- None (the default) unless the caller is tracking
    top-k dead-unit activity for this epoch. No-op for --sparsity != topk.
    """
    device = patch.device

    # Confirmed from MONAI source: forward() is just
    # x = self.encode(x); x = self.intermediate(x); x = self.decode(x)
    # -- encode/intermediate/decode are submodules, not separate methods.
    z = model.intermediate(model.encode(patch))

    if args.sparsity == "topk":
        z = apply_topk_sparsity(z, args.topk_k, activity_accumulator=activity_accumulator)

    recon = model.decode(z)

    sparsity_loss = torch.tensor(0.0, device=device)
    if args.sparsity == "l1":
        sparsity_loss = z.abs().mean()

    return recon, sparsity_loss


# --------------------------------------------------------------------------
# Auxiliary-head losses / metrics
# --------------------------------------------------------------------------

def soft_dice_loss(logits, target, eps=1.0):
    """1 - soft Dice, computed per sample and averaged. `target` may be soft
    (values in [0,1]). eps smooths samples whose target is (nearly) empty."""
    p = torch.sigmoid(logits.float())
    t = target.float()
    dims = tuple(range(1, p.dim()))
    inter = (p * t).sum(dims)
    denom = p.sum(dims) + t.sum(dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def seg_loss(logits, target):
    """Dice + BCE. Dice handles the heavy foreground/background imbalance (an
    aneurysm is a tiny fraction of the patch); BCE gives smooth per-voxel
    gradients and accepts soft targets (needed for soft vesselness)."""
    return soft_dice_loss(logits, target) + F.binary_cross_entropy_with_logits(logits.float(), target.float())


@torch.no_grad()
def hard_dice(logits, target, thr=0.5, eps=1e-6):
    """Hard-thresholded Dice (pred = sigmoid>0.5, target = target>thr),
    averaged over samples. Monitoring metric only (not a loss)."""
    pred = (logits.float() > 0).float()
    t = (target.float() > thr).float()
    dims = tuple(range(1, pred.dim()))
    inter = (pred * t).sum(dims)
    return ((2.0 * inter + eps) / (pred.sum(dims) + t.sum(dims) + eps)).mean()


def axis_loss_and_cos2(pred_u, t6, eps=1e-6):
    """Sign-invariant vessel-axis loss.

    pred_u: (B,3,D,H,W) unconstrained network output, normalised here to a
            unit vector u.
    t6:     (B,6,D,H,W) vesselness-weighted target tensor T = s * v v^T (xx,
            yy, zz, xy, xz, yz), so trace(T) = s = vesselness.
    Per voxel  u^T T u = s * cos^2(angle between u and the true axis), and
    trace(T) - u^T T u = s * (1 - cos^2). Non-vessel voxels (s ~ 0) therefore
    contribute nothing, and u and -u are equivalent. Returns
    (loss, weighted-mean cos^2) -- the latter is a monitoring metric in [0,1]
    (1 = perfectly aligned axes on average over vessel voxels)."""
    u = pred_u.float()
    u = u / torch.sqrt((u ** 2).sum(dim=1, keepdim=True) + 1e-8)
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    txx, tyy, tzz, txy, txz, tyz = t6.float().unbind(dim=1)
    quad = ux * ux * txx + uy * uy * tyy + uz * uz * tzz + 2.0 * (ux * uy * txy + ux * uz * txz + uy * uz * tyz)
    trace = txx + tyy + tzz
    denom = trace.sum() + eps
    loss = (trace - quad).sum() / denom
    cos2 = quad.sum().detach() / denom
    return loss, cos2


# --------------------------------------------------------------------------
# Train / eval loops
# --------------------------------------------------------------------------

METRIC_KEYS = ["recon", "structure", "sparsity", "ia", "vessel", "axis",
               "ia_dice", "vessel_dice", "axis_cos2", "recon_dice", "total"]


def mask_recon_loss_and_dice(recon_logits, target, args):
    """Reconstruction loss for --input_source mask/vessel/mask_vessel.

    recon_logits, target: (B, n_in, D, H, W); channel i corresponds to
    args.input_suffixes[i]. Per channel: Dice + BCE (seg_loss -- plain L1/MSE
    on a sparse binary mask would collapse toward all-background), averaged
    over channels; plus the mean hard Dice as a monitoring metric. A vessel
    channel honours --vessel_target / --vessel_threshold exactly like the
    vessel aux head does (soft values by default); an IA-mask channel is
    binary and thresholded at 0.5."""
    losses, dices = [], []
    for i, suffix in enumerate(args.input_suffixes):
        logits_i = recon_logits[:, i:i + 1]
        t_i = target[:, i:i + 1]
        if suffix == "_mask":
            loss_target, thr = t_i, 0.5
        else:
            thr = args.vessel_threshold
            loss_target = (t_i > thr).float() if args.vessel_target == "binary" else t_i
        losses.append(seg_loss(logits_i, loss_target))
        dices.append(hard_dice(logits_i, t_i, thr=thr))
    return torch.stack(losses).mean(), torch.stack(dices).mean()


def forward_and_loss(model, batch, args, ssim_loss_fn, slices=None,
                      activity_accumulator=None):
    """Run one batch through the model and compute the full multi-task loss.

    Pulled out of run_epoch() so the forward/loss computation lives in one
    place. Pure extraction -- no behavior change.

    Must be called inside the caller's `torch.set_grad_enabled(...)` and
    `torch.autocast(...)` context managers, matching what run_epoch did
    inline previously. Returns (total_loss, metrics) where metrics is a
    dict of detached-scalar-able tensors keyed by everything in
    METRIC_KEYS except "n" (i.e. still tensors, not yet .item()'d, so the
    caller can accumulate with float(val.item()) * batch_size exactly as
    run_epoch does).

    activity_accumulator: optional, forwarded to forward_model/
    apply_topk_sparsity for top-k dead-unit tracking (see run_epoch). None
    by default.

    --input_source image (default): recon target = the CTA patch, weighted
    L1/MSE (+ optional SSIM), unchanged. --input_source mask/vessel/
    mask_vessel: recon target = the input channel(s), Dice+BCE on logits
    (mask_recon_loss_and_dice); the spatial/intensity weights, --recon_loss
    and the SSIM term do not apply.
    """
    if slices is None:
        slices, _ = head_slices(args)

    patch = batch["image"].to(args.device, non_blocking=True)
    spatial_weight = batch["weight"].to(args.device, non_blocking=True)

    out, sparsity_loss = forward_model(model, patch, args,
                                        activity_accumulator=activity_accumulator)
    recon = out[:, slices["recon"]]

    structure_loss = torch.tensor(0.0, device=args.device)
    recon_dice = torch.tensor(0.0, device=args.device)

    if getattr(args, "input_source", "image") == "image":
        # spatial_weight is already per-sample (all-ones if --spatial_weight is
        # disabled), carried through any spatial augmentation jointly with the
        # patch -- see IAPatchDataset.
        weight = spatial_weight
        if args.intensity_weight:
            weight = weight * make_intensity_weight(
                patch, floor=args.intensity_floor,
                val_min=args.intensity_val_min, val_max=args.intensity_val_max,
            )

        recon_loss = weighted_recon_loss(recon, patch, weight, loss_type=args.recon_loss)

        if args.structure_weight > 0.0:
            structure_loss = ssim_loss_fn(recon, patch)
    else:
        recon_loss, recon_dice = mask_recon_loss_and_dice(recon, patch, args)

    total_loss = (
        args.recon_weight * (recon_loss + args.structure_weight * structure_loss)
        + args.sparsity_weight * sparsity_loss
    )

    # ---- auxiliary heads (each independently optional) ----
    zero = torch.tensor(0.0, device=args.device)
    ia_loss = vessel_loss = axis_loss = zero
    ia_dice = vessel_dice = axis_cos2 = zero

    if "ia" in slices:
        ia_t = batch["ia"].to(args.device, non_blocking=True)
        ia_logits = out[:, slices["ia"]]
        ia_loss = seg_loss(ia_logits, ia_t)
        ia_dice = hard_dice(ia_logits, ia_t)
        total_loss = total_loss + args.ia_weight * ia_loss

    if "vessel" in slices:
        v_t = batch["vessel"].to(args.device, non_blocking=True)
        v_logits = out[:, slices["vessel"]]
        v_loss_target = (v_t > args.vessel_threshold).float() if args.vessel_target == "binary" else v_t
        vessel_loss = seg_loss(v_logits, v_loss_target)
        vessel_dice = hard_dice(v_logits, v_t, thr=args.vessel_threshold)
        total_loss = total_loss + args.vessel_weight * vessel_loss

    if "axis" in slices:
        a_t = batch["axis"].to(args.device, non_blocking=True)
        axis_loss, axis_cos2 = axis_loss_and_cos2(out[:, slices["axis"]], a_t)
        total_loss = total_loss + args.axis_weight * axis_loss

    metrics = {
        "recon": recon_loss, "structure": structure_loss,
        "sparsity": sparsity_loss, "ia": ia_loss, "vessel": vessel_loss,
        "axis": axis_loss, "ia_dice": ia_dice, "vessel_dice": vessel_dice,
        "axis_cos2": axis_cos2, "recon_dice": recon_dice, "total": total_loss,
    }
    return total_loss, metrics


def run_epoch(model, loader, args, ssim_loss_fn, optimizer=None,
              total_latent_size=None, track_activity=False):
    """Returns (metrics, dead_frac). metrics is the usual per-sample-averaged
    dict. dead_frac is the fraction of the flattened latent NEVER selected
    into any sample's top-k this epoch (see apply_topk_sparsity's
    docstring) -- None unless track_activity=True AND args.sparsity ==
    "topk" (a no-op, not an error, for any other --sparsity so callers
    don't need to guard the call themselves). track_activity=True requires
    total_latent_size (from infer_latent_shape() in main()) to size the
    accumulator."""
    is_train = optimizer is not None
    model.train(is_train)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp_dtype]
    autocast_enabled = amp_dtype is not None and args.device.startswith("cuda")

    slices, _ = head_slices(args)
    totals = {k: 0.0 for k in METRIC_KEYS}
    totals["n"] = 0

    activity_accumulator = None
    if track_activity and args.sparsity == "topk":
        if total_latent_size is None:
            raise ValueError("run_epoch(track_activity=True) requires total_latent_size "
                              "(pass the value infer_latent_shape() computed in main()).")
        activity_accumulator = torch.zeros(total_latent_size, device=args.device)

    for batch in loader:
        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=autocast_enabled):
                total_loss, metrics = forward_and_loss(
                    model, batch, args, ssim_loss_fn, slices=slices,
                    activity_accumulator=activity_accumulator,
                )

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                optimizer.step()

        bs = batch["image"].shape[0]
        for key, val in metrics.items():
            totals[key] += float(val.item()) * bs
        totals["n"] += bs

    n = max(totals["n"], 1)
    result = {k: v / n for k, v in totals.items() if k != "n"}

    dead_frac = None
    if activity_accumulator is not None:
        dead_frac = float((activity_accumulator == 0).float().mean().item())

    return result, dead_frac


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, val_loader = build_dataloaders(args)

    # Infer patch voxel shape from one sample (just for logging)
    sample = train_loader.dataset[0]
    patch_shape = tuple(sample["image"].shape[-3:])  # (D, H, W)
    print(f"Patch voxel shape: {patch_shape}")

    slices, n_out = head_slices(args)
    print(f"Decoder output channels: {n_out}  "
          f"({', '.join(f'{k}={s.start}:{s.stop}' for k, s in slices.items())})")

    model = build_model(args).to(args.device)
    if args.init_from:
        load_init_weights(model, args.init_from, device=args.device)

    # Always printed (not just when --sparsity topk): the actual constructed
    # latent shape is what --topk_k has to be chosen against.
    latent_shape = infer_latent_shape(model, args, patch_shape)
    total_latent_size = int(np.prod(latent_shape))
    print(f"Latent shape: {latent_shape}  (total {total_latent_size} units)")

    if args.sparsity == "topk":
        print(f"-- keeping top {args.topk_k} ({100*args.topk_k/total_latent_size:.2f}% active)")
        if args.topk_k >= total_latent_size:
            print(f"[WARN] --topk_k ({args.topk_k}) >= total latent size ({total_latent_size}) "
                  f"-- top-k sparsity will have no effect (nothing gets zeroed out).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ssim_loss_fn = None
    if args.structure_weight > 0.0:
        ssim_loss_fn = SSIMLoss(spatial_dims=3, data_range=args.ssim_data_range)

    history = []
    best_val = float("inf")
    epochs_since_improvement = 0
    track_activity = args.track_topk_activity and args.sparsity == "topk"

    for epoch in range(args.epochs):
        train_metrics, train_dead_frac = run_epoch(
            model, train_loader, args, ssim_loss_fn,
            optimizer=optimizer,
            total_latent_size=total_latent_size, track_activity=track_activity,
        )

        val_metrics, val_dead_frac = None, None
        if val_loader is not None:
            val_metrics, val_dead_frac = run_epoch(
                model, val_loader, args, ssim_loss_fn,
                optimizer=None,
                total_latent_size=total_latent_size, track_activity=track_activity,
            )

        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        if train_dead_frac is not None:
            row["train_dead_frac"] = train_dead_frac
        if val_metrics is not None:
            row.update({f"val_{k}": v for k, v in val_metrics.items()})
            if val_dead_frac is not None:
                row["val_dead_frac"] = val_dead_frac
        history.append(row)

        mask_input = args.input_source != "image"
        recon_bit = (f"recon {train_metrics['recon']:.4f}, recon_dice {train_metrics['recon_dice']:.3f}"
                     if mask_input else
                     f"recon {train_metrics['recon']:.4f}, struct {train_metrics['structure']:.4f}")
        msg = (f"epoch {epoch:4d} | train total {train_metrics['total']:.4f} "
               f"({recon_bit}, sparsity {train_metrics['sparsity']:.4f})")
        if val_metrics is not None:
            msg += f" | val total {val_metrics['total']:.4f} (recon {val_metrics['recon']:.4f}"
            if mask_input:
                msg += f", recon_dice {val_metrics['recon_dice']:.3f}"
            msg += ")"
        print(msg)

        # Dead-unit tracking (--sparsity topk, --track_topk_activity default on): a nonzero
        # and/or still-rising dead_frac means part of the latent's top-k budget is going
        # completely unused (those units get zero gradient all epoch) -- worth watching
        # trend across epochs, not just the current value. Train's is the one that actually
        # matters for what gets learned; val's is reported too since it's nearly free and
        # a large train/val gap here would itself be informative.
        if train_dead_frac is not None:
            dead_msg = f"           top-k activity: train_dead_frac {train_dead_frac:.3f}"
            if val_dead_frac is not None:
                dead_msg += f" | val_dead_frac {val_dead_frac:.3f}"
            print(dead_msg)

        # Per-head line, only for enabled heads (losses + Dice / axis cos^2).
        aux_bits = []
        for name, metric in (("ia", "ia_dice"), ("vessel", "vessel_dice"), ("axis", "axis_cos2")):
            if name in args.aux_heads:
                bit = f"{name}: loss {train_metrics[name]:.4f} {metric.split('_')[1]} {train_metrics[metric]:.3f}"
                if val_metrics is not None:
                    bit += f" | val loss {val_metrics[name]:.4f} {metric.split('_')[1]} {val_metrics[metric]:.3f}"
                aux_bits.append(bit)
        if aux_bits:
            print("           " + "   ||   ".join(aux_bits))

        # Checkpointing
        monitor_loss = val_metrics["total"] if val_metrics is not None else train_metrics["total"]
        if monitor_loss < best_val:
            best_val = monitor_loss
            epochs_since_improvement = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
        else:
            epochs_since_improvement += 1

        if (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(),
                        os.path.join(args.output_dir, f"model_epoch{epoch+1}.pt"))

        torch.save(model.state_dict(), os.path.join(args.output_dir, "last_model.pt"))
        pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "history.csv"), index=False)

        if args.early_stopping_patience > 0 and epochs_since_improvement >= args.early_stopping_patience:
            print(f"Early stopping: no improvement in monitored loss for "
                  f"{epochs_since_improvement} epochs (--early_stopping_patience "
                  f"{args.early_stopping_patience}). Stopping at epoch {epoch}.")
            break

    print(f"Training complete. Best monitored loss: {best_val:.4f}")
    print(f"Checkpoints and history.csv saved to {args.output_dir}")


if __name__ == "__main__":
    main()