"""
Fine-tune a pretrained AE encoder (trained by train_ae.py) for a
downstream prediction task on a SEPARATE dataset of CTA .nii.gz volumes with
a target value in a CSV (e.g. aneurysm diameter, or any other numeric/
categorical column -- --target_column is configurable, not hardcoded).

What this reuses vs. what's new:
  - Model architecture is rebuilt via train_ae.build_model() from the
    pretrained run's config.json, and weights are loaded from its
    checkpoint -- guarantees the encoder here is bit-for-bit the same
    architecture that was actually trained, no risk of drift.
  - Intensity normalization (--normalize/--norm_hu_min/--norm_hu_max) is
    read from that SAME config.json, not re-specified -- this is important:
    the encoder learned a specific input distribution, and re-guessing the
    normalization window here would silently degrade transfer.
  - If the pretrained run used top-k sparsity (--sparsity topk in
    train_ae.py), that SAME masking is reapplied here during fine-tuning
    by default -- see --reapply_topk_sparsity. This matters especially for
    later explainability work: if the downstream head is trained on the
    FULL unmasked latent, any feature-attribution/interpretability analysis
    done on it would be explaining a representation the encoder was never
    actually optimized to produce as a final output -- the top-k mask is
    part of what makes the trained sparse units meaningful (each active
    unit competed to be selected), and skipping it here would let the head
    lean on units that only ever saw sparse, inconsistent gradient signal
    during pretraining.
  - A new prediction head sits on top of the encoder's latent output --
    --pool_type controls how the latent is aggregated first (avg/
    masked_avg/dual -- masked_avg/dual use a real segmentation mask, when
    one exists, to weight pooling toward the region of interest), and
    --head_type controls the head itself (mlp,
    the default Linear->ReLU->Dropout->Linear, or linear, a single
    layer with no hidden nonlinearity -- see --head_type's help for why
    you might want either). Supports staged fine-tuning (train the head
    with the encoder frozen first, then unfreeze for end-to-end fine-tuning
    at a smaller encoder LR) -- generally more stable than fine-tuning
    everything from a randomly-initialized head from step 0.
  - --mask_injection is a SEPARATE, independent mechanism from --pool_type
    above -- instead of (or alongside) using a mask at the pooling stage,
    it can be concatenated as a second input channel straight into the
    encoder ('concat', needs --in_channels 2 -- only --model_type scratch
    can build this shape) or substituted entirely for the real patch
    ('mask_only', a sanity-check ablation). See --mask_injection's help
    for the full reasoning and how it interacts with --pool_type.
  - --model_type finetuned warm-starts the encoder from a PREVIOUS
    finetune.py run's checkpoint (not train_ae.py's) -- the old run's
    prediction head is discarded and a fresh one built for the new task.
    Useful for sequential task transfer (e.g. an encoder fine-tuned on
    volume, then warm-started again for a related target).
  - --target_columns (plural) switches to MULTI-target regression: several
    targets predicted at once from one shared encoder+pooling pass, each
    with its own small per-target head (see MultiTargetHead), so you can
    directly compare which targets are learnable and, with --head_type
    linear, read off per-target channel weights for interpretability.
    --target_column (singular) is unaffected and still used whenever
    --target_columns isn't passed.

Downstream data format assumption (please verify against your actual data):
  --data_dir contains .nii.gz files, one per sample, already cropped/
  resampled the same way as the pretraining patches (i.e. this script does
  NOT re-locate an aneurysm coordinate within a full brain scan -- that's
  extract_ia_patches.py's job). If your downstream .nii.gz files vary in
  voxel shape or spacing from the pretraining patches, this script will
  resample (--target_spacing_mm, optional) and center-crop/pad
  (--patch_size_vox) to match what the encoder expects -- but it does NOT
  re-center on anatomy, so make sure your downstream crops are already
  reasonably centered before relying on this.

Usage:
    python finetune_downstream.py \
        --run_dir runs/ae_v1 \
        --data_dir downstream_data/patches \
        --labels_csv downstream_data/labels.csv \
        --id_column SeriesInstanceUID --target_column diameter_mm \
        --task regression \
        --output_dir runs/finetune_diameter_v1 \
        --finetune_mode staged --freeze_epochs 10 \
        --epochs 100 --batch_size 16

    # Multi-target regression (compare several targets against each other,
    # with per-target linear readouts for interpretability):
    python finetune_downstream.py \
        --run_dir runs/ae_v1 \
        --data_dir downstream_data/patches \
        --labels_csv downstream_data/labels.csv \
        --id_column SeriesInstanceUID \
        --target_columns "Aneurysm volume (V)" UndulationIndex theta_1 \
        --task regression --head_type linear \
        --log_transform_target "Aneurysm volume (V)" \
        --output_dir runs/finetune_multitarget_v1 \
        --finetune_mode staged --freeze_epochs 10 \
        --epochs 100 --batch_size 16
    # (--log_transform_target here only log1p's volume -- UndulationIndex/
    # theta_1 stay raw. Pass --log_transform_target with NO names after it
    # to log-transform every target in --target_columns instead; omit the
    # flag entirely for none of them.)

    # CT-FM (third-party foundation model, project-lighter/ct_fm_feature_extractor):
    python finetune_downstream.py \
        --model_type ctfm \
        --data_dir downstream_data/patches \
        --labels_csv downstream_data/labels.csv \
        --id_column id --target_column volume_mm3 \
        --task regression --log_transform_target \
        --input_norm hu \
        --finetune_mode staged --freeze_epochs 10 \
        --output_dir runs/ctfm_volume_v1

*** CT-FM (--model_type ctfm) CAVEATS -- READ BEFORE TRUSTING RESULTS ***
- Needs the lighter_zoo package (pip install lighter_zoo --break-system-packages)
  and network access on first run to download weights from HuggingFace Hub
  (cached locally afterward).
- --norm_hu_min/--norm_hu_max/--normalize are automatically overridden to
  CT-FM's own documented HU window (-1024 to 2048) -- the pretrained
  weights are calibrated to that exact convention, same reasoning as
  reading normalization from a train_ae.py pretrained run rather than
  re-guessing it. Still requires --input_norm hu to actually take effect.
- Patch size is NOT officially established for this model -- there is an
  open, unanswered question on the model's own HuggingFace discussion page
  asking exactly this. Your existing patch size is architecturally valid
  (SegResNetDS downsamples by 16x total, so any size divisible by 16
  works), but whether it's the resolution CT-FM's features are actually
  good at is unverified -- worth comparing empirically against your
  existing pretrained/scratch encoders rather than assuming.
- CT-FM's own documented preprocessing includes an Orientation(axcodes=
  "SPL") reorientation step that this pipeline does NOT replicate. If
  CT-FM's pretraining assumed a consistent anatomical orientation, this
  could degrade transfer quality in a way that would be easy to miss.
  Not currently implemented -- worth deciding deliberately whether to
  pursue as a follow-up rather than assuming it's a non-issue.

Code layout: this file holds the run logic (build_run, run_epoch, main); the
building blocks live in ft_utils/ (keep that folder next to this file):
  ft_utils/cli.py         all command-line arguments
  ft_utils/preprocess.py  image I/O, HU window, resampling, crop/pad
  ft_utils/masks.py       mask channels + thresholds/union/dilation/sphere,
                          context-ablation regions, pre-flight checks
  ft_utils/data.py        records, labels, splits, DownstreamDataset, loaders
  ft_utils/model.py       encoders, heads, optimiser
  ft_utils/metrics.py     losses, metrics, per-case predictions CSV
Other scripts import the building blocks from ft_utils directly; only
build_run / run_epoch / set_seed are imported from this file.
"""

import json
import os
import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

# ft_utils/ and train_ae.py live next to this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ft_utils.cli import parse_args
from ft_utils.data import (
    aux_active,
    build_dataloaders,
    resolve_class_names,
    resolve_log_transform_mask,
    resolve_positive_class,
    target_names_for,
)
from ft_utils.masks import (
    context_ablation_active,
    context_mask_suffixes,
    context_mask_thresholds,
    effective_n_mask_channels,
)
from ft_utils.metrics import (
    classification_prob_metrics,
    get_loss_fn,
    regression_epoch_metrics,
    write_classification_predictions,
)
from ft_utils.model import (
    EncoderWithHead,
    MultiTargetHead,
    PredictionHead,
    _require_ae,
    build_arch_cfg,
    build_optimizer,
    count_batchnorm_layers,
    encoder_is_frozen,
    infer_latent_channels,
    load_encoder,
    resolve_weight_decays,
    set_encoder_trainable,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, args, loss_fn, optimizer=None, target_mean=0.0, target_std=1.0,
              train_target_abs_mean=1.0, train_target_abs_median=1.0, return_outputs=False):
    """return_outputs=True (classification) additionally returns the per-sample
    outputs {"probs": (N,K), "labels": (N,), "preds": (N,)} in LOADER ORDER, so
    the caller can write a per-case CSV (only meaningful for a non-shuffled,
    non-drop_last loader -- see write_classification_predictions)."""
    is_train = optimizer is not None
    model.train(is_train)
    # A FROZEN encoder must also stay in eval mode while the head trains:
    # requires_grad=False does not stop BatchNorm running statistics from being
    # updated in train mode. (No effect for the InstanceNorm AE; matters for any
    # encoder with BatchNorm, e.g. possibly CT-FM's SegResNet.)
    if is_train and encoder_is_frozen(model):
        model.encoder.eval()

    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))

    # Resolved once per run_epoch call (cheap -- just argparse-list
    # processing, not per-batch), not per epoch loop iteration: which
    # target(s), if any, get log1p applied. See resolve_log_transform_mask
    # for --log_transform_target's bare-flag-means-all/named-means-only-
    # those semantics. log_idx is the numpy column indices to log1p/expm1
    # for multi_target; log_mask[0] is the single bool for non-multi_target.
    if args.task == "regression":
        target_names = target_names_for(args)
        log_mask = resolve_log_transform_mask(args, target_names)
        log_idx = np.nonzero(log_mask)[0]

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp_dtype]
    autocast_enabled = amp_dtype is not None and args.device.startswith("cuda")

    # Multi-target standardization stats arrive as per-target numpy arrays
    # (shape (n_targets,)) rather than the scalars this function was
    # originally written for. Kept as plain numpy (target_mean/target_std,
    # untouched) for the destandardization step below, which broadcasts a
    # (n_targets,) array against a (N, n_targets) numpy predictions array
    # just fine -- but the LOSS-side standardization runs in torch, which
    # can't combine a torch tensor with a raw numpy array, so a separate
    # on-device torch copy (target_mean_t/target_std_t) is made once here.
    # Single-target keeps using the plain python floats directly (torch
    # already supports subtracting/dividing by a python float).
    if multi_target:
        target_mean_t = torch.as_tensor(target_mean, dtype=torch.float32, device=args.device)
        target_std_t = torch.as_tensor(target_std, dtype=torch.float32, device=args.device)
    else:
        target_mean_t, target_std_t = target_mean, target_std

    total_loss, n = 0.0, 0
    aux_sum, aux_n = 0.0, 0
    all_preds, all_targets, all_probs = [], [], []
    aux_head = getattr(model, "aux_head", None)       # --aux_weight > 0 only (see attach_aux_head)

    for batch in loader:
        x, mask, y = batch[0], batch[1], batch[2]
        aux_t = batch[3].to(args.device, non_blocking=True) if len(batch) > 3 else None
        x = x.to(args.device, non_blocking=True)
        mask = mask.to(args.device, non_blocking=True)
        y = y.to(args.device, non_blocking=True)

        # For regression, the loss operates on STANDARDIZED (and, for
        # whichever target(s) --log_transform_target names, log1p-
        # transformed) targets -- keeps gradient scale sane and, for a
        # skewed target, prevents a few extreme-valued examples from
        # dominating the loss. Metrics below invert both transforms back to
        # original units so they stay human-interpretable. For multi_target,
        # y/y_transformed/target_mean_t/target_std_t are all (B, n_targets)/
        # (n_targets,) and broadcast the same way -- each target is
        # independently z-scored, so this is exactly per-target
        # standardization, not one pooled-across-targets standardization.
        # log1p itself is only ever applied to the specific columns log_idx
        # names -- an untransformed target's own column is never touched,
        # so "log-transform volume but leave UndulationIndex raw" is exactly
        # what this does.
        if args.task == "regression":
            if multi_target:
                y_transformed = y.clone()
                if len(log_idx) > 0:
                    y_transformed[:, log_idx] = torch.log1p(y[:, log_idx])
            else:
                y_transformed = torch.log1p(y) if log_mask[0] else y
            y_for_loss = (y_transformed - target_mean_t) / target_std_t
        else:
            y_for_loss = y

        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=autocast_enabled):
                out = model(x, mask=mask)
                if args.task == "regression" and not multi_target:
                    out = out.squeeze(-1)
                # multi_target: out and y_for_loss are both (B, n_targets) --
                # no squeeze (even when n_targets==1, so a single-column
                # --target_columns run stays shape-consistent with a
                # multi-column one rather than silently becoming (B,)).
                # loss_fn's elementwise reduction (mean over ALL elements,
                # for MSELoss/L1Loss/SmoothL1Loss -- the only choices left
                # in --loss now that the rank-based losses are gone, see
                # get_loss_fn) already averages equally over both the batch
                # AND the target dimension -- since every target is
                # independently standardized to the same mean-0/std-1
                # scale, that's exactly "average the per-target
                # standardized losses", the scale-invariant-to-target-count
                # behavior decided on, with no extra code needed here.
                # (VolumeRankingLoss/HuberRankingLoss used to be listed here
                # too, but were removed: their loss[mask].mean() pooled
                # over an unequal number of "sufficiently separated" pairs
                # per target, which is a count-weighted average across
                # targets, not this equal-per-target one -- contradicting
                # what this comment used to claim, and --loss rank wasn't
                # used anywhere in this project's actual run scripts.)
                loss = loss_fn(out, y_for_loss)

                # Auxiliary targets: separate linear head on the same pooled encoder output;
                # MSE on the standardised targets, missing (NaN) entries ignored.
                if aux_head is not None and aux_t is not None:
                    aux_pred = aux_head(model._aux_z, mask=mask).float()
                    valid = torch.isfinite(aux_t)
                    if valid.any():
                        aux_loss = ((aux_pred - torch.nan_to_num(aux_t)) ** 2)[valid].mean()
                        loss = loss + args.aux_weight * aux_loss
                        aux_sum += aux_loss.item() * x.shape[0]
                        aux_n += x.shape[0]

                # L1 sparsity penalty, only meaningful for EncoderWithHead-
                # based models (pretrained/scratch) whose encoder was built
                # with --sparsity l1 -- this is a no-op (encoder.sparsity !=
                # "l1") for everything else, including pretrained encoders
                # that weren't trained with l1 sparsity.
                if hasattr(model, "encoder") and getattr(model.encoder, "sparsity", "none") == "l1":
                    sparsity_loss = model.encoder.last_latent.abs().mean()
                    loss = loss + args.sparsity_weight * sparsity_loss

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        bs = x.shape[0]
        total_loss += loss.item() * bs
        n += bs

        if args.task == "classification":
            all_preds.append(out.argmax(dim=1).detach().cpu().numpy())
            all_probs.append(torch.softmax(out.detach().float(), dim=1).cpu().numpy())
        else:
            pred_transformed = out.detach().float().cpu().numpy() * target_std + target_mean
            # Invert log1p ONLY on the columns it was applied to going in --
            # mirrors the forward transform above exactly, column for column.
            if multi_target:
                pred_original_units = pred_transformed.copy()
                if len(log_idx) > 0:
                    pred_original_units[:, log_idx] = np.expm1(pred_transformed[:, log_idx])
            else:
                pred_original_units = np.expm1(pred_transformed) if log_mask[0] else pred_transformed
            all_preds.append(pred_original_units)
        all_targets.append(y.detach().float().cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    metrics = {"loss": total_loss / max(n, 1)}
    if aux_n:
        metrics["aux_mse"] = aux_sum / aux_n          # 'loss' then = CE + aux_weight * aux_mse
    outputs = None
    if args.task == "classification":
        metrics["accuracy"] = float((preds == targets).mean())
        probs_all = np.concatenate(all_probs, axis=0)
        metrics.update(classification_prob_metrics(
            targets.astype(int), probs_all, getattr(args, "positive_class_index", None)))
        outputs = {"probs": probs_all, "labels": targets.astype(int), "preds": preds.astype(int)}
    else:
        metrics.update(regression_epoch_metrics(
            preds, targets, args, multi_target,
            train_target_abs_mean=train_target_abs_mean,
            train_target_abs_median=train_target_abs_median))

    if return_outputs:
        return metrics, outputs
    return metrics


def attach_aux_head(model, args):
    """--aux_weight > 0: a linear MultiTargetHead (same pooling as the rupture head) that
    regresses the auxiliary targets from the encoder output. Attached WITHOUT registering it
    as a submodule, so model.state_dict() / best_model.pt are exactly those of a normal run
    and every evaluation script loads them unchanged; its own weights go to aux_head.pt.
    The encoder output is captured with a forward hook (works for every encoder type)."""
    c, _sp = infer_latent_channels(model.encoder, args, args.device)
    head = MultiTargetHead(c, args.head_hidden_dim, len(args.aux_columns), pool_type=args.pool_type,
                           dropout=0.0, head_type="linear",
                           n_mask_channels=effective_n_mask_channels(args)).to(args.device)
    object.__setattr__(model, "aux_head", head)                      # not a registered submodule
    model.encoder.register_forward_hook(lambda _m, _i, out: object.__setattr__(model, "_aux_z", out))
    print(f"[aux] linear auxiliary head: {c} pooled features -> {len(args.aux_columns)} targets "
          f"({', '.join(args.aux_columns)})")


def build_run(args):
    """Resolve config, build the model, and build the dataloaders/loss.

    Pulled out of main() so other scripts (frozen_features_logreg.py) can build
    the exact same model + data pipeline a real finetune.py run would use (encoder
    warm-starting, --mask_injection channel-count resolution, the
    --model_type pretrained/finetuned/ctfm/scratch branches, HU-window
    inheritance, etc.) without a second, independently-drifting copy of
    ~300 lines of config-resolution logic -- see split_records_cv's
    docstring above for why that's a real, previously-hit failure mode in
    this codebase, not just tidiness.

    Callers must have already done `args = parse_args()`, `set_seed(...)`,
    and `os.makedirs(args.output_dir, exist_ok=True)` -- this function
    writes config.json and target_standardization.json into
    args.output_dir, so that directory must exist and, for a real
    training run, should be a fresh/dedicated one -- these files describe
    THIS run's resolved config, not a template to be shared.

    Returns (model, train_loader, val_loader, test_loader, loss_fn,
    target_mean, target_std, train_target_abs_mean,
    train_target_abs_median, pretrain_cfg).
    """
    if args.mask_injection == "concat":
        # "concat" changes the encoder's actual input shape (in_channels 2
        # instead of 1). pretrained and ctfm genuinely can NEVER
        # accommodate this: pretrained loads a raw train_ae.py checkpoint,
        # and train_ae.py's own pretraining loop has no mask_injection
        # support at all (only finetune.py's DownstreamDataset does) --
        # such a checkpoint was never built with 2 input channels. 
        # ctfm is a fixed, externally-pretrained HuggingFace
        # architecture, same reasoning.
        #
        # finetuned is DIFFERENT, and blocking it unconditionally (as an
        # earlier version of this check did) was a real bug, not just
        # over-caution: finetuned warm-starts from a PREVIOUS finetune.py
        # run, which could itself have used --mask_injection concat --
        # in which case its checkpoint genuinely does have in_channels=2
        # weights, and warm-starting a NEW concat run from it is exactly
        # the same sequential-task-transfer pattern already used
        # elsewhere (e.g. volume -> diameter). So for finetuned
        # specifically, check whether the SOURCE run actually matches,
        # rather than assuming it can't.
        if args.model_type in ("pretrained", "ctfm"):
            raise ValueError(
                f"--mask_injection concat changes the encoder's input channel count (2 instead "
                f"of 1), which --model_type {args.model_type} can never accommodate -- it loads "
                f"a FIXED architecture that was never built with this in mind. --mask_injection "
                f"mask_only doesn't have this restriction (same in_channels=1 shape, just "
                f"different content) and works with any --model_type."
            )
        elif args.model_type == "finetuned":
            if args.run_dir is None:
                raise ValueError("--run_dir is required when --model_type finetuned")
            with open(os.path.join(args.run_dir, "config.json"), "r") as f:
                source_config = json.load(f)
            source_mask_injection = source_config.get("mask_injection", "none")
            source_mask_suffix = source_config.get("mask_suffix", ["_mask"])
            if source_mask_injection != "concat":
                raise ValueError(
                    f"--mask_injection concat requested, but the source run at --run_dir "
                    f"({args.run_dir}) used --mask_injection {source_mask_injection!r}, not "
                    f"'concat' -- its checkpoint has in_channels="
                    f"{source_config.get('in_channels', 1)}. Warm-starting a concat run "
                    f"requires the SOURCE to also have been trained with --mask_injection "
                    f"concat, or this will fail with a state_dict shape mismatch. Either use "
                    f"--mask_injection {source_mask_injection!r} to match the source, or point "
                    f"--run_dir at a run that actually used concat."
                )
            if list(source_mask_suffix) != list(args.mask_suffix):
                raise ValueError(
                    f"--mask_injection concat requested with --mask_suffix {args.mask_suffix}, "
                    f"but the source run at --run_dir ({args.run_dir}) used --mask_suffix "
                    f"{source_mask_suffix} -- its checkpoint has in_channels="
                    f"{source_config.get('in_channels', 1)} (1 + {len(source_mask_suffix)}), "
                    f"which won't match what this run would build (1 + {len(args.mask_suffix)}). "
                    f"Either pass --mask_suffix {source_mask_suffix} to match the source, or "
                    f"point --run_dir at a run that used {args.mask_suffix}."
                )
            print(f"--mask_injection concat: source run at {args.run_dir} also used concat with "
                  f"matching --mask_suffix {args.mask_suffix} -- warm-starting a matching "
                  f"in_channels={source_config.get('in_channels', 1)} encoder.")

    if args.mask_injection == "mask_only" and effective_n_mask_channels(args) != 1 \
            and args.model_type == "finetuned":
        # mask_only with more than one suffix also changes in_channels
        # (see the auto-computation in the scratch/ctfm branch
        # below) -- same shape-mismatch risk as concat above, checked
        # here for the same reason. A SEPARATE top-level check, not
        # nested under "if mask_injection == concat" above -- concat
        # and mask_only are mutually exclusive, so nesting this inside
        # that block would make it unreachable dead code (caught by
        # actually reasoning through when this executes, not just
        # writing it and assuming it was right).
        if args.run_dir is None:
            raise ValueError("--run_dir is required when --model_type finetuned")
        with open(os.path.join(args.run_dir, "config.json"), "r") as f:
            source_config = json.load(f)
        source_mask_injection = source_config.get("mask_injection", "none")
        source_mask_suffix = source_config.get("mask_suffix", ["_mask"])
        if source_mask_injection != "mask_only" or list(source_mask_suffix) != list(args.mask_suffix):
            raise ValueError(
                f"--mask_injection mask_only with --mask_suffix {args.mask_suffix} "
                f"({len(args.mask_suffix)} channels) requested, but the source run at "
                f"--run_dir ({args.run_dir}) used --mask_injection "
                f"{source_mask_injection!r} with --mask_suffix {source_mask_suffix} -- its "
                f"checkpoint has in_channels={source_config.get('in_channels', 1)}, which "
                f"won't match what this run would build. Either match the source's settings "
                f"exactly, or point --run_dir at a run that used the same ones."
            )

    # --------------------------------------------------------------
    # Resolve architecture config -- BEFORE saving config.json, so the
    # saved config ends up self-contained regardless of --model_type.
    # --------------------------------------------------------------

    if args.model_type == "pretrained":
        if args.run_dir is None:
            raise ValueError("--run_dir is required when --model_type pretrained")
        with open(os.path.join(args.run_dir, "config.json"), "r") as f:
            pretrain_cfg = SimpleNamespace(**json.load(f))

        # Copy the pretrained run's architecture/normalization fields onto
        # args itself, using the SAME attribute names build_arch_cfg reads
        # for scratch -- so when config.json gets dumped below (via
        # vars(args)), THIS run's fine-tuning config carries everything
        # needed to reconstruct the model on its own, with no future
        # dependency on --run_dir still existing or being passed again.
        # getattr with the CLI's own defaults covers older train_ae.py
        # runs whose config.json predates a given field (e.g. sparsity).
        # A missing model_type means a pre-AE-only train_ae.py run, whose default
        # was 'vae' -- rejected with the removal message, never guessed as 'ae'.
        _require_ae(getattr(pretrain_cfg, "model_type", "vae"),
                    f"pretrained run {args.run_dir}")
        args.encoder_arch = "ae"
        args.channels = getattr(pretrain_cfg, "channels", args.channels)
        args.num_res_blocks = getattr(pretrain_cfg, "num_res_blocks", args.num_res_blocks)
        args.strides = getattr(pretrain_cfg, "strides", args.strides)
        args.sparsity = getattr(pretrain_cfg, "sparsity", "none")
        args.sparsity_weight = getattr(pretrain_cfg, "sparsity_weight", args.sparsity_weight)
        args.topk_k = getattr(pretrain_cfg, "topk_k", args.topk_k)
        args.normalize = getattr(pretrain_cfg, "normalize", args.normalize)
        args.norm_hu_min = getattr(pretrain_cfg, "norm_hu_min", args.norm_hu_min)
        args.norm_hu_max = getattr(pretrain_cfg, "norm_hu_max", args.norm_hu_max)

        # ---- Input source of the pretrained AE (train_ae.py --input_source) ----
        # 'image' (default; also every older run without the field): the encoder
        # was trained on the CTA patch -> input channels as before.
        # 'mask' / 'vessel' / 'mask_vessel': the encoder was trained on binary
        # companion volumes only (no CTA). It can ONLY be fed those same
        # channels, in the same order, so finetune.py's existing
        # --mask_injection mask_only mechanism (which already feeds the clipped
        # [0,1] _mask/_vessel files as the input) is switched on with the
        # pretrain run's suffixes -- reusing load_mask_array, i.e. the same
        # preprocessing as pretraining.
        pre_source = getattr(pretrain_cfg, "input_source", "image")
        pre_in_ch = int(getattr(pretrain_cfg, "in_channels", 1))
        if pre_source != "image":
            pre_suffixes = list(getattr(pretrain_cfg, "input_suffixes", []))
            if len(pre_suffixes) != pre_in_ch:
                raise ValueError(
                    f"{args.run_dir}/config.json is inconsistent: input_source={pre_source!r}, "
                    f"input_suffixes={pre_suffixes}, in_channels={pre_in_ch}."
                )
            if args.mask_injection == "concat":
                raise ValueError(
                    f"--mask_injection concat is impossible with this pretrained run: it was "
                    f"trained with --input_source {pre_source} (in_channels={pre_in_ch}, "
                    f"suffixes {pre_suffixes}, NO CTA channel), so its encoder cannot take a "
                    f"CTA+mask input. Use --mask_injection mask_only (or leave it at the "
                    f"default, which is auto-switched to mask_only)."
                )
            if args.mask_injection == "none":
                args.mask_injection = "mask_only"
                args.mask_suffix = pre_suffixes
                print(f"Pretrained run used --input_source {pre_source}: auto-set "
                      f"--mask_injection mask_only --mask_suffix {pre_suffixes} "
                      f"(the encoder's input is exactly those {pre_in_ch} companion channel(s), "
                      f"no CTA). NOTE: with --pool_type masked_avg/dual, the pooling mask is "
                      f"these same channel(s).")
            elif list(args.mask_suffix) != pre_suffixes:   # mask_only with other suffixes
                raise ValueError(
                    f"--mask_injection mask_only with --mask_suffix {args.mask_suffix}, but the "
                    f"pretrained run's encoder was trained on {pre_suffixes} (in this order). "
                    f"Pass --mask_suffix {' '.join(pre_suffixes)} or omit --mask_injection."
                )
            args.in_channels = pre_in_ch
            if effective_n_mask_channels(args) != pre_in_ch:
                raise ValueError(
                    f"The pretrained encoder in {args.run_dir} takes {pre_in_ch} mask channel(s) "
                    f"({pre_suffixes}), but this run would feed {effective_n_mask_channels(args)} "
                    f"(--mask_union {'on' if args.mask_union else 'off'})."
                )
            if args.input_norm == "hu":
                print("[WARN] --input_norm hu has no effect on the model input here: a "
                      "mask-only encoder is fed the clipped binary masks, not HU values.")
        else:
            # Image-pretrained: guard the channel count so a mismatch fails here, clearly,
            # rather than as a Conv3d shape error on the first forward pass.
            n_in = effective_n_mask_channels(args) if args.mask_injection == "mask_only" else 1
            if n_in != pre_in_ch:
                raise ValueError(
                    f"This run would feed the encoder {n_in} input channel(s) "
                    f"(--mask_injection {args.mask_injection}, --mask_suffix {args.mask_suffix}) "
                    f"but the pretrained encoder in {args.run_dir} expects {pre_in_ch}."
                )

    elif args.model_type == "finetuned":
        if args.run_dir is None:
            raise ValueError("--run_dir is required when --model_type finetuned -- should "
                              "point at a PREVIOUS finetune.py run's output directory")
        with open(os.path.join(args.run_dir, "config.json"), "r") as f:
            source_finetune_cfg = SimpleNamespace(**json.load(f))

        source_model_type = getattr(source_finetune_cfg, "model_type", None)
        if source_model_type == "cnn":
            # Legacy guard: --model_type cnn (a plain Simple3DCNN with no encoder/head
            # split) has been removed from this script, but an OLD run's config.json on
            # disk can still say "cnn" -- such a checkpoint has nothing warm-startable.
            raise ValueError(
                f"{args.run_dir} was trained with the now-removed --model_type cnn -- it "
                f"has no separable encoder to warm-start from. Only pretrained/scratch/"
                f"finetuned-sourced runs (anything using EncoderWithHead) work as a "
                f"--model_type finetuned source."
            )

        # The source run's config.json is ALREADY self-contained using
        # finetune.py's OWN schema (encoder_arch/channels/etc, not
        # train_ae.py's model_type/... schema) -- copy directly, no field
        # renaming needed this time.
        _require_ae(getattr(source_finetune_cfg, "encoder_arch", "vae"),
                    f"finetune source run {args.run_dir}")
        args.encoder_arch = "ae"
        args.channels = getattr(source_finetune_cfg, "channels", args.channels)
        args.num_res_blocks = getattr(source_finetune_cfg, "num_res_blocks", args.num_res_blocks)
        args.strides = getattr(source_finetune_cfg, "strides", args.strides)
        args.sparsity = getattr(source_finetune_cfg, "sparsity", "none")
        args.sparsity_weight = getattr(source_finetune_cfg, "sparsity_weight", args.sparsity_weight)
        args.topk_k = getattr(source_finetune_cfg, "topk_k", args.topk_k)
        args.normalize = getattr(source_finetune_cfg, "normalize", args.normalize)
        args.norm_hu_min = getattr(source_finetune_cfg, "norm_hu_min", args.norm_hu_min)
        args.norm_hu_max = getattr(source_finetune_cfg, "norm_hu_max", args.norm_hu_max)

        # BUG FIX: this used to set args.in_channels from the source run
        # UNCONDITIONALLY, with no check against THIS run's own
        # --mask_injection/--mask_suffix. The validation guards above (for
        # --mask_injection concat, and for --mask_injection mask_only with
        # multiple --mask_suffix entries) only fire when THIS run explicitly
        # requests concat or multi-suffix mask_only -- a run left at the
        # default --mask_injection none (or mask_only with a single suffix)
        # skipped them entirely. That let a --model_type finetuned run warm-
        # start from a source trained with a DIFFERENT --mask_injection (e.g.
        # concat, in_channels=2) while this run's own dataset -- built from
        # THIS run's --mask_injection none -- still emits 1 channel, building
        # an encoder for 2 channels that crashes with a confusing Conv3d
        # shape mismatch on the first forward pass instead of a clear,
        # immediate error here. Generalizing the check to run for every
        # --mask_injection combination, not just concat/mask_only, closes
        # that gap.
        source_mask_injection = getattr(source_finetune_cfg, "mask_injection", "none")
        source_mask_suffix = getattr(source_finetune_cfg, "mask_suffix", ["_mask"])
        source_in_channels = getattr(source_finetune_cfg, "in_channels", 1)
        mask_suffix_matters = args.mask_injection == "mask_only" or source_mask_injection == "mask_only"
        if bool(getattr(source_finetune_cfg, "mask_union", False)) != bool(args.mask_union) and (
            args.mask_injection != "none" or source_mask_injection != "none"
        ):
            raise ValueError(
                f"--model_type finetuned warm-start mismatch: the source run at {args.run_dir} used "
                f"--mask_union {bool(getattr(source_finetune_cfg, 'mask_union', False))}, this run "
                f"--mask_union {bool(args.mask_union)} -- the encoder input width would differ."
            )
        if source_mask_injection != args.mask_injection or (
            mask_suffix_matters and list(source_mask_suffix) != list(args.mask_suffix)
        ):
            raise ValueError(
                f"--model_type finetuned warm-start mismatch: the source run at "
                f"--run_dir ({args.run_dir}) was trained with --mask_injection "
                f"{source_mask_injection!r} (--mask_suffix {source_mask_suffix}, "
                f"in_channels={source_in_channels}), but this run requested "
                f"--mask_injection {args.mask_injection!r} with --mask_suffix "
                f"{args.mask_suffix} -- the dataset built for THIS run would not "
                f"match the encoder's expected input width. Either pass "
                f"--mask_injection {source_mask_injection!r}"
                + (f" --mask_suffix {source_mask_suffix}" if source_mask_injection == "mask_only" else "")
                + f" to match the source, or point --run_dir at a run that used "
                f"--mask_injection {args.mask_injection!r}"
                + (f" --mask_suffix {args.mask_suffix}" if args.mask_injection == "mask_only" else "")
                + "."
            )
        args.in_channels = source_in_channels
        pretrain_cfg = build_arch_cfg(args)

    else:
        # scratch/ctfm: no pretrained run needed at all -- architecture
        # (for scratch) and normalization settings come straight from CLI
        # args, already self-contained.
        n_mask_channels = effective_n_mask_channels(args)   # 1 with --mask_union
        if args.mask_injection == "concat" and args.in_channels == 1:
            args.in_channels = 1 + n_mask_channels
            print(f"--mask_injection concat: --in_channels auto-set to {args.in_channels} "
                  f"(patch + {n_mask_channels} mask channel{'s' if n_mask_channels != 1 else ''}: "
                  f"{args.mask_suffix}).")
        elif args.mask_injection == "mask_only" and args.in_channels == 1 and n_mask_channels != 1:
            # Previously mask_only always kept in_channels=1 (there was
            # only ever one possible mask). With --mask_suffix now
            # supporting multiple entries, mask_only's input width must
            # match how many mask channels are actually being stacked --
            # only auto-adjusted away from the default of 1 when more
            # than one suffix is requested, so a single-suffix mask_only
            # run (the common case) is completely unaffected.
            args.in_channels = n_mask_channels
            print(f"--mask_injection mask_only with {n_mask_channels} mask channels "
                  f"{args.mask_suffix}: --in_channels auto-set to {n_mask_channels}.")

        if args.model_type == "ctfm":
            # CT-FM's weights are calibrated to its OWN documented HU
            # window -- same principle as reading normalization from a
            # pretrained run's config.json elsewhere in this script:
            # re-guessing would silently degrade transfer. Overrides
            # whatever --norm_hu_min/--norm_hu_max/--normalize were passed.
            args.norm_hu_min = -1024.0
            args.norm_hu_max = 2048.0
            args.normalize = "hu_window"
            print("--model_type ctfm: overriding HU window to CT-FM's own documented "
                  "convention (norm_hu_min=-1024, norm_hu_max=2048), regardless of any "
                  "--norm_hu_min/--norm_hu_max passed.")
            if args.input_norm != "hu":
                print(f"[WARN] --input_norm is '{args.input_norm}', not 'hu' -- the HU "
                      f"window override above only takes effect when --input_norm hu is "
                      f"also set. Pass --input_norm hu to actually use CT-FM's calibrated "
                      f"normalization.")
        pretrain_cfg = build_arch_cfg(args)

    # ---- Mask dilation: validate + resolve before config.json is saved.
    if args.mask_dilate_mm < 0:
        raise ValueError(f"--mask_dilate_mm must be >= 0 (got {args.mask_dilate_mm})")
    if args.mask_dilate_mm > 0:
        if args.mask_dilate_spacing_mm is None:
            args.mask_dilate_spacing_mm = (
                float(args.context_spacing_mm) if args.context_spacing_mm is not None
                else float(args.target_spacing_mm) if args.target_spacing_mm is not None
                else 0.5)
        if args.mask_dilate_spacing_mm <= 0:
            raise ValueError("--mask_dilate_spacing_mm must be > 0")
        affected = [sfx for sfx in args.mask_suffix if sfx in args.mask_dilate_suffix]
        uses_mask = args.mask_injection != "none" or args.pool_type in ("masked_avg", "dual")
        if not affected or not uses_mask:
            print(f"[WARN] --mask_dilate_mm {args.mask_dilate_mm} has NO effect here: it only "
                  f"dilates --mask_suffix entries listed in --mask_dilate_suffix "
                  f"({args.mask_dilate_suffix}) and only when a mask is consumed "
                  f"(--mask_injection != none or --pool_type masked_avg/dual).")
        if affected and getattr(pretrain_cfg, "input_source", "image") != "image":
            print(f"[WARN] the pretrained encoder was trained on UNDILATED {pretrain_cfg.input_suffixes} "
                  f"(--input_source {pretrain_cfg.input_source}); feeding it masks dilated by "
                  f"{args.mask_dilate_mm} mm is a distribution shift relative to pretraining.")
        print(f"Mask dilation: +{args.mask_dilate_mm} mm on {affected} "
              f"(voxel {args.mask_dilate_spacing_mm} mm) -- hard 0/1 mask; "
              f"context ablation keeps using the raw mask.")

    # ---- Context ablation: validate + resolve, BEFORE config.json is saved, so
    # the resolved radius/spacing/fill are what eval/analyze/external runs re-apply.
    if context_ablation_active(args):
        if args.context_radius_mm is None or args.context_radius_mm < 0:
            raise ValueError(
                f"--context_ablation {args.context_ablation} needs --context_radius_mm >= 0 "
                f"(got {args.context_radius_mm})."
            )
        if args.mask_injection == "mask_only":
            raise ValueError(
                "--context_ablation modifies the CTA input, but --mask_injection mask_only "
                "discards the CTA entirely (the encoder only sees the mask channels), so it "
                "would have no effect. Use --mask_injection none or concat."
            )
        if args.mask_injection == "concat":
            print("[WARN] --context_ablation with --mask_injection concat: only the CTA channel "
                  "is ablated; the injected mask channel(s) still show the aneurysm.")
        if args.context_spacing_mm is None:
            args.context_spacing_mm = (float(args.target_spacing_mm)
                                       if args.target_spacing_mm is not None else 0.5)
        if args.context_spacing_mm <= 0:
            raise ValueError("--context_spacing_mm must be > 0")
        try:
            float(args.context_fill) if str(args.context_fill).lower() != "pad" else None
        except ValueError:
            raise ValueError(f"--context_fill must be 'pad' or a number, got {args.context_fill!r}")
        print(f"Context ablation: {args.context_ablation}, region={args.context_region}, "
              f"r={args.context_radius_mm} mm, voxel={args.context_spacing_mm} mm, "
              f"fill={args.context_fill}, mask={context_mask_suffixes(args)} "
              f"(thresholds {context_mask_thresholds(args)}, unioned)")

    # ---- --mask_thresholds / --mask_union / --mask_shape / --context_mask_* / --context_region
    pre_is_mask_ae = getattr(pretrain_cfg, "input_source", "image") != "image"
    uses_mask = args.mask_injection != "none" or args.pool_type in ("masked_avg", "dual")
    if args.mask_thresholds is not None:
        if len(args.mask_thresholds) != len(args.mask_suffix):
            raise ValueError(f"--mask_thresholds needs one value per --mask_suffix entry "
                             f"({args.mask_suffix}), got {args.mask_thresholds}")
        if not uses_mask:
            print("[WARN] --mask_thresholds has no effect: no mask is consumed "
                  "(--mask_injection none and --pool_type avg).")
        if pre_is_mask_ae:
            print("[WARN] the pretrained mask-only AE was trained on clipped, un-thresholded "
                  "channels; thresholding a continuous channel is a distribution shift.")
        print(f"Mask thresholds (value > t): {dict(zip(args.mask_suffix, args.mask_thresholds))}")
    if args.mask_union:
        if not uses_mask:
            print("[WARN] --mask_union has no effect: no mask is consumed.")
        print(f"Mask union: {args.mask_suffix} -> ONE channel (voxel-wise max)")
    args.context_mask_suffix = context_mask_suffixes(args)
    if args.context_mask_thresholds is not None and \
            len(args.context_mask_thresholds) != len(args.context_mask_suffix):
        raise ValueError(f"--context_mask_thresholds needs one value per --context_mask_suffix "
                         f"entry ({args.context_mask_suffix}), got {args.context_mask_thresholds}")
    if args.context_region == "sphere":
        if not context_ablation_active(args):
            raise ValueError("--context_region sphere only shapes the --context_ablation keep/hide "
                             "region; set --context_ablation (or use --mask_shape sphere).")
        if len(args.context_mask_suffix) != 1:
            raise ValueError("--context_region sphere is the enclosing sphere of the IA mask: pass a "
                             f"single --context_mask_suffix (got {args.context_mask_suffix}); add "
                             "other regions with --context_sphere_add_suffix.")
    if args.context_sphere_add_suffix:
        if args.context_region != "sphere":
            raise ValueError("--context_sphere_add_suffix is only for --context_region sphere "
                             "(with --context_region mask, list the masks in --context_mask_suffix).")
        if args.context_sphere_add_thresholds is not None and \
                len(args.context_sphere_add_thresholds) != len(args.context_sphere_add_suffix):
            raise ValueError("--context_sphere_add_thresholds needs one value per "
                             f"--context_sphere_add_suffix entry ({args.context_sphere_add_suffix}), "
                             f"got {args.context_sphere_add_thresholds}")
        if args.context_sphere_add_dilate_mm < 0:
            raise ValueError("--context_sphere_add_dilate_mm must be >= 0")
        print(f"Sphere region + {args.context_sphere_add_suffix} (thresholds "
              f"{args.context_sphere_add_thresholds or [0.5] * len(args.context_sphere_add_suffix)}, "
              f"dilated {args.context_sphere_add_dilate_mm} mm), unioned with the ball")
    elif args.context_sphere_add_thresholds is not None or args.context_sphere_add_dilate_mm:
        print("[WARN] --context_sphere_add_thresholds / _dilate_mm have no effect without "
              "--context_sphere_add_suffix.")
    if args.mask_shape == "sphere":
        if args.mask_injection != "mask_only":
            raise ValueError("--mask_shape sphere is for --mask_injection mask_only.")
        if args.context_radius_mm is None or args.context_radius_mm < 0:
            raise ValueError("--mask_shape sphere uses --context_radius_mm as the margin "
                             "(radius_total = R_enclosing + 0.5*voxel + r); pass it (0 = no margin).")
        if args.mask_dilate_mm > 0 and args.mask_suffix[0] in args.mask_dilate_suffix:
            raise ValueError("--mask_shape sphere replaces the first --mask_suffix channel; do not "
                             "also dilate it with --mask_dilate_mm (the margin is --context_radius_mm).")
        if args.mask_suffix[0] != "_mask":
            print(f"[WARN] --mask_shape sphere fits the ball to the FIRST --mask_suffix entry "
                  f"('{args.mask_suffix[0]}'), which is not '_mask' -- make sure it is the IA mask.")
        if args.context_spacing_mm is None:
            args.context_spacing_mm = (float(args.target_spacing_mm)
                                       if args.target_spacing_mm is not None else 0.5)
        if pre_is_mask_ae:
            print("[WARN] the pretrained mask-only AE was trained on real masks; a sphere "
                  "channel is a distribution shift.")
        print(f"Mask shape: '{args.mask_suffix[0]}' -> enclosing ball, radius_total = R + "
              f"0.5*{args.context_spacing_mm} + {args.context_radius_mm} mm")

    if args.task == "classification":
        # MUST run before config.json is saved below -- see
        # resolve_class_names' docstring. build_records() (called much
        # later, inside build_dataloaders) only APPLIES this mapping now,
        # it no longer computes it.
        args.class_names_resolved = resolve_class_names(args)
        resolve_positive_class(args)

    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # --------------------------------------------------------------
    # Build model
    # --------------------------------------------------------------

    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))
    out_dim = (
        args.num_classes
        if args.task == "classification"
        else len(args.target_columns) if multi_target
        else 1
    )

    if args.model_type in ["pretrained", "scratch", "finetuned", "ctfm"]:

        encoder, pretrain_cfg = load_encoder(args, pretrain_cfg)
        encoder = encoder.to(args.device)

        print(
            f"Model type: {args.model_type}\n"
            f"Encoder: AE, in_channels="
            f"{getattr(pretrain_cfg, 'in_channels', 1)}, input_source="
            f"{getattr(pretrain_cfg, 'input_source', 'image')}\n"
            f"Downstream input normalization: "
            f"{args.input_norm}"
        )

        if args.input_norm == "hu":

            print(
                f"Using pretrained HU window: "
                f"{pretrain_cfg.norm_hu_min} to "
                f"{pretrain_cfg.norm_hu_max}"
            )

        latent_channels, latent_spatial = infer_latent_channels(
            encoder,
            args,
            args.device
        )

        print(
            f"Encoder latent: "
            f"{latent_channels} channels x "
            f"{latent_spatial} spatial"
        )

        if multi_target:
            head = MultiTargetHead(
                latent_channels,
                args.head_hidden_dim,
                out_dim,  # == len(args.target_columns)
                pool_type=args.pool_type,
                dropout=args.dropout,
                head_type=args.head_type,
                n_mask_channels=effective_n_mask_channels(args),
            )
        else:
            head = PredictionHead(
                latent_channels,
                args.head_hidden_dim,
                out_dim,
                pool_type=args.pool_type,
                dropout=args.dropout,
                head_type=args.head_type,
                n_mask_channels=effective_n_mask_channels(args),
            )

        model = EncoderWithHead(
            encoder,
            head
        ).to(args.device)


    else:
        raise ValueError(
            f"Unknown model_type: {args.model_type}"
        )

    (train_loader, val_loader, test_loader, target_mean, target_std,
     train_target_abs_mean, train_target_abs_median) = build_dataloaders(args, pretrain_cfg)
    if aux_active(args):
        attach_aux_head(model, args)
    loss_fn = get_loss_fn(args)
    if args.task == "classification":
        # train_class_counts / class_weights_resolved only exist now; re-save the config so it
        # records them.
        with open(os.path.join(args.output_dir, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    # Persist standardization stats -- needed to invert predictions back to
    # original units at inference time later, and useful to have on record
    # for reproducibility. target_mean/target_std are per-target np.ndarrays
    # (not plain floats) when multi_target -- .tolist() them for JSON, and
    # record target_columns alongside so the per-array order is unambiguous
    # when this file is read back later. NOTE: eval_finetune.py currently
    # does float(target_stats["target_mean"]) and does not yet understand a
    # list here -- it does not support evaluating a --target_columns run;
    # only single-target runs (target_columns absent/None) are affected by
    # nothing here, since that path is completely unchanged.
    #
    # log_transform_target is saved as the RESOLVED decision, not the raw
    # --log_transform_target CLI value (which could be None/[]/a name list
    # with "bare means all" semantics baked in) -- for single-target, that's
    # a plain bool exactly like before (so eval_finetune.py's
    # bool(target_stats["log_transform_target"]) keeps working unchanged);
    # for multi_target it's the actual list of column names that got
    # log1p-transformed, which is what any multi-target-aware reader needs
    # to know which columns to expm1 when inverting predictions.
    target_names = target_names_for(args)
    log_mask = resolve_log_transform_mask(args, target_names)
    log_transform_resolved = (
        [n for n, m in zip(target_names, log_mask) if m] if multi_target else bool(log_mask[0])
    )
    with open(os.path.join(args.output_dir, "target_standardization.json"), "w") as f:
        json.dump({
            "target_mean": target_mean.tolist() if multi_target else target_mean,
            "target_std": target_std.tolist() if multi_target else target_std,
            "log_transform_target": log_transform_resolved,
            "target_columns": list(args.target_columns) if multi_target else None,
        }, f, indent=2)

    return (model, train_loader, val_loader, test_loader, loss_fn, target_mean, target_std,
            train_target_abs_mean, train_target_abs_median, pretrain_cfg)


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    (model, train_loader, val_loader, test_loader, loss_fn, target_mean, target_std,
     train_target_abs_mean, train_target_abs_median, _pretrain_cfg) = build_run(args)

    # --------------------------------------------------------------
    # Initial training state
    # --------------------------------------------------------------

    if args.model_type == "scratch":

        # A random encoder must always train end-to-end.
        encoder_trainable = True

        set_encoder_trainable(
            model,
            True
        )

        optimizer = build_optimizer(
            model,
            args,
            encoder_trainable=True
        )

        print(
            "Scratch AE baseline: "
            "training encoder and prediction head end-to-end"
        )


    elif args.model_type in ("pretrained", "finetuned", "ctfm"):

        if args.finetune_mode == "full":
            encoder_trainable = True
        else:
            encoder_trainable = False

        set_encoder_trainable(
            model,
            encoder_trainable
        )

        optimizer = build_optimizer(
            model,
            args,
            encoder_trainable
        )

        print(
            f"{args.model_type.capitalize()} model: finetune_mode="
            f"{args.finetune_mode}, encoder starts "
            f"{'trainable' if encoder_trainable else 'frozen'}"
        )

    if getattr(model, "aux_head", None) is not None:
        optimizer.add_param_group({"params": model.aux_head.parameters(), "lr": args.lr,
                                   "weight_decay": resolve_weight_decays(args)[0]})

    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))

    n_bn = count_batchnorm_layers(model.encoder)
    print(f"[encoder] {n_bn} BatchNorm layer(s) in the encoder"
          + ("; while the encoder is frozen it is kept in eval mode, so running statistics "
             "cannot drift." if n_bn else " (InstanceNorm/none: no running statistics to drift)."))

    history = []
    # Checkpoint selection. Regression: --checkpoint_metric (lower is better).
    # Classification: --cls_checkpoint_metric (auroc/auprc/accuracy: higher is better; loss:
    # lower is better), implemented as a "score" that is always higher-is-better.
    cls_key = getattr(args, "cls_checkpoint_metric", "auroc")
    if args.task == "regression":
        best_val = float("inf")
        best_metric_key = args.checkpoint_metric
        better = lambda new, best: new < best
        selection_score = lambda m: m[best_metric_key]
    else:
        best_val = -float("inf")
        best_metric_key = cls_key
        better = lambda new, best: new > best
        cls_state = {"fallback_warned": False}

        def selection_score(m):
            v = m["loss"] if cls_key == "loss" else m.get(cls_key, float("nan"))
            if cls_key != "loss" and not np.isfinite(v):
                if not cls_state["fallback_warned"]:
                    print(f"[WARN] {cls_key} is undefined on the monitored split (one class only?) "
                          f"-- selecting the checkpoint on loss instead.")
                    cls_state["fallback_warned"] = True
                return -m["loss"]
            return -v if cls_key == "loss" else v
    epochs_since_improvement = 0

    for epoch in range(args.epochs):
        # Staged unfreeze
        if (
            args.model_type in ("pretrained", "finetuned", "ctfm")
            and args.finetune_mode == "staged"
            and epoch == args.freeze_epochs
            and not encoder_trainable
        ):
            encoder_trainable = True

            set_encoder_trainable(
                model,
                True
            )

            # Add the encoder as a NEW param group on the EXISTING optimizer
            # rather than calling build_optimizer() again -- a fresh AdamW
            # instance would discard the head's already-accumulated Adam
            # state (exp_avg/exp_avg_sq/step count) from the frozen phase,
            # not just give the (genuinely new) encoder params a clean
            # start. add_param_group() leaves the head's existing group --
            # and its state in optimizer.state, keyed by parameter tensor,
            # not group index -- untouched, and inherits weight_decay from
            # the optimizer's own defaults set at construction.
            optimizer.add_param_group({
                "params": model.encoder.parameters(),
                "lr": args.encoder_lr,
                "weight_decay": resolve_weight_decays(args)[1],
            })

            print(
                f"epoch {epoch}: unfreezing encoder "
                f"(encoder_lr={args.encoder_lr})"
            )

        train_metrics = run_epoch(model, train_loader, args, loss_fn, optimizer=optimizer,
                                   target_mean=target_mean, target_std=target_std,
                                   train_target_abs_mean=train_target_abs_mean,
                                   train_target_abs_median=train_target_abs_median)

        val_metrics = None
        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, args, loss_fn, optimizer=None,
                                     target_mean=target_mean, target_std=target_std,
                                     train_target_abs_mean=train_target_abs_mean,
                                     train_target_abs_median=train_target_abs_median)

        row = {
            "epoch": epoch,
            "model_type": args.model_type,
            "encoder_trainable": encoder_trainable,
        }
        # "per_target" is a nested dict, not a flat scalar -- excluded from
        # the history.csv row (pandas would just str() it into one messy
        # cell) but still fully available in train_metrics/val_metrics
        # themselves for the per-epoch print below and in test_metrics.json
        # at the end.
        row.update({f"train_{k}": v for k, v in train_metrics.items() if k != "per_target"})
        if val_metrics is not None:
            row.update({f"val_{k}": v for k, v in val_metrics.items() if k != "per_target"})
        history.append(row)

        if args.task == "regression":
            msg = (f"epoch {epoch:4d} | train loss {train_metrics['loss']:.4f} "
                   f"MAE {train_metrics['mae']:.4f} medAE {train_metrics['median_ae']:.4f} "
                   f"R2 {train_metrics['r2']:.4f}")
            if args.checkpoint_metric == "combined":
                msg += f" combined {train_metrics['combined']:.4f}"
        else:
            msg = (f"epoch {epoch:4d} | train loss {train_metrics['loss']:.4f} "
                   f"acc {train_metrics['accuracy']:.4f} auroc {train_metrics['auroc']:.4f}")
        if val_metrics is not None:
            if args.task == "regression":
                msg += (
                    f" | val loss {val_metrics['loss']:.4f}"
                    f" MAE {val_metrics['mae']:.4f}"
                    f" medAE {val_metrics['median_ae']:.4f}"
                    f" R2 {val_metrics['r2']:.4f}"
                )
                if args.checkpoint_metric == "combined":
                    msg += f" combined {val_metrics['combined']:.4f}"
            else:
                msg += (
                    f" | val loss {val_metrics['loss']:.4f}"
                    f" acc {val_metrics['accuracy']:.4f}"
                    f" auroc {val_metrics['auroc']:.4f}"
                    f" auprc {val_metrics['auprc']:.4f}"
                    f" brier {val_metrics['brier']:.4f}"
                )
        print(msg)

        if multi_target:
            # Per-target breakdown -- the mae/medAE/R2/combined above are
            # only the average across targets; this is what actually lets
            # you compare targets against each other epoch by epoch instead
            # of waiting for test_metrics.json at the very end.
            report_metrics = val_metrics if val_metrics is not None else train_metrics
            split_label = "val" if val_metrics is not None else "train"
            per_target_str = " | ".join(
                f"{name}: R2 {stats['r2']:.3f} MAE {stats['mae']:.4f}"
                for name, stats in report_metrics["per_target"].items()
            )
            print(f"    [{split_label} per-target] {per_target_str}")

        monitor_metrics = val_metrics if val_metrics is not None else train_metrics
        monitor_value = selection_score(monitor_metrics)
        if better(monitor_value, best_val):
            best_val = monitor_value
            epochs_since_improvement = 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pt"))
            if getattr(model, "aux_head", None) is not None:
                torch.save(model.aux_head.state_dict(), os.path.join(args.output_dir, "aux_head.pt"))
        else:
            epochs_since_improvement += 1

        if (epoch + 1) % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(args.output_dir, f"model_epoch{epoch+1}.pt"))

        torch.save(model.state_dict(), os.path.join(args.output_dir, "last_model.pt"))
        pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "history.csv"), index=False)

        if args.early_stopping_patience > 0 and epochs_since_improvement >= args.early_stopping_patience:
            print(f"Early stopping: no improvement in {best_metric_key} for "
                  f"{epochs_since_improvement} epochs (--early_stopping_patience "
                  f"{args.early_stopping_patience}). Stopping at epoch {epoch}.")
            break

    print(f"Training complete. Best {best_metric_key}: "
          f"{(-best_val if args.task == 'classification' and best_metric_key == 'loss' else best_val):.4f}")
    print(f"Checkpoints and history.csv saved to {args.output_dir}")

    # --------------------------------------------------------------
    # Classification: per-case validation predictions + metrics from the SELECTED
    # (best_model.pt) checkpoint. These are what DeLong tests, bootstrap CIs, etc.
    # need; the per-epoch history only has aggregate numbers.
    # --------------------------------------------------------------
    if args.task == "classification" and val_loader is not None:
        best_path = os.path.join(args.output_dir, "best_model.pt")
        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=args.device))
        val_best, val_out = run_epoch(model, val_loader, args, loss_fn, optimizer=None,
                                      return_outputs=True)
        write_classification_predictions(os.path.join(args.output_dir, "val_predictions.csv"),
                                         val_loader, val_out, args, "val")
        with open(os.path.join(args.output_dir, "val_metrics_best.json"), "w") as f:
            json.dump(val_best, f, indent=2)
        print(f"Validation (best checkpoint): loss {val_best['loss']:.4f} acc {val_best['accuracy']:.4f} "
              f"auroc {val_best['auroc']:.4f} auprc {val_best['auprc']:.4f} brier {val_best['brier']:.4f}")

    # --------------------------------------------------------------
    # Held-out TEST set (--test_prefix / --test_split) -- evaluated ONCE
    # here, from the SAME best_model.pt selected above via the val (or
    # train, if no val split) metric. Never used for model selection or
    # early stopping -- see split_off_test()'s docstring for why it's
    # carved out before any of that logic ever runs.
    # --------------------------------------------------------------
    if test_loader is not None:
        best_path = os.path.join(args.output_dir, "best_model.pt")
        if os.path.exists(best_path):
            model.load_state_dict(torch.load(best_path, map_location=args.device))
            print(f"Loaded {best_path} for test evaluation.")
        else:
            print(f"[WARN] {best_path} doesn't exist (no improvement was ever recorded?) -- "
                  f"evaluating the test set with the LAST epoch's weights instead.")

        test_out = None
        _res = run_epoch(model, test_loader, args, loss_fn, optimizer=None,
                         target_mean=target_mean, target_std=target_std,
                         train_target_abs_mean=train_target_abs_mean,
                         train_target_abs_median=train_target_abs_median,
                         return_outputs=(args.task == "classification"))
        test_metrics, test_out = _res if args.task == "classification" else (_res, None)
        if test_out is not None:
            write_classification_predictions(os.path.join(args.output_dir, "test_predictions.csv"),
                                             test_loader, test_out, args, "test")

        if args.task == "regression":
            print(f"Test set ({len(test_loader.dataset)} records): "
                  f"loss {test_metrics['loss']:.4f} MAE {test_metrics['mae']:.4f} "
                  f"medAE {test_metrics['median_ae']:.4f} R2 {test_metrics['r2']:.4f}")
            if multi_target:
                for name, stats in test_metrics["per_target"].items():
                    print(f"    {name}: MAE {stats['mae']:.4f} medAE {stats['median_ae']:.4f} "
                          f"R2 {stats['r2']:.4f} combined {stats['combined']:.4f}")
        else:
            print(f"Test set ({len(test_loader.dataset)} records): "
                  f"loss {test_metrics['loss']:.4f} acc {test_metrics['accuracy']:.4f} "
                  f"auroc {test_metrics['auroc']:.4f} auprc {test_metrics['auprc']:.4f} "
                  f"brier {test_metrics['brier']:.4f}")

        with open(os.path.join(args.output_dir, "test_metrics.json"), "w") as f:
            json.dump(test_metrics, f, indent=2)
        print(f"Test metrics saved to {os.path.join(args.output_dir, 'test_metrics.json')} "
              f"(record ids in test_ids.json).")


if __name__ == "__main__":
    main()