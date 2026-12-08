"""
Command-line interface of finetune.py: every --flag, its default and help text.

Part of the ft_utils package used by finetune.py.
"""
import argparse

import torch

from ft_utils.model import VAE_REMOVED_MSG


def _encoder_arch_arg(value):
    """argparse type for --encoder_arch: 'ae' only. 'vae' gets an explicit
    removal message instead of a generic 'invalid choice'."""
    v = str(value).lower()
    if v == "ae":
        return "ae"
    if v == "vae":
        raise argparse.ArgumentTypeError(VAE_REMOVED_MSG)
    raise argparse.ArgumentTypeError(f"invalid choice: {value!r} (only 'ae' is supported)")


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a pretrained AE encoder for downstream prediction.")

    # Pretrained encoder
    p.add_argument("--run_dir", type=str, default=None,
                    help="Folder with config.json and a checkpoint from train_ae.py. "
                         "Required when --model_type pretrained; unused (and not needed) for "
                         "scratch/finetuned/ctfm -- see --encoder_arch and friends for configuring a "
                         "scratch encoder's architecture directly, with no pretrained run at all.")
    p.add_argument("--checkpoint_name", type=str, default="best_model.pt",
                    help="Checkpoint filename inside --run_dir")
    p.add_argument("--reapply_topk_sparsity", type=lambda s: s.lower() != "false", default=True,
                    help="If the pretrained run used --sparsity topk, reapply that SAME top-k "
                         "masking here (reading topk_k from the pretrain config.json -- not "
                         "re-specified). Default True: fine-tunes on the actual sparse "
                         "representation the encoder was optimized to produce, which matters "
                         "for later explainability work (see module docstring). Pass "
                         "--reapply_topk_sparsity false to use the full unmasked latent instead. "
                         "No effect if the pretrained run didn't use top-k sparsity. Only used "
                         "when --model_type pretrained -- for scratch, sparsity is always applied "
                         "if configured (see --sparsity below), there's no separate 'already "
                         "trained with it' phase to reapply against.")

    # Scratch-encoder architecture (only used when --model_type scratch).
    # Mirrors train_ae.py's own architecture args closely, but renamed
    # --model_type -> --encoder_arch to avoid colliding with THIS script's
    # own --model_type (which means something different: pretrained/
    # scratch, not vae/ae).
    p.add_argument("--encoder_arch", type=_encoder_arch_arg, default="ae",
                    help="Only 'ae' (MONAI AutoEncoder, deterministic spatial latent) exists now -- "
                         "the VAE/AutoencoderKL option was removed together with train_ae.py's. "
                         "Kept as a flag only so existing launch scripts that pass "
                         "'--encoder_arch ae' keep working. Combine with --sparsity topk for the "
                         "classic sparse-autoencoder recipe.")
    p.add_argument("--channels", type=str, default="32,64,64",
                    help="Only used when --model_type scratch. Comma-separated encoder/decoder "
                         "channel widths, e.g. '32,64,64'.")
    p.add_argument("--num_res_blocks", type=int, default=1,
                    help="Only used when --model_type scratch.")
    p.add_argument("--strides", type=str, default="2,2,2",
                    help="Only used when --model_type scratch. Comma-separated downsampling "
                         "strides, one per channel stage.")

    # Sparsity (only used when --model_type scratch -- for --model_type
    # pretrained, sparsity is a property of the ALREADY-TRAINED encoder,
    # controlled via --reapply_topk_sparsity above, not re-specified here).
    p.add_argument("--sparsity", type=str, choices=["none", "l1", "topk"], default="none",
                    help="Only used when --model_type scratch. none: no sparsity pressure. "
                         "l1: adds --sparsity_weight * mean(|latent|) to the training loss "
                         "(soft sparsity). topk: architecturally zeros all but the top --topk_k "
                         "latent activations (by magnitude) per sample (hard sparsity) -- "
                         "combine with --encoder_arch ae for the classic sparse-AE recipe.")
    p.add_argument("--sparsity_weight", type=float, default=1e-3,
                    help="Weight for the L1 sparsity term in the training loss. Only used when "
                         "--sparsity l1.")
    p.add_argument("--topk_k", type=int, default=32,
                    help="Number of latent units kept active per sample. Only used when "
                         "--sparsity topk.")

    # Normalization for scratch (no pretrained run to borrow this from).
    p.add_argument("--normalize", type=str, choices=["hu_window", "none"], default="hu_window",
                    help="Only relevant together with --input_norm hu, for --model_type "
                         "scratch (pretrained mode reads this from the pretrain run's "
                         "config.json instead).")
    p.add_argument("--norm_hu_min", type=float, default=-100.0)
    p.add_argument("--norm_hu_max", type=float, default=700.0)

    # Downstream data
    p.add_argument("--data_dir", type=str, required=True, help="Folder of downstream .nii.gz volumes")
    p.add_argument("--labels_csv", type=str, required=True)
    p.add_argument("--id_column", type=str, default="name",
                    help="CSV column whose values match the .nii.gz filenames (without extension) in --data_dir")
    p.add_argument("--target_column", type=str, default="Aneurysm volume (V)",
                    help="CSV column to predict. Works with any column name -- "
                         "e.g. aneurysm diameter, or a categorical label for classification. "
                         "Ignored (--target_columns takes over) when --target_columns is passed.")
    p.add_argument("--target_columns", type=str, nargs="+", default=None,
                    help="Multi-target regression: predict SEVERAL numeric CSV columns at once "
                         "from one shared encoder+pooling pass, e.g. "
                         "--target_columns 'Aneurysm volume (V)' UndulationIndex theta_1. Only "
                         "valid with --task regression (classification always uses the single "
                         "--target_column). A record is dropped if ANY of these columns is NaN "
                         "for it, so all targets are evaluated on the exact same sample set. Each "
                         "target gets its own standardization (mean/std from the TRAIN split) and "
                         "its own small readout module off the shared pooled features (see "
                         "MultiTargetHead) -- --head_type still chooses mlp vs. linear for those "
                         "per-target readouts. Per-target losses (each already on a standardized, "
                         "unitless scale) are simply averaged for backprop, so adding more targets "
                         "doesn't change the overall loss magnitude. mae/median_ae/rmse/r2/combined "
                         "in history.csv/test_metrics.json are the average across targets; the "
                         "per-target breakdown is under metrics['per_target'][<column name>] in "
                         "test_metrics.json (and printed each epoch) so you can actually compare "
                         "targets against each other, which is the whole point. Leave unset for "
                         "the original single-target behavior (--target_column alone).")
    p.add_argument("--task", type=str, choices=["regression", "classification"], default="regression")
    p.add_argument("--num_classes", type=int, default=2, help="Only used when --task classification")
    p.add_argument("--class_names", type=str, default=None,
                    help="Only used when --task classification. Comma-separated, explicit class "
                         "order (e.g. 'small,medium,large') -- controls which integer each class "
                         "gets mapped to internally. Doesn't affect model performance (the "
                         "specific integer is arbitrary to the model), but matters for correctly "
                         "reading confusion matrices/reports afterward: alphabetical auto-sorting "
                         "would put 'large' before 'small', not matching the natural small/medium/"
                         "large progression. If omitted, classes are auto-detected from the data "
                         "and sorted alphabetically -- the resulting mapping is always printed "
                         "clearly at startup either way.")
    p.add_argument("--log_transform_target", type=str, nargs="*", default=None,
                    help="Apply log1p to the target(s) before standardization (and expm1 to "
                         "invert predictions back to original units for metrics/checkpointing). "
                         "Recommended whenever a target is heavily right-skewed (e.g. volume, "
                         "area) -- check df[column].skew(); skew > ~1 is a good signal this "
                         "helps. Without it, a few extreme-valued examples can dominate the loss "
                         "and destabilize training. Pass the flag BARE, with nothing after it, "
                         "to log-transform ALL target(s) -- this is the same as the old "
                         "store_true behavior when there was only one --target_column. With "
                         "--target_columns (plural), you can instead name only the specific "
                         "column(s) that actually benefit, e.g. "
                         "--log_transform_target 'Aneurysm volume (V)' AneurysmSurfaceArea -- "
                         "the rest are left untransformed. Not every target benefits: a "
                         "right-skewed size/area/volume measure usually does, but a bounded "
                         "ratio or shape index (aspect ratio, an ellipticity/undulation index) "
                         "typically isn't skewed the same way and log1p may do nothing useful "
                         "or even hurt -- check each candidate's skew rather than assuming. "
                         "Names must match --target_columns/--target_column exactly (quote any "
                         "with spaces or parentheses); a name that doesn't match one of your "
                         "target(s) raises an error rather than silently doing nothing. Omit the "
                         "flag entirely for no log transform at all.")
    p.add_argument(
        "--input_norm",
        choices=["hu", "none"],
        default="hu",
        help="hu: apply the HU window (--norm_hu_min/--norm_hu_max, or whatever the source "
             "run/model dictates). none: pass intensities through unmodified.",
    )

    # Model / baseline
    p.add_argument(
        "--model_type",
        type=str,
        choices=["pretrained", "scratch", "finetuned", "ctfm"],
        default="pretrained",
        help=(
            "pretrained: load a bare AE checkpoint from train_ae.py and fine-tune it. "
            "scratch: use the exact same AE encoder architecture but "
            "randomly initialized and train end-to-end -- the from-scratch baseline. "
            "finetuned: warm-start the encoder from a PREVIOUS finetune.py run's checkpoint "
            "(e.g. a model already fine-tuned for one task, now fine-tuning for a different "
            "one) -- --run_dir points at that previous run's output directory. Only the "
            "encoder's weights are reused; the old task's prediction head is always discarded "
            "and a fresh one is built for the new task. "
            "ctfm: warm-start from CT-FM (project-lighter/ct_fm_feature_extractor on "
            "HuggingFace), a third-party foundation model pretrained on 148,000 CT scans -- "
            "needs the lighter_zoo package and network access on first run (weights are "
            "cached by HuggingFace Hub after that). --norm_hu_min/--norm_hu_max/--normalize "
            "are automatically set to CT-FM's own documented HU window (-1024 to 2048) since "
            "the pretrained weights are calibrated to that exact convention -- see module "
            "docstring for important caveats (patch size isn't officially established for "
            "this model, and this pipeline does not replicate CT-FM's own SPL reorientation "
            "preprocessing step)."
        ),
    )

    # Augmentation for the downstream fine-tuning data (only applied to the
    # TRAIN split, never val). Given how little downstream data there
    # usually is compared to pretraining, this matters more here, not less.
    p.add_argument("--augmentations", type=str, nargs="+",
                    choices=["none", "flip", "affine", "affine_rigid", "noise", "contrast", "smooth"],
                    default=["none"],
                    help="Same augmentation options as train_ae.py. IMPORTANT for regression "
                         "targets that are a physical SIZE measurement (volume, diameter, neck "
                         "width, etc.): use 'affine_rigid', NOT 'affine' -- 'affine' includes a "
                         "+/-5% random scale perturbation that changes the aneurysm's APPARENT "
                         "size in the image without adjusting the (fixed) label to match, "
                         "silently corrupting the image/label correspondence for size-based "
                         "targets specifically. 'affine_rigid' is rotation+translation only, no "
                         "scale -- safe for size regression. Fine for classification, or "
                         "regression targets that aren't a raw size measurement, to use either.")
    p.add_argument("--noise_std", type=float, default=0.02,
                    help="Std-dev for RandGaussianNoise if 'noise' is in --augmentations "
                         "(assumes [0,1]-normalized data, i.e. --normalize hu_window from "
                         "the pretrained run's config)")
    p.add_argument("--translate_vox", type=float, default=4.0,
                    help="Max random translation (voxels, per axis) for affine / affine_rigid, "
                         "same option as train_ae.py's --translate_vox. Default 4 matches this "
                         "script's previous (hardcoded) behavior. Consider a larger value (e.g. "
                         "8, matching a pretraining run that also used 8) if the downstream crops "
                         "aren't perfectly centered on the aneurysm, so the head can't rely on "
                         "'it's always dead center'.")

    # Downstream volume preprocessing
    p.add_argument("--target_spacing_mm", type=float, default=None,
                    help="If set, resample downstream volumes to this isotropic spacing before "
                         "cropping/padding to --patch_size_vox. Leave unset if your downstream "
                         "volumes already share the pretraining patches' spacing.")
    p.add_argument("--patch_size_vox", type=int, default=64,
                    help="Expected cubic input size (voxels per axis) -- must match what the "
                         "encoder was trained on. Volumes are center-cropped or zero-padded "
                         "(in NORMALIZED space, i.e. padded with the value that --norm_hu_min "
                         "maps to) to this size.")

    # Held-out TEST set -- carved out ONCE, deterministically, BEFORE any
    # train/val split or CV fold ever sees the data. Gives a
    # (train + val) + test structure: the n_folds (or single val_split)
    # logic below always runs on whatever remains after the test set is
    # removed, so the test set is identical across every fold/--seed
    # combination and is never leaked into training or model selection.
    # Leave both unset (the default) to disable this and use ALL records
    # for train/val, exactly the previous behavior.
    p.add_argument("--test_prefix", type=str, nargs="+", default=None,
                    help="Every record whose file name STARTS WITH one of these prefixes becomes "
                         "the held-out test set; everything else goes on to --n_folds/--val_split "
                         "as usual. Same convention as train_ae.py's --val_prefix (e.g. a held-out "
                         "acquisition batch or official test cohort marked by ID prefix). Takes "
                         "priority over --test_split if both are given.")
    p.add_argument("--test_split", type=float, default=0.0,
                    help="Fraction of ALL records to hold out as a random FIXED test set (drawn "
                         "once via --seed, before train/val splitting), used when --test_prefix "
                         "isn't given AND --n_folds isn't doing its own rotating test split (see "
                         "--n_folds) -- i.e. this applies to a single --val_split run, or to "
                         "plain --n_folds CV once you've also set --test_prefix/--val_prefix. 0 "
                         "(default): no fixed test set. Test metrics are computed once at the end "
                         "of training, from the SAME best_model.pt used for validation-based "
                         "checkpoint selection -- see test_metrics.json in --output_dir.")

    # Split (of whatever remains after the --test_prefix/--test_split
    # carve-out above)
    p.add_argument("--val_split", type=float, default=0.15,
                    help="Fraction held out for validation via a single random split. Ignored "
                         "when --n_folds > 1 or --val_prefix is set.")
    p.add_argument("--val_prefix", type=str, nargs="+", default=None,
                    help="Use a file-name-encoded split instead of a random --val_split: every "
                         "remaining record whose file name STARTS WITH one of these prefixes "
                         "becomes validation, everything else remaining is train. Same option as "
                         "train_ae.py's --val_prefix (e.g. --val_prefix Ts for BO's Tr<ID>/Ts<ID> "
                         "naming). Takes priority over --val_split and --n_folds if given.")
    p.add_argument("--exclude_prefix", type=str, nargs="+", default=None,
                    help="Drop every remaining record whose file name starts with one of these "
                         "prefixes entirely (from train AND val/folds) -- e.g. to keep a cohort "
                         "out of this run without making it the formal --test_prefix test set. "
                         "Same option as train_ae.py's --exclude_prefix. Applied before "
                         "--val_prefix/--val_split/--n_folds.")
    p.add_argument("--n_folds", type=int, default=0,
                    help="If > 1, use K-FOLD cross-validation instead of a single random "
                         "--val_split. Splits records (after --exclude_prefix) into --n_folds "
                         "roughly-equal chunks (shuffled once via --seed, so every fold uses the "
                         "SAME underlying shuffle -- just different held-out chunks); --fold "
                         "selects which. DEFAULT BEHAVIOR (no --test_prefix/--val_prefix given): "
                         "the TEST set rotates with --fold too -- chunk `fold` is test, chunk "
                         "`(fold+1) %% n_folds` is val, the rest is train (needs --n_folds >= 3) "
                         "-- see split_records_nested_cv's docstring for why this, rather than a "
                         "fixed --test_split reused by every fold, is the default: it uses the "
                         "WHOLE dataset as test exactly once across the n_folds runs instead of "
                         "wasting the same fixed slice in every one, which matters on small "
                         "datasets (e.g. CMHA's ~105 cases). Pass --test_prefix for a FIXED "
                         "external test cohort instead (compatible with any --n_folds, since the "
                         "test set no longer needs to rotate) -- in that case --n_folds does a "
                         "plain 2-way CV (train/val only) among the non-test remainder, and "
                         "--fold selects the val chunk as before. Run this script once per fold "
                         "(0 to n_folds-1), each with its own --output_dir, then aggregate "
                         "results (including the n_folds independent test scores, in the "
                         "rotating case) across folds separately -- this script trains/evaluates "
                         "ONE fold per invocation, it doesn't loop over folds itself. 0 or 1 "
                         "(default): disabled, use --val_split/--val_prefix instead. Ignored if "
                         "--val_prefix is set.")
    p.add_argument("--fold", type=int, default=0,
                    help="Which fold (0-indexed) to hold out. Only used when --n_folds > 1. Holds "
                         "out validation only if a fixed test cohort is also given (--test_prefix), "
                         "otherwise holds out BOTH the rotating test chunk (this fold) and the "
                         "rotating val chunk (the next fold) -- see --n_folds.")
    p.add_argument("--stratify_column", type=str, default=None,
                    help="Stratify the --n_folds split (plain CV or the default rotating "
                         "train/val/test split) by this column instead of a plain unstratified "
                         "shuffle. Read directly from --labels_csv for every surviving record, "
                         "independent of --target_columns/--target_column -- so you can stratify "
                         "by e.g. 'Aneurysm volume (V)' even on a run whose own targets don't "
                         "include volume. Records are sorted by this column (ties broken by a "
                         "--seed-derived random permutation, so exact duplicates don't all land "
                         "in the same fold) and then dealt round-robin into --n_folds chunks -- "
                         "chunk i gets every --n_folds'th record in sorted order -- so each "
                         "fold/chunk ends up with a near-identical distribution of this column "
                         "instead of whatever an unstratified shuffle happens to produce. This "
                         "holds across every fold AND across every config that shares the same "
                         "--stratify_column, --seed, --n_folds and record set, the same guarantee "
                         "the plain unstratified split already gives you (see _kfold_chunks). "
                         "Raises if any surviving record is missing a value for this column, "
                         "since a partial stratification key would make the split silently "
                         "non-reproducible. Default: None (plain unstratified shuffle, unchanged "
                         "behavior).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)

    # Fine-tuning strategy
    p.add_argument("--finetune_mode", type=str, choices=["frozen", "full", "staged"], default="staged",
                    help="frozen: encoder never trains (linear probe). full: encoder trains from "
                         "epoch 0. staged: encoder frozen for --freeze_epochs, then unfrozen "
                         "(generally the most stable option -- lets the randomly-initialized head "
                         "settle before backpropagating into the pretrained weights).")
    p.add_argument("--freeze_epochs", type=int, default=10, help="Only used when --finetune_mode staged")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the prediction head")
    p.add_argument("--encoder_lr", type=float, default=1e-5,
                    help="Learning rate for encoder weights once unfrozen (full/staged modes). "
                         "Kept smaller than --lr by convention -- the pretrained weights should "
                         "move gently, not be overwritten by the downstream task.")
    p.add_argument("--weight_decay", type=float, default=1e-5,
                    help="AdamW weight decay for BOTH the head and the encoder, unless overridden "
                         "by --head_weight_decay / --encoder_weight_decay below. The default "
                         "(1e-5) is kept so existing runs stay reproducible, but it is very low "
                         "for ~1,000 cases: for classification / scratch models try ~1e-4 to "
                         "1e-2 and pick on the validation split.")
    p.add_argument("--head_weight_decay", type=float, default=None,
                    help="Weight decay for the prediction head only (default: --weight_decay). "
                         "This is the knob that matters for frozen-encoder runs, where the head "
                         "is the only trained part.")
    p.add_argument("--encoder_weight_decay", type=float, default=None,
                    help="Weight decay for the encoder only (default: --weight_decay). Also "
                         "applies to the encoder group added at staged unfreezing.")

    # Classification-specific (ignored for --task regression)
    p.add_argument("--positive_class", type=str, default=None,
                    help="Binary classification: the class name AUROC/AUPRC and the 'prob_positive' "
                         "column refer to (e.g. 'ruptured'). Default: the class with index 1. "
                         "NOTE the default index order is ALPHABETICAL unless --class_names is "
                         "given, so 'ruptured'/'unruptured' would make 'unruptured' index 1 -- "
                         "pass --positive_class ruptured (or --class_names unruptured,ruptured). "
                         "AUROC and Brier are the same either way; AUPRC and the saved "
                         "probability column are not. Resolved and saved in config.json "
                         "(positive_class_resolved).")
    p.add_argument("--class_weight", type=str, choices=["none", "balanced"], default="none",
                    help="Classification loss weighting. none (default): plain CrossEntropyLoss. "
                         "balanced: weight each class by N / (K * n_class) using TRAIN-split "
                         "class counts (rare class up-weighted). Counts and weights are saved "
                         "in config.json. Note this shifts predicted probabilities (hurts "
                         "calibration / Brier) while leaving ranking metrics (AUROC) mostly "
                         "unaffected -- recalibrate if you need calibrated probabilities.")
    p.add_argument("--cls_checkpoint_metric", type=str,
                    choices=["auroc", "auprc", "loss", "accuracy"], default="auroc",
                    help="Only used when --task classification: which validation (or train, if "
                         "no val split) quantity selects 'best_model.pt' and drives early "
                         "stopping. auroc (default): threshold-free ranking quality. loss: "
                         "validation cross-entropy (lower is better). accuracy at a fixed 0.5 "
                         "threshold is available but noisy with imbalanced classes. If the "
                         "chosen split has a single class (AUROC undefined) it falls back to "
                         "validation loss, with a warning.")

    # Mask injection -- an ALTERNATIVE (or complement) to using the mask
    # at pooling time via --pool_type masked_avg/dual: feed it directly
    # to the encoder as input instead of (or alongside) the patch.
    p.add_argument("--mask_injection", type=str, choices=["none", "concat", "mask_only"],
                    default="none",
                    help="none (default): mask never touches the encoder's input -- if used at "
                         "all, only via --pool_type masked_avg/dual at the pooling stage. "
                         "concat: patch AND mask stacked as 2 input channels, fed to the "
                         "encoder together -- requires building the encoder with "
                         "--in_channels 2 (mismatched otherwise). mask_only: the mask BECOMES "
                         "the entire input, the real patch is discarded -- encoder stays "
                         "--in_channels 1 (same shape as 'none'), just different content. A "
                         "direct sanity-check ablation: if mask_only predicts nearly as well as "
                         "the real patch, that's informative about how much the model actually "
                         "relies on image content vs. just the known region's size/shape. "
                         "Combining this with --pool_type masked_avg/dual is allowed (the mask "
                         "would then be used in two places at once) but not forced -- decide "
                         "deliberately rather than by default; for a clean comparison against "
                         "existing --pool_type dual runs, pair 'concat'/'mask_only' with "
                         "--pool_type avg instead, so the mask's role is isolated to input "
                         "injection alone.")
    p.add_argument("--mask_suffix", type=str, nargs="+", default=["_mask"],
                    help="Which companion mask file(s) to use -- EVERYWHERE a mask is consumed "
                         "in this script (--pool_type masked_avg/dual AND --mask_injection "
                         "concat/mask_only). Default ['_mask'] (the aneurysm mask) is the exact "
                         "previous behavior, unchanged. Pass '_vessel' instead to use the vessel "
                         "mask exclusively, or '_mask _vessel' for BOTH at once. Multiple "
                         "suffixes are NOT unioned into one blob (that would lose exactly the "
                         "distinction -- 'is this inside the aneurysm or the vessel' -- that "
                         "motivates using more than one in the first place): for pooling, each "
                         "suffix gets its own masked-average-pooled vector, concatenated (see "
                         "PredictionHead._masked_avg_pool); for injection, each suffix becomes "
                         "its own input channel, stacked. --in_channels is computed "
                         "automatically from len(--mask_suffix) when --mask_injection is set -- "
                         "see --in_channels' help. Use --mask_union to merge them into ONE "
                         "channel instead.")
    p.add_argument("--mask_thresholds", type=float, nargs="+", default=None,
                    help="One threshold per --mask_suffix entry (same order). Channel k is "
                         "binarised as (value > t_k) -- STRICT inequality, so 0 means 'any "
                         "non-zero voxel' (use 0 for IA-connected '_vesselness' maps, where "
                         "every non-zero voxel is vessel). Applied right after crop/pad, before "
                         "--mask_dilate_mm / --mask_shape / --mask_union and before "
                         "augmentation. Default (omitted): the previous behaviour -- values "
                         "are only clipped to [0,1], NOT thresholded (identical for 0/1 '_mask' "
                         "files; a continuous '_vesselness' would stay continuous).")
    p.add_argument("--mask_union", action="store_true",
                    help="Merge all --mask_suffix channels (after --mask_thresholds / "
                         "--mask_dilate_mm / --mask_shape) into ONE channel by voxel-wise max "
                         "(= logical OR for binary channels), e.g. --mask_suffix _mask "
                         "_vesselness --mask_union -> one IA+vessel geometry channel. Applies "
                         "everywhere the mask channels are used: the --mask_injection input "
                         "(mask_only -> 1 input channel, concat -> 2) AND the --pool_type "
                         "masked_avg/dual pooling mask (one pooled vector). Done before "
                         "augmentation. To include the vessel in the --context_ablation region, "
                         "list it in --context_mask_suffix instead (that region is always the "
                         "union of the listed masks).")
    p.add_argument("--mask_shape", type=str, choices=["mask", "sphere"], default="mask",
                    help="Only with --mask_injection mask_only. mask (default): the mask "
                         "channels as loaded. sphere: the FIRST --mask_suffix channel (must be "
                         "the IA mask, normally '_mask') is replaced by a binary BALL: centre "
                         "and radius of the minimum enclosing sphere of the IA voxels, "
                         "radius_total = R_enclosing + 0.5*voxel + --context_radius_mm (the "
                         "SAME margin flag and formula as --context_region sphere, so "
                         "'--mask_shape sphere --context_radius_mm 2' is exactly the hidden "
                         "ball of '--context_ablation hide --context_region sphere "
                         "--context_radius_mm 2'). --context_radius_mm is required (use 0 for "
                         "no margin); --mask_dilate_mm must not also target that channel. The "
                         "model then sees only the IA's size + position. Other channels (e.g. "
                         "_vesselness) are kept, and --mask_union is applied afterwards. "
                         "Computed from the un-augmented mask (cached per case) and warped by "
                         "augmentation like any mask channel.")
    p.add_argument("--mask_dilate_mm", type=float, default=0.0,
                    help="Dilate the mask(s) listed in --mask_dilate_suffix by this many mm "
                         "(default 0 = off) wherever finetune.py consumes them as masks "
                         "(--mask_injection concat/mask_only AND --pool_type masked_avg/dual), "
                         "using the same distance-transform rule as --context_ablation: "
                         "dilated = (EDT of mask==0, in mm) <= r, i.e. the aneurysm plus a "
                         "r-mm shell. The result is a hard 0/1 mask. Applied on the fly, so "
                         "it also works for external sets with no extra files. NOT applied to "
                         "the --context_ablation mask (that always uses the raw mask, so "
                         "context radii keep their meaning). Typical use -- the control for "
                         "--context_ablation hide r: --mask_injection mask_only --mask_suffix "
                         "_mask --mask_dilate_mm r feeds exactly the shape of the hidden hole "
                         "(the complement of the hide-r keep-region), with no CTA content.")
    p.add_argument("--mask_dilate_suffix", type=str, nargs="+", default=["_mask"],
                    help="Which --mask_suffix entries --mask_dilate_mm applies to (default "
                         "['_mask'], the aneurysm mask). Other suffixes (e.g. '_vessel') are "
                         "left untouched. Soft maps such as '_vesselness' would be binarized "
                         "(> 0.5) if listed here -- don't.")
    p.add_argument("--mask_dilate_spacing_mm", type=float, default=None,
                    help="Isotropic voxel size (mm) for --mask_dilate_mm. Default: "
                         "--context_spacing_mm if set, else --target_spacing_mm if set, else "
                         "0.5. The resolved value is saved in config.json.")
    p.add_argument("--in_channels", type=int, default=1,
                    help="Encoder input channel count. Only used when --model_type scratch "
                         "(pretrained/finetuned/ctfm encoders have a FIXED input shape from "
                         "their own checkpoint/architecture -- this has no effect there). "
                         "Auto-computed when left at the default of 1: --mask_injection concat "
                         "sets it to 1 + len(--mask_suffix) (patch plus one channel per mask); "
                         "mask_only sets it to len(--mask_suffix) (no patch channel at all). "
                         "Only override this manually for an unusual case outside the three "
                         "--mask_injection modes.")

    # Context ablation (which part of the CTA patch the model may see)
    p.add_argument("--context_ablation", type=str, choices=["none", "keep", "hide"], default="none",
                    help="Spatial context ablation of the CTA INPUT, defined by each voxel's "
                         "distance in mm from the aneurysm mask surface (dist = EDT of "
                         "mask==0, so dist is 0 inside the aneurysm). Applied identically to "
                         "train, val, test AND any external set (it is saved in config.json and "
                         "eval_finetune.py / the analyze scripts re-apply it from there). "
                         "none (default): no ablation. keep: keep voxels with dist <= "
                         "--context_radius_mm, replace the rest by the fill value (r=0 -> "
                         "aneurysm only; larger r adds surroundings). hide: replace voxels with "
                         "dist <= --context_radius_mm by the fill value, keep the rest "
                         "(surroundings only). Applied LAST (after spatial and intensity "
                         "augmentation; the keep-region is warped together with the image, so "
                         "it stays exactly aligned and noise never leaks into the fill). "
                         "Needs the aneurysm mask file (--context_mask_suffix) for EVERY "
                         "record -- missing/empty masks are an error, never a silent "
                         "fallback. Incompatible with --mask_injection mask_only (the CTA is "
                         "discarded there). With concat, only the CTA channel is ablated; the "
                         "injected mask channel still shows the aneurysm. NOTE: the fill/"
                         "non-fill boundary itself outlines the mask (keep) or its dilation "
                         "(hide), so shape information is never fully removed.")
    p.add_argument("--context_radius_mm", type=float, default=None,
                    help="Radius/margin r in mm for --context_ablation keep/hide (required for "
                         "them) and for --mask_shape sphere. Typical: keep 0, 2, 5, 10; hide 2 "
                         "(optionally 5). With --context_region mask it is the EDT distance "
                         "threshold; with --context_region sphere / --mask_shape sphere it is "
                         "the margin added to the enclosing-sphere radius.")
    p.add_argument("--context_region", type=str, choices=["mask", "sphere"], default="mask",
                    help="Shape of the --context_ablation region. mask (default, previous "
                         "behaviour): voxels within --context_radius_mm (EDT, mm) of the "
                         "--context_mask_suffix mask(s). sphere: a BALL whose centre and radius "
                         "are the minimum enclosing sphere of the IA mask voxel centres (in "
                         "mm; computed on the convex-hull vertices, Welzl + SLSQP polish, "
                         "every IA voxel centre guaranteed inside), radius_total = R_enclosing "
                         "+ 0.5*voxel + --context_radius_mm. keep -> keep the ball; hide -> "
                         "fill the ball. Same spacing (--context_spacing_mm), same pipeline "
                         "position as the mask region (computed un-augmented, cached per case, "
                         "warped with the image, filled last). Needs a single "
                         "--context_mask_suffix (the IA mask); add other regions (e.g. the "
                         "vessel) with --context_sphere_add_suffix.")
    p.add_argument("--context_mask_suffix", type=str, nargs="+", default=["_mask"],
                    help="Companion file(s) whose foreground defines the --context_ablation "
                         "region (default '_mask'). Several suffixes are UNIONED into one "
                         "region, e.g. '_mask _vesselness' -> distances are measured from the "
                         "IA+vessel geometry. Each is binarised with --context_mask_thresholds.")
    p.add_argument("--context_mask_thresholds", type=float, nargs="+", default=None,
                    help="One threshold per --context_mask_suffix entry; binarised as "
                         "(value > t), strict. Default: 0.5 for every entry (the previous "
                         "behaviour). Use 0 for IA-connected '_vesselness' maps.")
    p.add_argument("--context_sphere_add_suffix", type=str, nargs="+", default=None,
                    help="Only with --context_region sphere. Companion file(s) (e.g. "
                         "'_vesselness') UNIONED with the enclosing ball to form the keep/hide "
                         "region: region = ball(IA) OR dilate(add mask). The ball is still "
                         "fitted to the IA mask only. Default: off (ball only).")
    p.add_argument("--context_sphere_add_thresholds", type=float, nargs="+", default=None,
                    help="One threshold per --context_sphere_add_suffix entry; binarised as "
                         "(value > t), strict. Default 0.5 each; use 0 for '_vesselness'.")
    p.add_argument("--context_sphere_add_dilate_mm", type=float, default=0.0,
                    help="Dilate the --context_sphere_add_suffix region by this many mm (EDT, "
                         "--context_spacing_mm) before the union, e.g. 1 to cover the "
                         "partial-volume rim of the vessel lumen. Default 0.")
    p.add_argument("--context_spacing_mm", type=float, default=None,
                    help="Isotropic voxel size in mm used for the distance transform. Default: "
                         "--target_spacing_mm if that is set, else 0.5 (the spacing of the "
                         "*_05_* patch sets; .npy patches carry no spacing metadata, so set this "
                         "yourself if yours differ). The RESOLVED value is saved in config.json.")
    p.add_argument("--context_fill", type=str, default="pad",
                    help="Value written into ablated voxels, in the model's INPUT space (i.e. "
                         "after HU windowing): 'pad' (default) = the same background value used "
                         "for crop/pad (0.0 with --input_norm hu, the patch minimum with "
                         "--input_norm none), or a number.")

    # Head architecture
    p.add_argument("--pool_type", type=str,
                    choices=["avg", "masked_avg", "dual"],
                    default="avg",
                    help="How to collapse the encoder's spatial latent to a vector before the head. "
                         "masked_avg: pool weighted by the real segmentation mask (resized to the "
                         "latent's spatial resolution), focused on the aneurysm itself -- but "
                         "explicitly discards direct signal from surrounding vessel/tissue latent "
                         "locations (only whatever leaked in via the encoder's own convolutional "
                         "receptive field survives). dual: concatenates masked_avg (aneurysm-"
                         "focused) with plain global average pooling (whole-patch context) before "
                         "the head, so nothing is discarded -- the head's learned weights decide "
                         "how much to rely on each, rather than a fixed compromise. Both require a "
                         "'<stem>_mask' companion file next to each patch (same convention as "
                         "extract_bo_original_dataset.py); gracefully degrade to plain average "
                         "pooling (with a printed warning) for any patch missing one -- note "
                         "this is ONLY for pooling; a missing mask is a hard error for "
                         "--mask_injection concat/mask_only and --context_ablation. For "
                         "experiments where every case should be treated identically, use "
                         "--pool_type avg.")
    p.add_argument("--head_type", type=str, choices=["mlp", "linear"], default="mlp",
                    help="mlp (default): Linear -> ReLU -> Dropout -> Linear, using "
                         "--head_hidden_dim/--dropout. linear: a single Linear layer straight "
                         "from the pooled vector to the output, no hidden layer, no "
                         "nonlinearity, no dropout (--head_hidden_dim/--dropout are then ignored "
                         "entirely). Useful for two comparisons: interpretability (linear "
                         "weights map directly to each pooled channel's contribution, no ReLU-"
                         "induced mixing to reason through) and performance (when the encoder is "
                         "fine-tuned end-to-end, a hidden layer's marginal benefit over a linear "
                         "readout is often small -- worth testing directly rather than assuming).")
    p.add_argument("--head_hidden_dim", type=int, default=128,
                    help="Only used when --head_type mlp.")
    p.add_argument("--dropout", type=float, default=0.2, help="Only used when --head_type mlp.")
    p.add_argument("--loss", type=str, choices=["mse", "mae", "huber"], default="mse",
                    help="Only used when --task regression")
    p.add_argument(
        "--huber_beta",
        type=float,
        default=0.5,
        help="Huber transition point in standardized target units"
    )

    # Optimization
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--amp_dtype", type=str, choices=["bf16", "fp16", "none"], default="bf16")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Output
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_every", type=int, default=25)
    p.add_argument("--checkpoint_metric", type=str, choices=["mae", "median_ae", "combined"], default="mae",
                    help="Only used when --task regression. Which validation (or train, if no "
                         "val split) metric selects 'best_model.pt'. mae: mean absolute error "
                         "(default). median_ae: median absolute error -- robust to a handful of "
                         "outlier-heavy predictions dominating the selection, worth trying if "
                         "your target has a long tail (e.g. volume) and you want the checkpoint "
                         "that's most reliably good on TYPICAL cases rather than one that "
                         "happens to do best on average including the tail. combined: mae and "
                         "median_ae EACH normalized by the train set's own mean(|target|)/"
                         "median(|target|) respectively (giving two unitless relative-error "
                         "fractions, comparable to each other despite mae typically running "
                         "larger in raw units for a skewed target), then averaged -- selects a "
                         "checkpoint that's good on BOTH average and typical-case performance "
                         "simultaneously, rather than optimizing either one in isolation.")
    p.add_argument("--early_stopping_patience", type=int, default=0,
                    help="Stop training if the monitored val metric doesn't improve for this "
                         "many epochs (0 = disabled, run all --epochs). Given how few epochs it "
                         "often takes to overfit with a small dataset, worth setting this rather "
                         "than eyeballing history.csv after the fact -- e.g. 15-20.")

    # Auxiliary targets (multi-task): the encoder additionally regresses label-free aneurysm
    # descriptors (e.g. radiomics shape / intensity features) through a separate linear head
    # on the SAME pooled features. Training-only: the rupture model, best_model.pt and every
    # evaluation script are unchanged (the aux head is saved separately as aux_head.pt).
    p.add_argument("--aux_csv", type=str, default=None,
                    help="CSV with one row per case and the auxiliary target columns "
                         "(e.g. radiomics_features.py output)")
    p.add_argument("--aux_id_column", type=str, default="case_id",
                    help="id column of --aux_csv (matched to the patch file name)")
    p.add_argument("--aux_columns", type=str, nargs="+", default=None,
                    help="auxiliary target columns of --aux_csv")
    p.add_argument("--aux_log_columns", type=str, nargs="*", default=[],
                    help="subset of --aux_columns to log1p-transform before standardisation "
                         "(sizes, volumes)")
    p.add_argument("--aux_weight", type=float, default=0.0,
                    help="loss = CE + aux_weight * mean squared error of the standardised aux "
                         "targets (0 = off). Standardisation uses the TRAIN split only; missing "
                         "values are ignored in the loss.")

    args = p.parse_args()
    if args.aux_weight > 0:
        if args.task != "classification":
            raise ValueError("--aux_weight > 0 is only supported with --task classification")
        if not args.aux_csv or not args.aux_columns:
            raise ValueError("--aux_weight > 0 needs --aux_csv and --aux_columns")
        bad = set(args.aux_log_columns) - set(args.aux_columns)
        if bad:
            raise ValueError(f"--aux_log_columns {sorted(bad)} are not in --aux_columns")
    if args.target_columns is not None:
        if args.task != "regression":
            raise ValueError(f"--target_columns is only valid with --task regression "
                              f"(multi-target classification isn't supported by this script) -- "
                              f"got --task {args.task!r}. Use --target_column (singular) for "
                              f"classification.")
        if len(set(args.target_columns)) != len(args.target_columns):
            raise ValueError(f"--target_columns has duplicate entries: {args.target_columns}")
    return args