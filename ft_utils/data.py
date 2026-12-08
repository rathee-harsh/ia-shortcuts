"""
Records, labels, splits, datasets and dataloaders: build_records (CSV <-> patch
matching, class encoding), the train/val/test/CV split logic, DownstreamDataset
(per-sample pipeline: preprocess -> region/mask channels -> joint spatial
augmentation -> intensity augmentation -> context fill -> input assembly) and
build_dataloaders.

Part of the ft_utils package used by finetune.py.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ft_utils.masks import (
    apply_context_keep,
    compute_context_keep,
    context_ablation_active,
    load_mask_channels,
    report_region_stats,
    resolve_context_fill,
    validate_context_masks,
    validate_injection_masks,
)
from ft_utils.preprocess import get_named_mask_path, load_and_preprocess
from train_ae import (
    _worker_init_fn,
    build_intensity_transforms,
    build_spatial_transforms,
    is_companion_file,
)

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

class DownstreamDataset(Dataset):
    def __init__(self, records, cfg, args, spatial_transform=None, intensity_transform=None, aux=None):
        """records: list of (nii_path, target_value) tuples. Transforms are
        only ever passed for the TRAIN split -- val should stay
        deterministic (see build_dataloaders).

        aux: optional {case_id: float32 array (n_aux,)} of STANDARDISED auxiliary targets
        (NaN = missing), see load_aux_targets. Only build_dataloaders passes it, and only for
        --aux_weight > 0; then __getitem__ returns (x, mask, y, aux) instead of (x, mask, y).
        Every other caller (evaluation, Grad-CAM, feature extraction) leaves it None and gets
        the unchanged 3-tuple."""
        self.records = records
        self.cfg = cfg
        self.args = args
        self.spatial_transform = spatial_transform
        self.intensity_transform = intensity_transform
        self.aux = aux
        self.n_aux = len(next(iter(aux.values()))) if aux else 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, target = self.records[idx]
        arr = load_and_preprocess(path, self.cfg, self.args)

        # Context ablation: the keep-region is computed here (from the real,
        # un-augmented aneurysm mask, in mm) and then WARPED WITH the image by
        # the spatial augmentation; the fill itself is applied last, after
        # intensity augmentation (see --context_ablation).
        ctx_keep = None
        if context_ablation_active(self.args):
            ctx_fill = resolve_context_fill(arr, self.args)
            ctx_keep = compute_context_keep(path, self.args).astype(np.float32)  # EDT or sphere

        # BUG-FREE BY DESIGN: mask_injection and --pool_type's masked_avg/
        # dual are independent, orthogonal mechanisms -- either can need
        # the real mask(s), so the gate below checks BOTH rather than only
        # --pool_type as before. Combining them (e.g. --mask_injection
        # concat WITH --pool_type dual) is allowed, not forced either way
        # -- see --mask_injection's CLI help for why that might or might
        # not make sense to test.
        mask_injection = getattr(self.args, "mask_injection", "none")
        # One array per --mask_suffix entry (or ONE with --mask_union), after
        # --mask_thresholds / --mask_dilate_mm / --mask_shape -- see load_mask_channels.
        masks = load_mask_channels(path, self.args, arr, self.args.pool_type)

        if self.spatial_transform is not None:
            # Stack image + ALL mask channels together so any spatial
            # (flip/affine) augmentation is applied IDENTICALLY to every
            # one of them -- same joint-augmentation approach as
            # train_ae.py's spatial_weight handling, for the same reason:
            # a mask transformed separately (or not at all) would drift
            # out of alignment with the image.
            n_m = len(masks)
            stacked = np.stack([arr] + masks + ([ctx_keep] if ctx_keep is not None else []), axis=0)
            stacked = np.asarray(self.spatial_transform(stacked))  # (1 + n_masks [+1], D, H, W)
            arr = stacked[0]
            masks = [stacked[1 + i] for i in range(n_m)]
            if ctx_keep is not None:
                ctx_keep = stacked[1 + n_m]

        arr = arr[np.newaxis, ...]  # (1, D, H, W)
        if self.intensity_transform is not None:
            arr = np.asarray(self.intensity_transform(arr))  # masks never touched by intensity aug
        if ctx_keep is not None:
            arr = apply_context_keep(arr, ctx_keep, ctx_fill)  # AFTER all augmentation

        mask_channel = np.stack(masks, axis=0)  # (n_masks, D, H, W) -- always built, regardless
        # of mask_injection, since masked_avg/dual pooling downstream needs it independently.

        # The actual model INPUT, built according to --mask_injection:
        #   none (default): patch alone, exactly the previous behavior --
        #     mask(s) (if used at all) only affect POOLING.
        #   concat: patch AND all mask channels stacked -- (1 + n_masks)
        #     input channels total. The encoder must be built with
        #     --in_channels (1 + len(--mask_suffix)) (see build_model in
        #     train_ae.py) or this will fail with a shape mismatch.
        #   mask_only: all mask channels BECOME the entire input, patch
        #     discarded entirely -- n_masks input channels, no patch
        #     channel at all. A sanity-check ablation: if the mask(s)
        #     alone predict nearly as well as the real patch, that's
        #     directly informative about how much the model actually
        #     relies on image content vs. just the known region's
        #     size/shape.
        if mask_injection == "concat":
            x = np.concatenate([arr, mask_channel], axis=0)  # (1 + n_masks, D, H, W)
        elif mask_injection == "mask_only":
            x = mask_channel  # (n_masks, D, H, W)
        else:
            x = arr  # (1, D, H, W)

        x = torch.as_tensor(x, dtype=torch.float32)
        mask_t = torch.as_tensor(mask_channel, dtype=torch.float32)

        if self.args.task == "classification":
            y = torch.as_tensor(int(target), dtype=torch.long)
        elif isinstance(target, np.ndarray):
            # Multi-target regression (build_records packs one np.ndarray of
            # shape (n_targets,) per record when --target_columns is set) --
            # collated by DataLoader into (B, n_targets), matching the model
            # head's (B, n_targets) output. Kept as a separate branch rather
            # than folding into float(target) below: float() on a
            # multi-element array raises, and we want the multi-target shape
            # preserved even for a --target_columns of length 1.
            y = torch.as_tensor(target, dtype=torch.float32)
        else:
            y = torch.as_tensor(float(target), dtype=torch.float32)
        if self.aux is not None:
            a = self.aux.get(record_case_id(path))
            a = np.full(self.n_aux, np.nan, np.float32) if a is None else a
            return x, mask_t, y, torch.tensor(a, dtype=torch.float32)        # copy, never a view
        return x, mask_t, y


def resolve_class_names(args):
    """Determines the classification class_names mapping EARLY -- from the
    labels CSV alone, independent of which files actually exist in
    --data_dir (that matching happens later, in build_records). This must
    run BEFORE config.json gets saved in main(): the mapping needs to
    actually be captured in the self-contained config, not computed too
    late to be recorded (this was a real bug -- config.json was being
    written ~80 lines before build_records() ever ran, so
    class_names_resolved was always None in the saved config despite
    being set correctly on the in-memory args object).

    If --class_names gives an explicit order, uses that (important since
    the SPECIFIC integer assigned to each class doesn't affect model
    performance at all, but matters a lot for correctly reading confusion
    matrices/reports afterward -- alphabetical sorting would put "large"
    before "small", which doesn't match the natural small/medium/large
    progression). Otherwise auto-detects and sorts alphabetically,
    printing the resulting mapping either way so it's never ambiguous
    which integer means what.
    """
    df = pd.read_csv(args.labels_csv)
    unique_raw = sorted(set(str(v) for v in df[args.target_column].dropna().unique()))

    if getattr(args, "class_names", None) is not None:
        name_list = [c.strip() for c in args.class_names.split(",")]
        missing_in_data = set(name_list) - set(unique_raw)
        extra_in_data = set(unique_raw) - set(name_list)
        if missing_in_data:
            raise ValueError(f"--class_names includes {missing_in_data} which never appear in "
                              f"{args.labels_csv} (found: {unique_raw})")
        if extra_in_data:
            raise ValueError(f"{args.labels_csv} contains classes {extra_in_data} not listed in "
                              f"--class_names ({name_list}) -- add them explicitly to control "
                              f"ordering, or omit --class_names to auto-detect and sort "
                              f"alphabetically.")
    else:
        name_list = unique_raw

    if len(name_list) != args.num_classes:
        raise ValueError(
            f"--num_classes {args.num_classes} doesn't match the {len(name_list)} distinct "
            f"classes actually found in {args.labels_csv} ({name_list}). Fix --num_classes, or "
            f"check --target_column/--class_names."
        )

    label_to_idx = {name: i for i, name in enumerate(name_list)}
    print(f"[classification] class -> index mapping: {label_to_idx}")

    return name_list


def apply_classification_labels(records, class_names):
    """Converts each record's raw target (a string like 'small'/'medium'/
    'large', or anything else non-numeric) into its 0-indexed integer class
    label, using the ALREADY-RESOLVED class_names order (see
    resolve_class_names, called earlier in main() so the mapping is
    captured in config.json before this ever runs). BEFORE this fix,
    DownstreamDataset's int(target) would crash on any non-numeric label --
    this is exactly what happened: int('large') has no valid conversion.
    """
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    encoded_records = []
    for path, target in records:
        key = str(target)
        if key not in label_to_idx:
            raise ValueError(f"Label {key!r} for {path} isn't one of the resolved classes "
                              f"{class_names} -- data/label mismatch?")
        encoded_records.append((path, label_to_idx[key]))
    return encoded_records


def build_records(args):
    df = pd.read_csv(args.labels_csv)
    df[args.id_column] = df[args.id_column].astype(str)

    # Multi-target mode (--target_columns, plural) only ever applies to
    # regression -- classification's build path (apply_classification_labels
    # etc.) is single-column by construction. getattr with a None default
    # means callers whose args namespace predates this flag entirely (e.g.
    # an OLD finetune run's config.json loaded as a SimpleNamespace by
    # eval_finetune.py) silently take the single-target path exactly as before --
    # this function's return type/shape for that case is UNCHANGED.
    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))

    if multi_target:
        target_cols = list(args.target_columns)
        missing_cols = [c for c in target_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"--target_columns {missing_cols} not found in {args.labels_csv} "
                              f"(available columns: {list(df.columns)})")
        # One np.ndarray of shape (n_targets,) per id, row-aligned to
        # target_cols -- NaN entries are checked per-record below so a
        # record missing just one of several targets is dropped entirely
        # (every target is then guaranteed to be evaluated on the same
        # sample set, which matters for comparing targets against each
        # other, the whole point of --target_columns).
        target_matrix = df[target_cols].to_numpy(dtype=np.float64)
        id_to_target = dict(zip(df[args.id_column], target_matrix))
    else:
        id_to_target = dict(zip(df[args.id_column], df[args.target_column]))

    # Exclude ALL companion files -- not just '_mask' -- from the candidate
    # patch list. extract_bo_original_dataset.py/prepare_cmha_data.py save
    # image and mask/vessel/vesselness/axis patches side by side in the
    # same directory (same convention train_ae.py's split_files() already
    # accounts for via is_companion_file()). This used to only exclude
    # '_mask.npy'/'_mask.nii.gz', which was a real bug once BO patches
    # started shipping '_vesselness.npy' files alongside '_mask.npy': every
    # vesselness file was treated as its own candidate patch, failed the
    # label lookup (e.g. "Tr0001_vesselness" isn't a real id), and doubled
    # the "matched X / Y" denominator with a wall of spurious "missing
    # label" warnings for HALF your files -- alarming, and not what's
    # actually wrong (the real 1462 patches all still matched correctly;
    # this cost you a confusing log and wasted glob/stat work, not bad
    # data). is_companion_file() covers _mask/_vessel/_vesselness[_v2]/
    # _axis/_artery via the same regex train_ae.py uses, and
    # extra_suffixes=args.mask_suffix additionally covers any custom
    # --mask_suffix that regex wouldn't otherwise recognize.
    data_files = sorted(
        f for f in (
            glob.glob(os.path.join(args.data_dir, "*.npy")) +
            glob.glob(os.path.join(args.data_dir, "*.nii.gz"))
        )
        if not is_companion_file(f, extra_suffixes=getattr(args, "mask_suffix", ["_mask"]))
    )
    if len(data_files) == 0:
        raise RuntimeError(f"No .npy or .nii.gz files found in {args.data_dir}")

    records, missing = [], []
    for path in data_files:
        stem = os.path.basename(path)
        stem = stem[:-len(".npy")] if stem.endswith(".npy") else stem[:-len(".nii.gz")]
        if stem not in id_to_target:
            missing.append(stem)
            continue
        target = id_to_target[stem]
        if multi_target:
            if np.isnan(target).any():
                missing.append(stem)
                continue
        elif pd.isna(target):
            missing.append(stem)
            continue
        records.append((path, target))

    print(f"Matched {len(records)} / {len(data_files)} volumes to a label in {args.labels_csv}"
          + (f" (all {len(target_cols)} of --target_columns {target_cols} non-NaN)" if multi_target else ""))
    if len(missing) > 0:
        print(f"[WARN] {len(missing)} files had no matching/valid label and were skipped "
              f"(e.g. {missing[:5]})")

    if args.task == "classification":
        # class_names_resolved MUST already be set by resolve_class_names(),
        # called early in main() before config.json was saved -- not
        # computed here (see resolve_class_names' docstring for why that
        # ordering matters).
        records = apply_classification_labels(records, args.class_names_resolved)

    # Checks the ACTUAL --mask_suffix list (default ['_mask']), not a
    # hardcoded '_mask' -- checking only '_mask' would silently report the
    # wrong count/warning for any run using e.g. --mask_suffix _vessel or
    # --mask_suffix _mask _vessel (multiple suffixes), even though
    # DownstreamDataset.__getitem__ itself already loads the right files
    # per-suffix. A record counts as "has mask" here only if EVERY
    # requested suffix is present -- matching what pool_type masked_avg/
    # dual actually need (each missing suffix degrades that one channel to
    # an all-ones fallback independently, but this top-line count is about
    # whether the run has full mask coverage or is silently degrading).
    mask_suffixes = getattr(args, "mask_suffix", ["_mask"])
    n_with_mask = sum(
        1 for path, _target in records
        if all(os.path.exists(get_named_mask_path(path, suffix)) for suffix in mask_suffixes)
    )
    print(f"{n_with_mask} / {len(records)} matched patches have a companion "
          f"{'/'.join(mask_suffixes)} file "
          f"({'--pool_type ' + args.pool_type + ' will use them' if args.pool_type in ('masked_avg', 'dual') else 'not used since --pool_type is ' + args.pool_type})")
    if args.pool_type in ("masked_avg", "dual") and n_with_mask < len(records):
        print(f"[WARN] {len(records) - n_with_mask} patches are missing at least one of "
              f"{mask_suffixes} -- those mask channel(s) will silently fall back to plain "
              f"average pooling for this run (see DownstreamDataset). Check your extraction "
              f"if that is not expected.")

    return records


def _load_stratify_values(records, args):
    """Reads args.stratify_column from args.labels_csv for exactly the records
    build_records() kept, in the SAME order as `records`, independent of
    --target_columns/--target_column (so stratifying by e.g. volume works even for a
    run whose own targets don't include volume at all -- e.g. a sparse-AE sweep that's
    only predicting a different subset). Mirrors build_records()'s own id_column/stem
    handling exactly so the two can't drift apart. Raises if the column is missing or
    NaN for any surviving record, since a partial/undefined stratification key would
    make the split non-reproducible across runs that DO vs DON'T happen to hit the gap
    -- silently falling back to an unstratified shuffle for just those records would be
    a much worse failure mode than erroring loudly up front.

    Returns a float64 np.ndarray, shape (len(records),), aligned 1:1 with `records`.
    """
    df = pd.read_csv(args.labels_csv)
    df[args.id_column] = df[args.id_column].astype(str)
    if args.stratify_column not in df.columns:
        raise ValueError(f"--stratify_column {args.stratify_column!r} not found in "
                          f"{args.labels_csv} (available columns: {list(df.columns)})")
    id_to_value = dict(zip(df[args.id_column], df[args.stratify_column]))

    values = []
    for path, _target in records:
        stem = os.path.basename(path)
        stem = stem[:-len(".npy")] if stem.endswith(".npy") else stem[:-len(".nii.gz")]
        if stem not in id_to_value or pd.isna(id_to_value[stem]):
            raise ValueError(
                f"--stratify_column {args.stratify_column!r} is missing/NaN for record "
                f"{stem!r}, which survived build_records()'s own target-NaN filtering -- "
                f"stratification needs a value for every record that's actually going "
                f"into a fold. Either fill in this value in {args.labels_csv}, or stratify "
                f"by a different column that's populated for every record you're training on."
            )
        values.append(float(id_to_value[stem]))
    return np.array(values, dtype=np.float64)


def _split_off_prefix(records, prefixes):
    """(remaining, matched) -- every record whose file BASENAME starts with one of
    `prefixes` goes to `matched`, everything else stays in `remaining`, both in their
    original relative order (so a later seeded shuffle over `remaining` is unaffected by
    this filtering step, same reasoning as train_ae.py's split_files() prefix handling)."""
    prefixes = tuple(prefixes)
    matched = [r for r in records if os.path.basename(r[0]).startswith(prefixes)]
    remaining = [r for r in records if not os.path.basename(r[0]).startswith(prefixes)]
    return remaining, matched


def split_off_test(records, args):
    """Carves the held-out TEST set out of `records` ONCE, deterministically, before any
    train/val split or CV fold ever sees the data -- giving a (train + val) + test
    structure where the test set is identical across every --fold/--n_folds/--val_split
    combination for a given --seed, and is never touched by fold rotation or model
    selection. Returns (remaining_records, test_records); test_records is [] if neither
    --test_prefix nor --test_split is set (the default -- previous behavior, all records
    go on to train/val).

    --test_prefix (e.g. an official held-out cohort marked by ID prefix, same convention
    as train_ae.py's --val_prefix) takes priority over --test_split if both are given.
    --test_split draws a random fraction via the same --seed used everywhere else in this
    file, from a permutation of ALL records -- independent of --n_folds/--fold, so it
    doesn't shift around as you sweep folds.

    Shared between finetune.py (used during training) and evaluate.py (used to
    reconstruct the SAME test set at eval time) -- see split_records_cv's docstring for
    why keeping split logic in exactly one place matters here.
    """
    if args.test_prefix:
        remaining, test_records = _split_off_prefix(records, args.test_prefix)
        if len(test_records) == 0:
            raise RuntimeError(f"--test_prefix {args.test_prefix} matched 0 / {len(records)} records")
        print(f"[test split] by prefix {list(args.test_prefix)}: {len(test_records)} test, "
              f"{len(remaining)} remain for train/val")
        return remaining, test_records

    if args.test_split and args.test_split > 0:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(records))
        n_test = int(round(len(records) * args.test_split))
        test_idx = perm[:n_test]
        remain_idx = np.sort(perm[n_test:])  # sorted back to original order -- see _split_off_prefix
        test_records = [records[i] for i in test_idx]
        remaining = [records[i] for i in remain_idx]
        print(f"[test split] --test_split {args.test_split}: {len(test_records)} test, "
              f"{len(remaining)} remain for train/val")
        return remaining, test_records

    return records, []


def _kfold_chunks(n, seed, n_folds, stratify_values=None):
    """Partitions range(n) into n_folds roughly-equal, non-overlapping index chunks. The
    single shared partitioning both split_records_cv (2-way: one chunk val, rest train)
    and split_records_nested_cv (3-way: one chunk test, another val, rest train) build
    on -- so chunk `i` always means the exact same records regardless of which of the two
    is used. Kept in exactly ONE place deliberately, given how many bugs in this pipeline
    have come from independently reimplementing the same splitting logic and drifting out
    of sync (also shared with evaluate.py, which needs to reconstruct the SAME split at
    eval time).

    stratify_values=None (default, unchanged behavior): ONE seeded shuffle, sliced into
    contiguous chunks (any remainder distributed across the first few chunks so no chunk
    is more than one record larger than another).

    stratify_values given (shape (n,), e.g. aneurysm volume): instead of a plain shuffle,
    records are sorted by this value (ties broken by a --seed-derived random permutation,
    so exact duplicates don't deterministically pile into the same chunk every time) and
    then dealt round-robin into n_folds chunks -- chunk i gets sorted-ranks i, i+n_folds,
    i+2*n_folds, .... This gives every chunk a near-identical distribution of
    stratify_values (e.g. every fold's test set spans the same range of aneurysm sizes
    instead of one fold randomly drawing more large aneurysms than another), while
    keeping the same remainder-handling property as the unstratified path (the first
    n % n_folds chunks get exactly one more record than the rest, since
    order[i::n_folds] for i < n % n_folds is one element longer)."""
    rng = np.random.default_rng(seed)
    if stratify_values is None:
        perm = rng.permutation(n)
        fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
        fold_sizes[: n % n_folds] += 1
        boundaries = np.cumsum(fold_sizes)
        starts = np.concatenate(([0], boundaries[:-1]))
        return [perm[s:e] for s, e in zip(starts, boundaries)]

    stratify_values = np.asarray(stratify_values, dtype=np.float64)
    if stratify_values.shape != (n,):
        raise ValueError(f"stratify_values must have shape ({n},), got {stratify_values.shape}")
    tiebreak = rng.permutation(n)
    order = np.lexsort((tiebreak, stratify_values))  # primary key = stratify_values (last arg),
    # tiebreak = secondary key for exact duplicates
    return [order[i::n_folds] for i in range(n_folds)]


def split_records_cv(records, seed, n_folds, fold, stratify_values=None):
    """K-fold split (2-way): `fold`'s chunk (see _kfold_chunks) is held out as
    validation, every other chunk is train. Returns (train_records, val_records).

    Used when a FIXED test set already exists (--test_prefix, or --val_prefix bypassing
    this function entirely) and --n_folds is only cross-validating the non-test remainder
    -- `records` here is that remainder, not the full dataset. For the common case of NO
    fixed test set, see split_records_nested_cv instead, which rotates test WITH val
    across folds rather than reusing the exact same 2-way split's train pool for every
    fold's test evaluation.

    stratify_values: optional, shape (len(records),), aligned 1:1 with `records` -- see
    _kfold_chunks for what this changes. None (default): unstratified, unchanged behavior.
    """
    if not (0 <= fold < n_folds):
        raise ValueError(f"--fold must be in [0, {n_folds}) for --n_folds {n_folds}, got {fold}")
    chunks = _kfold_chunks(len(records), seed, n_folds, stratify_values=stratify_values)
    val_idx = chunks[fold]
    train_idx = np.concatenate([c for i, c in enumerate(chunks) if i != fold])
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    return train_records, val_records


def split_records_nested_cv(records, seed, n_folds, fold, stratify_values=None):
    """3-way ROTATING split: chunk `fold` (see _kfold_chunks) is TEST, chunk
    `(fold + 1) % n_folds` is VAL, everything else is TRAIN. Returns
    (train_records, val_records, test_records).

    stratify_values: optional, shape (len(records),), aligned 1:1 with `records` -- see
    _kfold_chunks for what this changes (e.g. every fold's test/val/train split spans the
    same range of aneurysm sizes instead of an unstratified shuffle's luck of the draw).
    None (default): unstratified, unchanged behavior.

    This is the default test-set behavior when --n_folds > 1 and there's no FIXED test
    cohort (--test_prefix / --val_prefix) -- deliberately NOT "carve a fixed --test_split
    fraction once, then --n_folds CV on whatever's left for every run": on a small dataset
    (e.g. CMHA's ~105 cases) that fixed fraction is dead weight in every single fold run,
    shrinking the pool available to ALL of them by the same amount, and every fold's test
    set is identical -- one number, not n_folds independent looks at the model. Rotating
    the test chunk with --fold instead means: (a) every record is used as TEST in exactly
    one fold and as VAL in exactly one (different) fold, so the whole dataset gets used
    end to end across the n_folds runs, and (b) you get n_folds independent test scores to
    aggregate (mean +/- std) at the end, a much more honest small-data estimate of
    generalization than a single fixed hold-out.

    Needs --n_folds >= 3 (one chunk each for test/val/train -- with only 2 chunks, val and
    test would have to be the same chunk, leaving no separate train/val distinction).
    """
    if n_folds < 3:
        raise ValueError(
            f"--n_folds {n_folds} is too small for the default rotating train/val/test split "
            f"(needs >= 3: one chunk each for test, val, and train). Either raise --n_folds to "
            f"3+, or use --test_prefix to mark a FIXED external test cohort by file name (works "
            f"with any --n_folds, including 2, since the test set no longer needs to rotate)."
        )
    if not (0 <= fold < n_folds):
        raise ValueError(f"--fold must be in [0, {n_folds}) for --n_folds {n_folds}, got {fold}")

    chunks = _kfold_chunks(len(records), seed, n_folds, stratify_values=stratify_values)
    val_fold = (fold + 1) % n_folds
    test_idx = chunks[fold]
    val_idx = chunks[val_fold]
    train_idx = np.concatenate([c for i, c in enumerate(chunks) if i not in (fold, val_fold)])

    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    test_records = [records[i] for i in test_idx]
    return train_records, val_records, test_records


def split_train_val(records, args):
    """Splits `records` (already past the split_off_test() carve-out, if any) into
    (train_records, val_records). Priority, mirroring train_ae.py's split_files():
      1. --exclude_prefix: drop matching records entirely first (from both train and val).
      2. --val_prefix: file-name-encoded split (e.g. BO's Tr/Ts convention) -- takes
         priority over --n_folds/--val_split if given.
      3. --n_folds > 1: K-fold CV (split_records_cv).
      4. otherwise: a single random --val_split fraction.
    """
    if getattr(args, "exclude_prefix", None):
        records, excluded = _split_off_prefix(records, args.exclude_prefix)
        print(f"[split] --exclude_prefix {list(args.exclude_prefix)}: excluded {len(excluded)} "
              f"records (not used for train, val, or folds)")
        if len(records) == 0:
            raise RuntimeError(f"--exclude_prefix {args.exclude_prefix} removed every remaining record")

    if getattr(args, "val_prefix", None):
        if args.n_folds and args.n_folds > 1:
            print(f"[WARN] --n_folds ({args.n_folds}) is ignored when --val_prefix is set "
                  f"(the file-name-encoded split is used instead).")
        train_records, val_records = _split_off_prefix(records, args.val_prefix)
        if len(val_records) == 0:
            raise RuntimeError(f"--val_prefix {args.val_prefix} matched 0 / {len(records)} remaining records")
        print(f"[split] by prefix {list(args.val_prefix)}: {len(train_records)} train, "
              f"{len(val_records)} val")
        return train_records, val_records

    if args.n_folds and args.n_folds > 1:
        if args.val_split != 0.15:  # 0.15 is the CLI default -- only warn if actually overridden
            print(f"[WARN] --val_split ({args.val_split}) is ignored when --n_folds > 1 "
                  f"(fold size is determined by --n_folds instead).")
        stratify_values = None
        if getattr(args, "stratify_column", None):
            stratify_values = _load_stratify_values(records, args)
            print(f"[split] stratifying --n_folds by --stratify_column {args.stratify_column!r}")
        train_records, val_records = split_records_cv(
            records, args.seed, args.n_folds, args.fold, stratify_values=stratify_values)
        print(f"Cross-validation: fold {args.fold + 1}/{args.n_folds} -- "
              f"{len(train_records)} train, {len(val_records)} val")
        return train_records, val_records

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(records))
    n_val = int(round(len(records) * args.val_split))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    print(f"Downstream dataset: {len(train_records)} train, {len(val_records)} val")
    return train_records, val_records


def split_all_records(args):
    """Builds records (build_records) and applies the FULL train/val/test split priority
    logic -- test_prefix/test_split vs. rotating nested-CV vs. val_prefix vs. plain
    n_folds vs. val_split -- exactly as build_dataloaders() uses it during training.

    Factored out of build_dataloaders() so evaluate.py can call this ONE function to
    reconstruct the IDENTICAL split at evaluation time, instead of re-deriving (a subset
    of) this priority logic a second time and risking it drifting out of sync -- see
    split_records_cv's docstring above for why that's a real, previously-hit failure mode
    in this codebase, not just tidiness. evaluate.py needs this in full: a run trained
    with --val_prefix, --test_prefix, or rotating --n_folds CV has a split that a naive
    single-fraction reconstruction can't recover.

    Returns (train_records, val_records, test_records) -- test_records is [] whenever no
    held-out test set was configured or rotated in for this run.
    """
    all_records = build_records(args)

    # Default to a ROTATING test set (split_records_nested_cv) whenever --n_folds > 1 and
    # no FIXED test/val cohort was requested -- see that function's docstring for why a
    # fixed --test_split fraction is the wrong default for small-data CV (it wastes the
    # same fixed slice in every fold run instead of rotating so the whole dataset gets
    # used). --test_prefix or --val_prefix opt back into a fixed cohort (compatible with
    # any --n_folds, including plain --n_folds CV among the non-test remainder).
    use_rotating_test = (
        args.n_folds and args.n_folds > 1
        and not args.test_prefix
        and not getattr(args, "val_prefix", None)
    )

    if use_rotating_test:
        if args.test_split:
            print(f"[WARN] --test_split ({args.test_split}) is ignored when --n_folds > 1 "
                  f"without --test_prefix/--val_prefix -- the test set instead rotates with "
                  f"--fold (1/{args.n_folds} of the data each run, see split_records_nested_cv). "
                  f"Use --test_prefix for a fixed test cohort compatible with --n_folds instead.")
        records = all_records
        if getattr(args, "exclude_prefix", None):
            records, excluded = _split_off_prefix(records, args.exclude_prefix)
            print(f"[split] --exclude_prefix {list(args.exclude_prefix)}: excluded {len(excluded)} "
                  f"records (not used for train, val, or test)")
            if len(records) == 0:
                raise RuntimeError(f"--exclude_prefix {args.exclude_prefix} removed every record")
        stratify_values = None
        if getattr(args, "stratify_column", None):
            stratify_values = _load_stratify_values(records, args)
            print(f"[split] stratifying --n_folds by --stratify_column {args.stratify_column!r} "
                  f"(same column/seed/n_folds/record set on every fold and every config that "
                  f"shares them -- so this holds across folds and across a sweep, same as the "
                  f"unstratified default)")
        train_records, val_records, test_records = split_records_nested_cv(
            records, args.seed, args.n_folds, args.fold, stratify_values=stratify_values)
        print(f"Nested cross-validation: fold {args.fold + 1}/{args.n_folds} (test/val rotate "
              f"together) -- {len(train_records)} train, {len(val_records)} val, "
              f"{len(test_records)} test")
    else:
        records, test_records = split_off_test(all_records, args)
        train_records, val_records = split_train_val(records, args)

    return train_records, val_records, test_records


def target_names_for(args):
    """The target column name(s) for this run, in the SAME order used
    everywhere else (MultiTargetHead's per-target heads, target_mean/
    target_std arrays, metrics['per_target']) -- single source of truth so
    --log_transform_target resolution, build_dataloaders, and run_epoch
    can't silently disagree on ordering."""
    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))
    return list(args.target_columns) if multi_target else [args.target_column]


def resolve_log_transform_mask(args, target_names):
    """--log_transform_target is None (flag omitted) -> log-transform
    nothing. Bare (flag given, zero names after it) -> log-transform ALL of
    target_names (this reproduces the old single-target store_true
    behavior exactly, since a lone target 'transform all of it' IS
    'transform the one target'). Explicit names -> only those, validated
    against target_names so a typo/mismatched quoting fails loudly instead
    of silently applying to nothing. Returns a bool np.ndarray, shape
    (len(target_names),), in the same order as target_names."""
    if getattr(args, "log_transform_target", None) is None:
        return np.zeros(len(target_names), dtype=bool)
    if len(args.log_transform_target) == 0:
        return np.ones(len(target_names), dtype=bool)
    requested = set(args.log_transform_target)
    invalid = requested - set(target_names)
    if invalid:
        raise ValueError(f"--log_transform_target names {sorted(invalid)} don't match any of "
                          f"this run's target(s) {target_names} -- check spelling/quoting "
                          f"(names with spaces or parentheses need to be quoted).")
    return np.array([name in requested for name in target_names], dtype=bool)


def aux_active(args):
    return getattr(args, "aux_weight", 0.0) and args.aux_weight > 0


def load_aux_targets(args, train_records):
    """{case_id: float32 (n_aux,)} of standardised auxiliary targets for EVERY case in
    --aux_csv. --aux_log_columns are log1p-transformed first (values <= -1 -> NaN); mean / SD
    come from the TRAIN records only (no information from val / test / other folds). NaN stays
    NaN and is ignored in the loss. The statistics are written to args (aux_mean / aux_std) so
    config.json records them."""
    df = pd.read_csv(args.aux_csv)
    if args.aux_id_column not in df.columns:
        raise ValueError(f"--aux_id_column {args.aux_id_column!r} not in {args.aux_csv}")
    miss = [c for c in args.aux_columns if c not in df.columns]
    if miss:
        raise ValueError(f"--aux_columns {miss} not in {args.aux_csv}")
    df[args.aux_id_column] = df[args.aux_id_column].astype(str)
    df = df.drop_duplicates(args.aux_id_column).set_index(args.aux_id_column)
    X = df[list(args.aux_columns)].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    for c in args.aux_log_columns:
        v = X[c].where(X[c] > -1.0)
        X[c] = np.log1p(v)
    tr_ids = [record_case_id(p) for p, _t in train_records]
    tr = X.reindex(tr_ids)
    mean, std = tr.mean(axis=0, skipna=True), tr.std(axis=0, skipna=True)
    std = std.where(std > 1e-8, 1.0)
    if mean.isna().any():
        raise ValueError(f"aux columns {list(mean.index[mean.isna()])} have no value for any TRAIN case")
    Z = ((X - mean) / std).astype(np.float32)
    args.aux_mean, args.aux_std = mean.tolist(), std.tolist()
    cov = tr.notna().all(axis=1).mean()
    print(f"[aux] {len(args.aux_columns)} auxiliary targets from {args.aux_csv}, weight {args.aux_weight}; "
          f"complete for {100 * cov:.0f}% of TRAIN cases (missing values ignored in the loss); "
          f"log1p: {list(args.aux_log_columns) or 'none'}")
    # explicit writable copies: with pandas copy-on-write the row views are read-only, which
    # made torch warn ("The given NumPy array is not writable") once per DataLoader worker
    return {i: np.array(Z.loc[i].to_numpy(), dtype=np.float32, copy=True) for i in Z.index}


def build_dataloaders(args, cfg):
    train_records, val_records, test_records = split_all_records(args)
    _all_recs = list(train_records) + list(val_records) + list(test_records)
    validate_context_masks(_all_recs, args, label="train+val+test records")
    validate_injection_masks(_all_recs, args, label="train+val+test records")
    for _name, _recs in (("train", train_records), ("val", val_records), ("test", test_records)):
        report_region_stats(list(_recs), args, _name)       # no-op unless ablation / mask_shape sphere

    target_mean, target_std = 0.0, 1.0
    # Denominators for --checkpoint_metric combined (see run_epoch/main).
    # Defaults of 1.0 are harmless no-ops for classification, where these
    # are never actually used.
    train_target_abs_mean, train_target_abs_median = 1.0, 1.0
    multi_target = args.task == "regression" and bool(getattr(args, "target_columns", None))
    if args.task == "regression":
        raw_train_targets = np.array([t for _, t in train_records], dtype=np.float32)
        # multi_target: raw_train_targets is (N, n_targets) since each t is
        # already a per-record np.ndarray (see build_records) -- every stat
        # below is computed with axis=0, giving one value PER TARGET rather
        # than one pooled-across-everything value. Non-multi-target keeps
        # the exact original scalar computation (axis=0 on a 1-D array is a
        # no-op, but written out separately below to avoid any risk of
        # silently changing the single-target numbers this codebase's
        # existing runs already depend on).

        target_names = target_names_for(args)
        log_mask = resolve_log_transform_mask(args, target_names)
        # log1p is only defined for x > -1 -- a flagged column with a value
        # at or below that would silently produce -inf/NaN standardization
        # stats (and NaN loss once training hit that row), a much worse
        # failure mode than catching it here. Real morphological
        # measurements should never legitimately be <= -1, so this is a
        # cheap, one-time check against genuinely bad input (a bogus
        # sentinel value, a unit/sign error in the CSV, etc.).
        if log_mask.any():
            offending = []
            for i, (name, logged) in enumerate(zip(target_names, log_mask)):
                if not logged:
                    continue
                column_values = raw_train_targets[:, i] if multi_target else raw_train_targets
                if np.any(column_values <= -1.0):
                    offending.append(name)
            if offending:
                raise ValueError(f"--log_transform_target includes {offending}, but the TRAIN "
                                  f"split has value(s) <= -1 for it/them -- log1p is undefined "
                                  f"there (would produce -inf/NaN). Double check those column(s) "
                                  f"actually belong in --log_transform_target, and that the CSV "
                                  f"doesn't have a sentinel/error value (e.g. -1, -999) mixed in.")

        if multi_target:
            # Deliberately the RAW, non-log, non-standardized target scale --
            # matches the scale mae/median_ae themselves get computed in
            # (run_epoch destandardizes predictions back to original units
            # before computing either metric). Using the log/standardized
            # scale here would normalize by the wrong thing entirely.
            train_target_abs_mean = np.abs(raw_train_targets).mean(axis=0)
            train_target_abs_median = np.median(np.abs(raw_train_targets), axis=0)
            train_target_abs_mean = np.where(train_target_abs_mean < 1e-6, 1.0, train_target_abs_mean)
            train_target_abs_median = np.where(train_target_abs_median < 1e-6, 1.0, train_target_abs_median)

            # Per-column log1p: only the columns log_mask flags get
            # transformed, everything else stays raw -- this is what makes
            # "log-transform volume but not UndulationIndex" possible.
            train_targets = raw_train_targets.copy()
            if log_mask.any():
                train_targets[:, log_mask] = np.log1p(train_targets[:, log_mask])
            target_mean = train_targets.mean(axis=0)
            target_std = train_targets.std(axis=0)
            zero_std = target_std < 1e-6
            if zero_std.any():
                print(f"[WARN] train target std is ~0 for "
                      f"{[c for c, z in zip(args.target_columns, zero_std) if z]} -- "
                      f"standardization skipped for those columns")
            target_std = np.where(zero_std, 1.0, target_std)

            print("Per-target standardization (from TRAIN split only):")
            for name, m, s, logged in zip(args.target_columns, target_mean, target_std, log_mask):
                print(f"    {name}: mean={m:.4f}, std={s:.4f}"
                      f" ({'log1p-transformed' if logged else 'raw'})")
        else:
            # Deliberately the RAW, non-log, non-standardized target scale --
            # matches the scale mae/median_ae themselves get computed in
            # (run_epoch destandardizes predictions back to original units
            # before computing either metric). Using the log/standardized
            # scale here would normalize by the wrong thing entirely.
            train_target_abs_mean = float(np.abs(raw_train_targets).mean())
            train_target_abs_median = float(np.median(np.abs(raw_train_targets)))
            if train_target_abs_mean < 1e-6:
                train_target_abs_mean = 1.0
            if train_target_abs_median < 1e-6:
                train_target_abs_median = 1.0

            train_targets = np.log1p(raw_train_targets) if log_mask[0] else raw_train_targets
            target_mean = float(train_targets.mean())
            target_std = float(train_targets.std())
            if target_std < 1e-6:
                print(f"[WARN] train target std is ~0 ({target_std}) -- standardization skipped")
                target_std = 1.0
            print(f"Target standardization (from TRAIN split only, "
                  f"{'log1p-transformed' if log_mask[0] else 'raw'}): "
                  f"mean={target_mean:.4f}, std={target_std:.4f}")

    if args.task == "classification":
        args.train_class_counts = np.bincount(
            np.array([int(t) for _, t in train_records]), minlength=args.num_classes
        ).astype(int).tolist()
        print(f"[classification] TRAIN class counts {args.train_class_counts} "
              f"(classes {args.class_names_resolved})")

    train_spatial_tf = build_spatial_transforms(args.augmentations, translate_vox=args.translate_vox)
    train_intensity_tf = build_intensity_transforms(args.augmentations, noise_std=args.noise_std)

    aux = load_aux_targets(args, train_records) if aux_active(args) else None
    train_ds = DownstreamDataset(train_records, cfg, args,
                                  spatial_transform=train_spatial_tf, intensity_transform=train_intensity_tf,
                                  aux=aux)
    val_ds = DownstreamDataset(val_records, cfg, args, aux=aux) if len(val_records) > 0 else None
    test_ds = DownstreamDataset(test_records, cfg, args, aux=aux) if len(test_records) > 0 else None

    # BUG FIX: no worker_init_fn was passed here at all, so this training loader had
    # the exact same frozen-augmentation bug as train_ae.py's (see _worker_init_fn's
    # docstring) -- every finetune run that used --augmentations with the default
    # --num_workers>0 replayed the identical flip/noise/smooth decision sequence
    # every epoch, only reshuffled across samples. val_loader/test_loader use no
    # augmentation (DownstreamDataset built with no transforms below) so this is a
    # no-op for them, but passed for consistency/safety.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, drop_last=True, pin_memory=True,
                               worker_init_fn=_worker_init_fn if args.num_workers > 0 else None)
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, drop_last=False, pin_memory=True,
                                 worker_init_fn=_worker_init_fn if args.num_workers > 0 else None)
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, drop_last=False, pin_memory=True,
                                  worker_init_fn=_worker_init_fn if args.num_workers > 0 else None)
        with open(os.path.join(args.output_dir, "test_ids.json"), "w") as f:
            json.dump([os.path.basename(p) for p, _ in test_records], f, indent=2)

    return (train_loader, val_loader, test_loader, target_mean, target_std,
            train_target_abs_mean, train_target_abs_median)


def resolve_positive_class(args):
    """Sets args.positive_class_resolved (name) / args.positive_class_index for
    binary classification, loudly. Called before config.json is saved."""
    names = args.class_names_resolved
    if len(names) != 2:
        args.positive_class_resolved, args.positive_class_index = None, None
        return
    if args.positive_class is not None:
        if args.positive_class not in names:
            raise ValueError(f"--positive_class {args.positive_class!r} is not one of the "
                             f"resolved classes {names}")
        idx = names.index(args.positive_class)
    else:
        idx = 1
        rup = [i for i, n in enumerate(names) if str(n).strip().lower() == "ruptured"]
        if rup and rup[0] != 1:
            print(f"[WARN] classes are ordered {names}, so the DEFAULT positive class (index 1) is "
                  f"'{names[1]}', not 'ruptured'. AUPRC and prob_positive would refer to "
                  f"'{names[1]}'. Pass --positive_class ruptured to fix.")
    args.positive_class_resolved, args.positive_class_index = names[idx], idx
    print(f"[classification] positive class for AUROC/AUPRC/prob_positive: "
          f"'{names[idx]}' (index {idx}); class order {names}")


def record_case_id(path):
    """'.../AHMU1218050_1.npy' -> 'AHMU1218050_1' (extension stripped)."""
    b = os.path.basename(path)
    for ext in (".nii.gz", ".npy"):
        if b.endswith(ext):
            return b[:-len(ext)]
    return b