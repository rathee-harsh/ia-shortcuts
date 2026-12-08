"""
Image I/O and preprocessing shared by every input path: HU-window
normalisation, isotropic resampling, centre crop/pad, companion-file paths.

Part of the ft_utils package used by finetune.py.
"""
import SimpleITK as sitk
import numpy as np
import os, re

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



def normalize_volume(arr, cfg, args):
    """
    Convert downstream input into the [0, 1] intensity space expected by
    the pretrained encoder.

    input_norm:
        hu:
            Input is raw CT in HU. Apply the SAME HU window from config.

        none:
            Do not modify intensities.
    """

    arr = arr.astype(np.float32)

    if args.input_norm == "hu":

        if cfg.normalize == "hu_window":
            arr = np.clip(arr, cfg.norm_hu_min, cfg.norm_hu_max)
            arr = (arr - cfg.norm_hu_min) / (cfg.norm_hu_max - cfg.norm_hu_min)

    elif args.input_norm == "none":
        pass

    else:
        raise ValueError(
            f"Unknown input_norm: {args.input_norm}"
        )

    return arr.astype(np.float32)


def resample_isotropic(img, target_spacing_mm, default_pixel_value, interpolator=sitk.sitkLinear):
    orig_spacing = img.GetSpacing()
    orig_size = img.GetSize()
    new_size = [int(round(osz * osp / target_spacing_mm)) for osz, osp in zip(orig_size, orig_spacing)]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing((target_spacing_mm,) * 3)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(float(default_pixel_value))
    return resampler.Execute(img)


def get_raw_pad_value(args):
    """
    Padding value BEFORE normalization/rescaling.
    """

    if args.input_norm == "hu":
        # Raw HU space
        return -1000.0

    elif args.input_norm == "none":
        return 0.0

    else:
        raise ValueError(
            f"Unknown input_norm: {args.input_norm}"
        )


def center_crop_or_pad(arr, target_shape, pad_value=0.0):
    """arr: (D, H, W). Crops toward the center if larger than target_shape,
    pads symmetrically (with pad_value, which should be normalized-space
    background -- i.e. what norm_hu_min maps to, typically 0.0) if smaller."""
    out = arr
    for axis in range(3):
        cur = out.shape[axis]
        tgt = target_shape[axis]
        if cur > tgt:
            start = (cur - tgt) // 2
            out = np.take(out, range(start, start + tgt), axis=axis)
        elif cur < tgt:
            pad_total = tgt - cur
            pad_before = pad_total // 2
            pad_after = pad_total - pad_before
            pad_width = [(0, 0)] * 3
            pad_width[axis] = (pad_before, pad_after)
            out = np.pad(out, pad_width, mode="constant", constant_values=pad_value)
    return out


def load_and_preprocess(path, cfg, args):
    raw_pad_value = get_raw_pad_value(args)
    if path.endswith(".npy"):
        if args.target_spacing_mm is not None:
            raise ValueError(
                f"--target_spacing_mm is set but {path} is a .npy file with no spacing "
                f"metadata -- resampling isn't possible. Either leave --target_spacing_mm "
                f"unset (fine if your .npy patches already match the pretraining spacing), "
                f"or regenerate this dataset with --save_format nii to preserve spacing."
            )
        arr = np.load(path).astype(np.float32)  # (D, H, W), raw HU
    else:
        img = sitk.ReadImage(path)
        if args.target_spacing_mm is not None:
            img = resample_isotropic(img, args.target_spacing_mm, raw_pad_value)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (D, H, W)

    arr = normalize_volume(arr, cfg, args)

    # ----------------------------------------------------------
    # Padding AFTER normalization
    #
    # If input_norm is "hu", normalization maps the lowest/background
    # value to 0.0.
    # ----------------------------------------------------------

    if args.input_norm == "hu":
        normalized_pad_value = 0.0
    else:
        normalized_pad_value = float(arr.min())
    arr = center_crop_or_pad(arr, (args.patch_size_vox,) * 3, pad_value=normalized_pad_value)
    return arr.astype(np.float32)


def get_named_mask_path(patch_path, suffix):
    """<stem>.npy -> <stem><suffix>.npy, <stem>.nii.gz -> <stem><suffix>.nii.gz
    (e.g. suffix '_mask' -> the aneurysm mask, matching
    extract_bo_original_dataset.py's output naming)."""
    if patch_path.endswith(".npy"):
        return patch_path[:-len(".npy")] + f"{suffix}.npy"
    if patch_path.endswith(".nii.gz"):
        return patch_path[:-len(".nii.gz")] + f"{suffix}.nii.gz"
    raise ValueError(f"Unrecognized patch file extension: {patch_path}")