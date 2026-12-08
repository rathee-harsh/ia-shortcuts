#!/usr/bin/env python3
"""
Show exactly what a fine-tuned model sees for one or more patches.

All input settings are read from the run's config.json (the one finetune.py
writes): HU window, --mask_injection / --mask_suffix / --mask_thresholds /
--mask_dilate_mm / --mask_shape / --mask_union, --context_ablation /
--context_region / --context_radius_mm / --context_mask_suffix / fill, patch
size, spacing. The input is built with the SAME dataset code that finetune.py
and eval_finetune.py use (ft_utils.data.DownstreamDataset), so the output is the
model's real input tensor, not a re-implementation.

Outputs (in --output_dir), per case. Every image is its own PNG; slices pass
through the IA centroid (planes: axial, coronal, sagittal):
  <case>__cta_<plane>.png                  CTA after HU windowing, before any
                                           ablation; red = IA mask, cyan = region
                                           (filled region for --context_ablation, else
                                           the --mask_shape sphere, else the last mask
                                           channel)
  <case>__input_<channel>_<plane>.png      every model input channel
  <case>__aug<k>_<channel>_<plane>.png     with --n_augmented K: K random TRAINING-time
                                           (augmented) versions of every input channel
  <case>__input_<channel>.nii.gz           each model input channel, 3-D
  <case>__cta.nii.gz, __ia_mask.nii.gz, __region.nii.gz   for overlays in a viewer
  captions.txt                             one caption per PNG (always written)

By default each PNG carries a short caption on top. --no_caption saves the bare
images (for a thesis figure); the caption text is in captions.txt either way.

The default (eval-time) view is what the model sees at validation/test/external
time. Training inputs additionally go through the augmentations (--n_augmented).

Examples:
  python show_model_input.py --config runs/C_hidesphere_r2/fold_0 \\
      --sample_id AHMU1218048 AHMU1218053 --output_dir qc_hidesphere
  python show_model_input.py --config runs/S_sphere_r2/fold_0 --data_dir /path/external \\
      --sample_id CASE007 --n_augmented 4 --no_caption --output_dir fig_sphere
  python show_model_input.py --config runs/S_iavessel/fold_0 \\
      --patch /path/patches/AHMU1218048.npy --output_dir qc_iavessel
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ft_utils.data import DownstreamDataset  # noqa: E402
from ft_utils.masks import (  # noqa: E402
    compute_context_keep,
    context_ablation_active,
    context_mask_suffixes,
    load_mask_array,
    mask_shape_sphere_channel,
    resolve_context_fill,
)
from ft_utils.preprocess import load_and_preprocess  # noqa: E402
from train_ae import build_intensity_transforms, build_spatial_transforms  # noqa: E402

PLANES = ["axial", "coronal", "sagittal"]
PLANE_AXIS = ["z", "y", "x"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True,
                   help="A finetune run's config.json, or the run folder that contains it.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sample_id", nargs="+", help="Case id(s): <data_dir>/<id>.npy or .nii.gz")
    src.add_argument("--patch", nargs="+", help="Explicit patch file path(s) (.npy or .nii.gz)")
    p.add_argument("--data_dir", default=None,
                   help="Where to find --sample_id patches (default: the config's data_dir). "
                        "Companion files (_mask, _vesselness, ...) must sit next to the patch.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--format", choices=["both", "png", "nii"], default="both")
    p.add_argument("--no_caption", action="store_true",
                   help="Save the PNGs without any caption text on the image; the captions are "
                        "in captions.txt. Default: a short caption on top of each PNG.")
    p.add_argument("--scale", type=int, default=8,
                   help="Pixels per voxel in the PNGs (default 8: a 64^3 patch -> 512x512 px).")
    p.add_argument("--n_augmented", type=int, default=0,
                   help="Also save K random training-time (augmented) views per case.")
    p.add_argument("--spacing_mm", type=float, default=None,
                   help="Voxel size written into the NIfTI headers (default: the config's "
                        "target_spacing_mm / context_spacing_mm, else 0.5).")
    p.add_argument("--seed", type=int, default=0, help="Seed for the augmented views.")
    return p.parse_args()


def load_config(path):
    if os.path.isdir(path):
        path = os.path.join(path, "config.json")
    with open(path) as f:
        return SimpleNamespace(**json.load(f)), path


def find_patch(data_dir, case_id):
    for ext in (".npy", ".nii.gz"):
        cand = os.path.join(data_dir, case_id + ext)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"no {case_id}.npy / {case_id}.nii.gz in {data_dir}")


def case_id_of(path):
    b = os.path.basename(path)
    for ext in (".nii.gz", ".npy"):
        if b.endswith(ext):
            return b[: -len(ext)]
    return b


def channel_names(a):
    """Names of the model input channels, in order (used in file names)."""
    inj = getattr(a, "mask_injection", "none")
    suffixes = list(getattr(a, "mask_suffix", ["_mask"]))
    if getattr(a, "mask_shape", "mask") == "sphere":
        suffixes[0] = suffixes[0] + "_sphere"
    suffixes = [s.lstrip("_") for s in suffixes]
    masks = ["union_" + "_".join(suffixes)] if getattr(a, "mask_union", False) else suffixes
    if inj == "mask_only":
        return masks
    if inj == "concat":
        return ["cta"] + masks
    return ["cta"]


def describe(a):
    """One-line summary of the input settings (used in on-image captions)."""
    parts = [f"input: {getattr(a, 'mask_injection', 'none')}"]
    if getattr(a, "mask_injection", "none") != "none":
        parts.append(f"masks {getattr(a, 'mask_suffix', ['_mask'])}")
        if getattr(a, "mask_thresholds", None) is not None:
            parts.append(f"thresholds {a.mask_thresholds}")
        if getattr(a, "mask_union", False):
            parts.append("union")
        if getattr(a, "mask_shape", "mask") == "sphere":
            parts.append(f"sphere +{a.context_radius_mm}mm")
        if (getattr(a, "mask_dilate_mm", 0) or 0) > 0:
            parts.append(f"dilate {a.mask_dilate_mm}mm")
    if context_ablation_active(a):
        parts.append(f"ablation {a.context_ablation}/{getattr(a, 'context_region', 'mask')} "
                     f"r={a.context_radius_mm}mm on {context_mask_suffixes(a)} fill={getattr(a, 'context_fill', 'pad')}")
    return ", ".join(parts)


FRIENDLY = {"_mask": "aneurysm mask", "_vesselness": "vessel mask (vesselness)",
            "_vessel": "vessel mask", "_artery": "artery mask"}


def friendly(suffix):
    return FRIENDLY.get(suffix, f"'{suffix.lstrip('_')}' mask")


def mask_desc(a, suffix):
    """e.g. 'aneurysm mask (> 0.5)' or 'vessel mask (vesselness) (> 0)'."""
    th = getattr(a, "mask_thresholds", None)
    t = dict(zip(getattr(a, "mask_suffix", []), th)).get(suffix) if th is not None else None
    d = friendly(suffix) + (f" (binarised as value > {t:g})" if t is not None else "")
    if (getattr(a, "mask_dilate_mm", 0) or 0) > 0 and suffix in getattr(a, "mask_dilate_suffix", ["_mask"]):
        d += f", dilated by {a.mask_dilate_mm} mm"
    return d


def region_phrase(a, info, fill):
    """Plain-language description of the cyan region, for the captions."""
    if context_ablation_active(a):
        r = a.context_radius_mm
        masks = " + ".join(friendly(s) for s in context_mask_suffixes(a))
        if getattr(a, "context_region", "mask") == "sphere":
            shape = (f"the ball enclosing the aneurysm plus a {r:g} mm margin "
                     f"(radius {info['radius_total']:.2f} mm)")
        else:
            shape = f"all voxels within {r:g} mm of the {masks}"
        if a.context_ablation == "hide":
            return f"hidden region = {shape}, set to the fill value {fill:g}"
        return f"kept region = {shape}; everything outside it is set to the fill value {fill:g}"
    if getattr(a, "mask_shape", "mask") == "sphere":
        return (f"the ball that replaces the aneurysm mask (minimum enclosing sphere plus a "
                f"{a.context_radius_mm:g} mm margin, radius {info['radius_total']:.2f} mm)")
    sfx = list(getattr(a, "mask_suffix", ["_mask"]))
    if getattr(a, "mask_union", False):
        return "the union of " + " and ".join(friendly(x) for x in sfx) + " given to the model"
    return f"the {friendly(sfx[-1])} given to the model"


def channel_phrase(a, k, name, fill):
    """Plain-language description of input channel k, for the captions."""
    inj = getattr(a, "mask_injection", "none")
    sfx = list(getattr(a, "mask_suffix", ["_mask"]))
    if name == "cta":
        s = (f"CTA after HU windowing ({getattr(a, 'norm_hu_min', -100):g} to "
             f"{getattr(a, 'norm_hu_max', 700):g} HU, scaled to 0-1)")
        if context_ablation_active(a):
            what = "hidden region" if a.context_ablation == "hide" else "region outside the kept region"
            s += f", with the {what} set to {fill:g}"
        return s
    if getattr(a, "mask_union", False):
        parts = [("the ball replacing the aneurysm mask" if (i == 0 and getattr(a, "mask_shape", "mask") == "sphere")
                  else mask_desc(a, x)) for i, x in enumerate(sfx)]
        return "union (voxel-wise maximum) of " + " and ".join(parts)
    i = k - 1 if inj == "concat" else k
    if i == 0 and getattr(a, "mask_shape", "mask") == "sphere":
        return (f"binary ball replacing the aneurysm mask (minimum enclosing sphere plus a "
                f"{a.context_radius_mm:g} mm margin): the model sees only the aneurysm's size and position")
    return mask_desc(a, sfx[i])


def save_nii(arr, path, spacing):
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(np.asarray(arr, dtype=np.float32))
    img.SetSpacing((spacing,) * 3)
    sitk.WriteImage(img, path)


def three_planes(vol, ctr):
    return [vol[ctr[0]], vol[:, ctr[1], :], vol[:, :, ctr[2]]]


def save_panel(plt, img, path, vmin, vmax, scale, overlays=(), title=None):
    """One slice as its own PNG: scale x scale pixels per voxel (nearest neighbour),
    optional contours, optional caption on top."""
    h, w = img.shape
    fig = plt.figure(figsize=(w * scale / 100.0, h * scale / 100.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    for m, color in overlays:
        if 0 < float(np.mean(m > 0.5)) < 1:
            ax.contour(m, levels=[0.5], colors=color, linewidths=max(1.0, scale / 5.0))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=7)
        fig.savefig(path, dpi=100, bbox_inches="tight", pad_inches=0.05)
    else:
        fig.savefig(path, dpi=100)            # exactly (w*scale) x (h*scale) pixels
    plt.close(fig)


def main():
    args = parse_args()
    a, cfg_path = load_config(args.config)
    os.makedirs(args.output_dir, exist_ok=True)
    data_dir = args.data_dir or getattr(a, "data_dir", None)
    paths = args.patch if args.patch else [find_patch(data_dir, s) for s in args.sample_id]
    spacing = (args.spacing_mm or getattr(a, "target_spacing_mm", None)
               or getattr(a, "context_spacing_mm", None) or 0.5)
    # load_and_preprocess only needs the intensity window from the encoder config,
    # which finetune.py copies into its own config.json.
    cfg = SimpleNamespace(normalize=getattr(a, "normalize", "hu_window"),
                          norm_hu_min=getattr(a, "norm_hu_min", -100.0),
                          norm_hu_max=getattr(a, "norm_hu_max", 700.0))
    a.task = "regression"          # targets are not needed; dataset returns a dummy one
    a.target_columns = None
    names = channel_names(a)
    settings = describe(a)
    print(f"config: {cfg_path}\n  {settings}\n  input channels: {names}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hu_scaled = getattr(a, "input_norm", "hu") == "hu" and cfg.normalize == "hu_window"
    captions = [f"Config: {cfg_path}", f"Settings: {settings}",
                f"Voxel size {spacing:g} mm; slices through the aneurysm centroid; "
                f"red contour = aneurysm mask, cyan contour = region (see each caption).", ""]
    do_png = args.format in ("both", "png")

    def panel(img, fname, vmin, vmax, overlays, short_title, caption):
        if do_png:
            title = None if args.no_caption else f"{short_title}\n{settings}"
            save_panel(plt, img, os.path.join(args.output_dir, fname), vmin, vmax,
                       args.scale, overlays, title)
            captions.append(f"{fname}: {caption}")

    for path in paths:
        cid = case_id_of(path)
        rec = [(path, 0.0)]
        x = DownstreamDataset(rec, cfg, a)[0][0].numpy()       # eval-time input, exactly
        cta = load_and_preprocess(path, cfg, a)                 # windowed, before ablation
        fill = resolve_context_fill(cta, a)
        ia_sfx = context_mask_suffixes(a)[0] if context_ablation_active(a) \
            else list(getattr(a, "mask_suffix", ["_mask"]))[0]
        ia = load_mask_array(path, a, suffix=ia_sfx, dilate=False, threshold=0.5)
        ia = np.zeros_like(cta) if ia is None else ia
        region, info = None, {}
        if context_ablation_active(a):
            keep, info = compute_context_keep(path, a, return_info=True)
            region = (~np.asarray(keep, dtype=bool)).astype(np.float32)
        elif getattr(a, "mask_shape", "mask") == "sphere":
            region, info = mask_shape_sphere_channel(path, a, list(a.mask_suffix)[0], return_info=True)
        elif getattr(a, "mask_injection", "none") != "none":
            region = (x[-1] > 0.5).astype(np.float32)
        reg_txt = region_phrase(a, info, fill) if region is not None else "none"

        stats = f"{cid}: input {tuple(x.shape)}"
        if region is not None and context_ablation_active(a):
            stats += f", {100 * region.mean():.1f}% of patch filled"
        if info:
            stats += f", radius_total {info['radius_total']:.2f} mm"
        print(stats)

        if args.format in ("both", "nii"):
            for k, nm in enumerate(names):
                save_nii(x[k], os.path.join(args.output_dir, f"{cid}__input_{nm}.nii.gz"), spacing)
            save_nii(cta, os.path.join(args.output_dir, f"{cid}__cta.nii.gz"), spacing)
            save_nii(ia, os.path.join(args.output_dir, f"{cid}__ia_mask.nii.gz"), spacing)
            if region is not None:
                save_nii(region, os.path.join(args.output_dir, f"{cid}__region.nii.gz"), spacing)

        ctr = (np.round(np.argwhere(ia > 0.5).mean(axis=0)).astype(int) if (ia > 0.5).any()
               else np.array(cta.shape) // 2)
        vmin_cta, vmax_cta = (0.0, 1.0) if hu_scaled else (float(cta.min()), float(cta.max()))

        def where(j):
            return f"{cid}, {PLANES[j]} slice ({PLANE_AXIS[j]} = {ctr[j]}) through the aneurysm centroid"

        # CTA with contours
        cta_note = " (shown for reference; not given to the model)" if "cta" not in names else ""
        overlays_by_plane = [[(m, "red")] for m in three_planes(ia, ctr)]
        if region is not None:
            for j, r in enumerate(three_planes(region, ctr)):
                overlays_by_plane[j].append((r, "cyan"))
        for j, s in enumerate(three_planes(cta, ctr)):
            panel(s, f"{cid}__cta_{PLANES[j]}.png", vmin_cta, vmax_cta, overlays_by_plane[j],
                  f"{cid} | CTA (windowed) | {PLANES[j]}",
                  f"{where(j)}. CTA after HU windowing, before any ablation{cta_note}. "
                  f"Red: aneurysm mask. Cyan: {reg_txt}.")
        # model input channels
        for k, nm in enumerate(names):
            is_cta = nm == "cta"
            for j, s in enumerate(three_planes(x[k], ctr)):
                panel(s, f"{cid}__input_{nm}_{PLANES[j]}.png",
                      vmin_cta if is_cta else 0.0, vmax_cta if is_cta else 1.0, (),
                      f"{cid} | model input '{nm}' | {PLANES[j]}",
                      f"{where(j)}. Model input channel '{nm}': {channel_phrase(a, k, nm, fill)}.")

        # training-time (augmented) views
        if args.n_augmented > 0:
            augs = getattr(a, "augmentations", None)
            sp_tf = build_spatial_transforms(augs, translate_vox=getattr(a, "translate_vox", 4.0))
            in_tf = build_intensity_transforms(augs, noise_std=getattr(a, "noise_std", 0.02))
            if sp_tf is None and in_tf is None:
                print(f"  (config has no augmentations {augs}: training input == the view above)")
            else:
                np.random.seed(args.seed)
                for tf in (sp_tf, in_tf):
                    if tf is not None and hasattr(tf, "set_random_state"):
                        tf.set_random_state(seed=args.seed)
                ds = DownstreamDataset(rec, cfg, a, spatial_transform=sp_tf, intensity_transform=in_tf)
                aug_txt = ", ".join(augs) if augs else "none"
                for i in range(args.n_augmented):
                    xa = ds[0][0].numpy()
                    for k, nm in enumerate(names):
                        is_cta = nm == "cta"
                        for j, s in enumerate(three_planes(xa[k], ctr)):
                            panel(s, f"{cid}__aug{i + 1}_{nm}_{PLANES[j]}.png",
                                  vmin_cta if is_cta else 0.0, vmax_cta if is_cta else 1.0, (),
                                  f"{cid} | training view {i + 1} '{nm}' | {PLANES[j]}",
                                  f"{where(j)} (un-augmented position). Training-time view {i + 1} "
                                  f"of model input channel '{nm}' after random augmentation "
                                  f"({aug_txt}): {channel_phrase(a, k, nm, fill)}.")

    if do_png:
        with open(os.path.join(args.output_dir, "captions.txt"), "w") as f:
            f.write("\n".join(captions) + "\n")
    print(f"saved to {args.output_dir}" + (" (captions in captions.txt)" if do_png else ""))


if __name__ == "__main__":
    main()