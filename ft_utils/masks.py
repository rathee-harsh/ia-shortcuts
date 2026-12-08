"""
Mask channels and spatial regions, all computed on the UN-augmented patch:
--mask_suffix/--mask_thresholds/--mask_dilate_mm/--mask_shape/--mask_union
(load_mask_channels), --context_ablation keep/hide with --context_region mask|sphere
(compute_context_keep), the minimum-enclosing-sphere code, and pre-flight
checks / per-split region statistics.

Part of the ft_utils package used by finetune.py.
"""
import os

import SimpleITK as sitk
import numpy as np

from ft_utils.preprocess import center_crop_or_pad, get_named_mask_path, resample_isotropic


def dilate_mask_mm(mask, radius_mm, spacing_mm):
    """Binary dilation by radius_mm via the distance transform:
    dist = EDT(mask <= 0.5, sampling=spacing_mm); dilated = dist <= radius_mm.
    Same rule as the context-ablation distance (0 inside the mask, so the
    original mask is always contained). Empty masks are returned unchanged."""
    from scipy.ndimage import distance_transform_edt
    inside = np.asarray(mask) > 0.5
    if not inside.any():
        return np.asarray(mask, dtype=np.float32)
    dist = distance_transform_edt(~inside, sampling=float(spacing_mm))
    return (dist <= float(radius_mm)).astype(np.float32)


def mask_threshold_for(args, suffix):
    """--mask_thresholds entry for this --mask_suffix entry, or None (= no threshold,
    clip-only previous behaviour)."""
    th = getattr(args, "mask_thresholds", None)
    if th is None:
        return None
    return dict(zip(getattr(args, "mask_suffix", ["_mask"]), th)).get(suffix)


def effective_n_mask_channels(args):
    """Number of mask channels actually produced: 1 with --mask_union, else one per
    --mask_suffix entry. Used for in_channels and the head's pooled width."""
    if getattr(args, "mask_union", False):
        return 1
    return len(getattr(args, "mask_suffix", ["_mask"]))


def load_mask_array(patch_path, args, suffix="_mask", dilate=True, threshold="auto"):
    """Loads the segmentation mask paired with this patch, if one exists.
    Spatial-only preprocessing (resample with NEAREST -- never linear, this
    is a binary label -- and crop/pad with background=0), matching the
    image's own crop/pad geometry exactly. Returns None if no mask file
    exists for this patch -- the caller decides how to handle that (see
    DownstreamDataset: a hard error for mask injection / context ablation,
    a warned all-ones fallback for pooling only).

    suffix (default '_mask', the aneurysm mask, unchanged from before):
    any '<stem><suffix>.npy'/'.nii.gz' companion file works -- '_vessel'
    for the vessel mask, '_vesselness' for a generate_vesselness_mask.py
    output, or any other suffix present next to the patch. See
    --mask_suffix (nargs='+', default ['_mask']) for how multiple
    suffixes get loaded and combined -- this function loads exactly ONE
    at a time; DownstreamDataset/EvaluationDataset call it once per
    requested suffix.
    """
    mask_path = get_named_mask_path(patch_path, suffix)
    if not os.path.exists(mask_path):
        return None

    if mask_path.endswith(".npy"):
        mask = np.load(mask_path).astype(np.float32)
    else:
        img = sitk.ReadImage(mask_path)
        if args.target_spacing_mm is not None:
            img = resample_isotropic(img, args.target_spacing_mm, 0.0, interpolator=sitk.sitkNearestNeighbor)
        mask = sitk.GetArrayFromImage(img).astype(np.float32)

    mask = center_crop_or_pad(mask, (args.patch_size_vox,) * 3, pad_value=0.0)
    # --mask_thresholds (threshold="auto": look up this suffix) or an explicit threshold
    # (context-ablation / sphere callers): binary (value > t), STRICT. None: clip only.
    if threshold == "auto":
        threshold = mask_threshold_for(args, suffix)
    if threshold is not None:
        mask = (mask > float(threshold)).astype(np.float32)
    else:
        mask = np.clip(mask, 0.0, 1.0).astype(np.float32)

    # --mask_dilate_mm: only for the suffixes in --mask_dilate_suffix, and never for the
    # context-ablation mask (load_context_mask passes dilate=False). getattr defaults keep
    # configs from before this option working unchanged (no dilation).
    r = getattr(args, "mask_dilate_mm", 0.0) or 0.0
    if dilate and r > 0 and suffix in getattr(args, "mask_dilate_suffix", ["_mask"]):
        mask = dilate_mask_mm(mask, r, args.mask_dilate_spacing_mm)
    return mask


# --------------------------------------------------------------------------
# Context ablation (see --context_ablation)
# --------------------------------------------------------------------------

def validate_injection_masks(records, args, label="records"):
    """Pre-flight for --mask_injection concat/mask_only: every record needs
    every --mask_suffix file. A missing file would otherwise be fed to the
    encoder as an all-ones volume (garbage input), so it is a hard error."""
    if getattr(args, "mask_injection", "none") not in ("concat", "mask_only"):
        return
    suffixes = getattr(args, "mask_suffix", ["_mask"])
    bad = [(p_, sfx) for p_, _t in records for sfx in suffixes
           if not os.path.exists(get_named_mask_path(p_, sfx))]
    if bad:
        shown = "\n".join(f"  {p_}: missing '{sfx}'" for p_, sfx in bad[:10])
        raise ValueError(
            f"--mask_injection {args.mask_injection} needs {suffixes} for every record, but "
            f"{len(bad)} file(s) are missing among {len(records)} {label}:\n{shown}"
            + ("\n  ..." if len(bad) > 10 else "")
        )


def context_ablation_active(args):
    return getattr(args, "context_ablation", "none") not in (None, "none")


def resolve_context_fill(arr, args):
    """Fill value in the model's input space (called on the preprocessed,
    un-augmented patch so input_norm 'none' uses the patch's own minimum,
    exactly like load_and_preprocess' padding)."""
    f = getattr(args, "context_fill", "pad")
    if f is None or str(f).lower() == "pad":
        return 0.0 if args.input_norm == "hu" else float(arr.min())
    return float(f)


def context_mask_suffixes(args):
    s = getattr(args, "context_mask_suffix", ["_mask"])
    return [s] if isinstance(s, str) else list(s)   # older configs saved a single string


def context_mask_thresholds(args):
    t = getattr(args, "context_mask_thresholds", None)
    return [0.5] * len(context_mask_suffixes(args)) if t is None else [float(x) for x in t]


def load_context_mask(path, args):
    """Binary region mask for --context_ablation (D,H,W float 0/1, same crop/pad
    geometry as the patch): the UNION of the --context_mask_suffix masks, each
    binarised as (value > --context_mask_thresholds), never dilated. With the
    defaults ('_mask', 0.5) this is exactly the previous (> 0.5) IA mask.
    Missing file -> error (never an all-ones fallback: that would silently
    turn an ablation run into a no-op / garbage)."""
    out = None
    for suffix, t in zip(context_mask_suffixes(args), context_mask_thresholds(args)):
        m = load_mask_array(path, args, suffix=suffix, dilate=False, threshold=t)  # RAW, undilated
        if m is None:
            raise FileNotFoundError(
                f"--context_ablation {getattr(args, 'context_ablation', 'none')} needs '{suffix}' "
                f"for every record, but {get_named_mask_path(path, suffix)} does not exist."
            )
        out = m if out is None else np.maximum(out, m)
    return out


def context_keep_region(ia_mask, args):
    """Boolean (D,H,W) array: True where the CTA voxel is KEPT.

    dist = distance_transform_edt(mask == 0, sampling=spacing) in mm, 0 inside
    the aneurysm. keep: dist <= r; hide: dist > r."""
    from scipy.ndimage import distance_transform_edt
    mode = args.context_ablation
    r = float(args.context_radius_mm)
    spacing = float(args.context_spacing_mm)
    inside = np.asarray(ia_mask) > 0.5
    if not inside.any():
        raise ValueError("aneurysm mask is empty after crop/pad -- cannot compute distances")
    dist = distance_transform_edt(~inside, sampling=spacing)
    if mode == "keep":
        return dist <= r
    if mode == "hide":
        return dist > r
    raise ValueError(f"unknown --context_ablation {mode!r}")


def apply_context_keep(arr, keep, fill):
    """arr (1,D,H,W) or (D,H,W); keep: (D,H,W) bool or soft (thresholded at 0.5)."""
    keep = np.asarray(keep) > 0.5
    return np.where(keep, arr, np.float32(fill)).astype(np.float32)


# --------------------------------------------------------------------------
# Spherical regions (--context_region sphere, --mask_shape sphere)
# --------------------------------------------------------------------------

def _ball_through(P):
    """Smallest ball with ALL points of P (1..4 points, (k,3)) on its boundary: its
    centre lies in the affine hull of P (least squares, so degenerate sets still give a
    finite answer; containment is enforced afterwards in min_enclosing_sphere)."""
    p0 = P[0]
    if len(P) == 1:
        return p0.copy(), 0.0
    A = P[1:] - p0
    b = 0.5 * np.einsum("ij,ij->i", A, A)
    lam = np.linalg.lstsq(A @ A.T, b, rcond=None)[0]
    c = p0 + A.T @ lam
    return c, float(np.sqrt(((P - c) ** 2).sum(axis=1).max()))


def _welzl_center(P, rng):
    """Welzl's randomised incremental minimum enclosing ball in 3-D, written as the
    iterative move-to-front form with boundary sets of size <= 4 (expected O(n))."""
    P = P[rng.permutation(len(P))]
    tol = 1e-9 * max(float(np.ptp(P, axis=0).max()), 1e-9)

    def outside(p, c, r):
        return float(np.sqrt(((p - c) ** 2).sum())) > r + tol

    c, r = P[0].copy(), 0.0
    for i in range(1, len(P)):
        if outside(P[i], c, r):
            c, r = P[i].copy(), 0.0
            for j in range(i):
                if outside(P[j], c, r):
                    c, r = _ball_through(P[[i, j]])
                    for k in range(j):
                        if outside(P[k], c, r):
                            c, r = _ball_through(P[[i, j, k]])
                            for l in range(k):
                                if outside(P[l], c, r):
                                    c, r = _ball_through(P[[i, j, k, l]])
    return c


def _slsqp_center(P, c0):
    """Convex polish: min t s.t. |p_i - c|^2 <= t (exact optimum of the same problem;
    removes any floating-point / degeneracy slack left by the combinatorial step)."""
    from scipy.optimize import minimize
    mu = P.mean(axis=0)
    Q = P - mu
    x0 = np.r_[c0 - mu, ((Q - (c0 - mu)) ** 2).sum(axis=1).max()]
    cons = {"type": "ineq",
            "fun": lambda x: x[3] - ((Q - x[:3]) ** 2).sum(axis=1),
            "jac": lambda x: np.c_[2.0 * (Q - x[:3]), np.ones(len(Q))]}
    res = minimize(lambda x: x[3], x0, jac=lambda x: np.array([0.0, 0.0, 0.0, 1.0]),
                   constraints=[cons], method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    return res.x[:3] + mu


def min_enclosing_sphere(points, seed=0):
    """Minimum enclosing sphere of a 3-D point set (here: IA voxel centres in mm).
    Computed on the convex-hull vertices (the MES only depends on them) with Welzl,
    then polished by SLSQP; the returned radius is the max distance from the centre
    to EVERY input point, so containment of all points is exact by construction.
    Returns (centre (3,), radius)."""
    P = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    H = P
    if len(P) >= 5:
        try:
            from scipy.spatial import ConvexHull
            H = P[ConvexHull(P).vertices]
        except Exception:      # coplanar / collinear voxel sets: use all points
            H = P
    rng = np.random.default_rng(seed)
    c = _welzl_center(H, rng)
    if len(H) >= 2:
        c2 = _slsqp_center(H, c)
        if np.sqrt(((H - c2) ** 2).sum(1).max()) < np.sqrt(((H - c) ** 2).sum(1).max()):
            c = c2
    R = float(np.sqrt(((P - c) ** 2).sum(axis=1).max()))
    return c, R


_SPHERE_CACHE = {}


def sphere_radius_total(R_enclosing, args):
    """radius_total = R_enclosing + 0.5*voxel (voxel extent) + --context_radius_mm."""
    return float(R_enclosing) + 0.5 * float(args.context_spacing_mm) + float(args.context_radius_mm)


def sphere_region(path, ia_binary, args, cache_key):
    """Ball (bool D,H,W) for one case, from its un-augmented binary IA mask, in the
    patch grid with voxel size --context_spacing_mm (voxel centre = index*spacing).
    The enclosing sphere (centre, R) is deterministic, so it is cached per case.
    Returns (ball, info) with info = centre_mm, R_enclosing, radius_total, exceeds_patch."""
    sp = float(args.context_spacing_mm)
    shape = tuple(ia_binary.shape)
    key = (path, cache_key, sp, shape)
    if key not in _SPHERE_CACHE:
        idx = np.argwhere(np.asarray(ia_binary) > 0.5)
        if len(idx) == 0:
            raise ValueError(f"{path}: IA mask is empty after crop/pad -- cannot fit a sphere")
        pts = idx * sp
        c, R = min_enclosing_sphere(pts)
        if (np.sqrt(((pts - c) ** 2).sum(axis=1)) > R + 1e-6).any():
            raise RuntimeError(f"{path}: enclosing sphere does not contain every IA voxel centre")
        _SPHERE_CACHE[key] = (c, R)
    c, R = _SPHERE_CACHE[key]
    rt = sphere_radius_total(R, args)
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    d2 = (zz * sp - c[0]) ** 2 + (yy * sp - c[1]) ** 2 + (xx * sp - c[2]) ** 2
    ball = d2 <= rt * rt
    if not ball[np.asarray(ia_binary) > 0.5].all():          # sanity: every IA voxel inside
        raise RuntimeError(f"{path}: rasterised ball (radius_total {rt:.3f} mm) misses IA voxels")
    lo = c - rt
    hi = c + rt
    exceeds = bool((lo < -0.5 * sp).any() or (hi > (np.array(shape) - 0.5) * sp).any())
    return ball, {"centre_mm": c, "R_enclosing": R, "radius_total": rt, "exceeds_patch": exceeds}


def sphere_add_suffixes(args):
    s = getattr(args, "context_sphere_add_suffix", None)   # absent in older configs -> off
    if not s:
        return []
    return [s] if isinstance(s, str) else list(s)


def sphere_add_thresholds(args):
    t = getattr(args, "context_sphere_add_thresholds", None)
    return [0.5] * len(sphere_add_suffixes(args)) if t is None else [float(x) for x in t]


def load_sphere_add_mask(path, args):
    """--context_sphere_add_suffix: extra region(s) (e.g. the vessel mask) UNIONED with the
    enclosing ball of --context_region sphere. Each binarised with
    --context_sphere_add_thresholds (strict >), unioned, then dilated by
    --context_sphere_add_dilate_mm (EDT, --context_spacing_mm). NOT used to fit the ball.
    Returns a bool (D,H,W) array, or None when the option is off. Missing file -> error."""
    out = None
    for suffix, t in zip(sphere_add_suffixes(args), sphere_add_thresholds(args)):
        m = load_mask_array(path, args, suffix=suffix, dilate=False, threshold=t)
        if m is None:
            raise FileNotFoundError(
                f"--context_sphere_add_suffix needs '{suffix}' for every record, but "
                f"{get_named_mask_path(path, suffix)} does not exist.")
        out = m if out is None else np.maximum(out, m)
    if out is None:
        return None
    r = float(getattr(args, "context_sphere_add_dilate_mm", 0.0) or 0.0)
    if r > 0:
        out = dilate_mask_mm(out, r, args.context_spacing_mm)
    return np.asarray(out) > 0.5


def compute_context_keep(path, args, return_info=False):
    """Keep-region (bool D,H,W, True = CTA voxel kept) for --context_ablation, from
    the un-augmented --context_mask_suffix mask(s): EDT region (--context_region mask)
    or enclosing-sphere ball (--context_region sphere), optionally unioned with
    --context_sphere_add_suffix (e.g. dilated vessel mask)."""
    region_mask = load_context_mask(path, args)
    info = {}
    if getattr(args, "context_region", "mask") == "sphere":
        ball, info = sphere_region(path, region_mask, args,
                                   (tuple(context_mask_suffixes(args)), tuple(context_mask_thresholds(args))))
        add = load_sphere_add_mask(path, args)
        if add is not None:
            info = dict(info, add_frac=float(add.mean()), add_outside_ball_frac=float((add & ~ball).mean()))
            ball = ball | add
        keep = ball if args.context_ablation == "keep" else ~ball
    else:
        keep = context_keep_region(region_mask, args)
    return (keep, info) if return_info else keep


def mask_shape_sphere_channel(path, args, suffix, return_info=False):
    """--mask_shape sphere: the IA channel replaced by its enclosing ball (float 0/1).
    IA binarised with its --mask_thresholds entry (default > 0.5), never dilated."""
    t = mask_threshold_for(args, suffix)
    t = 0.5 if t is None else t
    ia = load_mask_array(path, args, suffix=suffix, dilate=False, threshold=t)
    if ia is None:
        raise FileNotFoundError(f"{path}: '{suffix}' is missing but --mask_shape sphere needs it")
    ball, info = sphere_region(path, ia, args, ((suffix,), (float(t),)))
    ball = ball.astype(np.float32)
    return (ball, info) if return_info else ball


def load_mask_channels(path, args, like, pool_type):
    """All mask channels for one case, BEFORE augmentation, in --mask_suffix order:
    load_mask_array (crop/pad, --mask_thresholds or clip, --mask_dilate_mm), the first
    channel replaced by its ball with --mask_shape sphere, then --mask_union (voxel-wise
    max). Missing file: hard error for --mask_injection concat/mask_only, warned
    all-ones channel for pooling-only use. Shared by DownstreamDataset and
    eval_finetune.EvaluationDataset."""
    mask_injection = getattr(args, "mask_injection", "none")
    suffixes = getattr(args, "mask_suffix", ["_mask"])
    if not (pool_type in ("masked_avg", "dual") or mask_injection != "none"):
        return [np.ones_like(like)]   # unused downstream; keeps mask_t's shape consistent
    masks = []
    for k, suffix in enumerate(suffixes):
        if k == 0 and getattr(args, "mask_shape", "mask") == "sphere":
            m = mask_shape_sphere_channel(path, args, suffix)
        else:
            m = load_mask_array(path, args, suffix=suffix)
        if m is None and mask_injection in ("concat", "mask_only"):
            raise FileNotFoundError(
                f"{path}: '{suffix}' mask file is missing but --mask_injection "
                f"{mask_injection} feeds it to the encoder as INPUT -- an all-ones "
                f"fallback would be garbage input, so this is a hard error."
            )
        if m is None:
            print(f"[WARN] {path}: no '{suffix}' mask file exists but one is needed here "
                  f"(--pool_type {pool_type!r} and/or --mask_injection {mask_injection!r}) -- that "
                  f"channel will be an all-ones (uninformative) volume for this sample, which "
                  f"silently degrades masked_avg/dual pooling to a plain global average for it.")
            m = np.ones_like(like)
        masks.append(m)
    if getattr(args, "mask_union", False) and len(masks) > 1:
        masks = [np.max(np.stack(masks, axis=0), axis=0).astype(np.float32)]
    return masks


def _pct(vals):
    v = np.asarray(vals, dtype=float)
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return "min {:.3f} | p25 {:.3f} | median {:.3f} | p75 {:.3f} | max {:.3f}".format(*q)


def report_region_stats(records, args, label):
    """Per-split log of the un-augmented regions: hidden fraction of the patch (context
    ablation), radius_total distribution (sphere modes), and a warning for balls that
    extend beyond the patch. Also fills the per-case sphere cache. No-op otherwise."""
    ctx = context_ablation_active(args)
    ms = getattr(args, "mask_shape", "mask") == "sphere"
    if not (ctx or ms) or len(records) == 0:
        return
    hid, rt, ms_frac, ms_rt, over, add_out, add_empty = [], [], [], [], [], [], []
    for path, _t in records:
        cid = os.path.basename(path)
        if ctx:
            keep, info = compute_context_keep(path, args, return_info=True)
            hid.append(1.0 - float(np.asarray(keep).mean()))
            if "add_frac" in info:
                add_out.append(info["add_outside_ball_frac"])
                if info["add_frac"] == 0:
                    add_empty.append(cid)
            if info:
                rt.append(info["radius_total"])
                if info["exceeds_patch"]:
                    over.append((cid, round(info["radius_total"], 2)))
        if ms:
            ball, info = mask_shape_sphere_channel(path, args, args.mask_suffix[0], return_info=True)
            ms_frac.append(float(ball.mean()))
            ms_rt.append(info["radius_total"])
            if info["exceeds_patch"] and not ctx:
                over.append((cid, round(info["radius_total"], 2)))
    n = len(records)
    if ctx:
        print(f"[regions] {label} (n={n}) context_ablation {args.context_ablation} "
              f"({getattr(args, 'context_region', 'mask')}, r={args.context_radius_mm} mm, "
              f"masks {context_mask_suffixes(args)}): fraction of patch FILLED: {_pct(hid)}")
        if rt:
            print(f"[regions] {label} radius_total (mm): {_pct(rt)}")
        if add_out:
            print(f"[regions] {label} + {sphere_add_suffixes(args)} (dilated "
                  f"{getattr(args, 'context_sphere_add_dilate_mm', 0.0)} mm): fraction of patch "
                  f"added OUTSIDE the ball: {_pct(add_out)}")
        if add_empty:
            print(f"[WARN] {label}: {len(add_empty)}/{n} cases have an EMPTY "
                  f"{sphere_add_suffixes(args)} mask (only the ball is filled), e.g. {add_empty[:5]}")
    if ms:
        print(f"[regions] {label} (n={n}) mask_shape sphere on '{args.mask_suffix[0]}' "
              f"(margin {args.context_radius_mm} mm): radius_total (mm): {_pct(ms_rt)}; "
              f"fraction of patch inside the ball: {_pct(ms_frac)}")
    if over:
        print(f"[WARN] {label}: {len(over)}/{n} balls extend BEYOND the patch "
              f"(radius_total too large for --patch_size_vox), e.g. {over[:5]}")


def validate_context_masks(records, args, label="records"):
    """Pre-flight for --context_ablation: every record needs a non-empty
    aneurysm mask. Errors up front (listing offenders) instead of crashing
    mid-epoch. No-op when ablation is off."""
    if not context_ablation_active(args):
        return
    bad = []
    for path, _t in records:
        try:
            m = load_context_mask(path, args)
            if not (m > 0.5).any():
                bad.append((path, "mask is empty after crop/pad to --patch_size_vox"))
        except FileNotFoundError:
            bad.append((path, "missing mask file"))
        for sfx in sphere_add_suffixes(args):
            if not os.path.exists(get_named_mask_path(path, sfx)):
                bad.append((path, f"missing '{sfx}' (--context_sphere_add_suffix)"))
    if bad:
        shown = "\n".join(f"  {p}: {why}" for p, why in bad[:10])
        raise ValueError(
            f"--context_ablation {args.context_ablation}: {len(bad)}/{len(records)} {label} have "
            f"no usable {context_mask_suffixes(args)} region mask:\n{shown}"
            + ("\n  ..." if len(bad) > 10 else "")
        )
    print(f"[context_ablation] {args.context_ablation} r={args.context_radius_mm} mm "
          f"(voxel {args.context_spacing_mm} mm, fill={getattr(args, 'context_fill', 'pad')}): "
          f"region mask {context_mask_suffixes(args)} found and non-empty "
          f"for all {len(records)} {label}.")