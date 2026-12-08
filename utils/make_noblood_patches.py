#!/usr/bin/env python3
"""
Counterfactual patches for the 'is it blood?' test: the blood-candidate tissue is replaced by
brain-like tissue (--mode erase), or -- as the control -- the SAME number of random non-blood
voxels at the same distances from the aneurysm is replaced in the same way (--mode control).
The rupture-status models are then simply re-scored on these patch folders
(eval_external_rupture.py). If p(ruptured) / AUROC drop much more for 'erase' than for
'control', the models depend on the blood-candidate tissue.

Blood candidate ('hyperdense', the same definition as the Grad-CAM tissue analysis):
  HU after Gaussian smoothing (sigma 1 voxel) in [--hu_lo, --hu_hi] (default 50-100 HU), and NOT
  - the aneurysm (<id>_mask > 0.5),
  - lumen / bone (smoothed HU > 150),
  - vessels (<id>_vesselness > 0, the existing IA-connected Frangi masks),
  - within --rim_mm (1 mm) of any of these (partial-volume edges),
  optionally only within --max_dist_mm of the aneurysm, and connected components smaller than
  --min_voxels removed; then grown by --grow_vox (1) voxel into free tissue, because the selection
  uses smoothed HU and the clot's raw-HU edge would otherwise survive as a faint halo.
  NOTE: hyperdense tissue within --rim_mm of the aneurysm / vessels is NOT erased (it cannot be
  told apart from partial volume); lower --rim_mm (e.g. 0.5) for a sensitivity run.
Fill ('brain-like'): the patch's own median brain HU (20-50 HU class, outside all the above)
plus spatially correlated noise with the same SD as that tissue's high-frequency residual
(default 35 HU / SD 10 if a patch has < 500 brain voxels). Only the selected voxels change;
everything else -- including the aneurysm and vessels -- is bit-identical.

Control: from the voxels that are none of the above and not blood (brain / CSF / low), draw
per distance band to the aneurysm (0-2, 2-5, 5-10, >10 mm) as many voxels as the blood mask has
in that band (after growing), as compact clusters (seed voxel + 26-neighbourhood), then fill
them identically. If a band lacks candidates the shortfall is logged (control_shortfall_vox). --seed makes it reproducible; run several seeds for a spread.

Output (--out_dir): <id>.npy (modified CT), copies (or --link symlinks) of <id>_mask.npy and
<id>_vesselness.npy from the original folder, and changes.csv (per case: voxels / ml replaced,
share of the 10 mm shell, fill mean / SD). The folder is a drop-in patch set for
eval_external_rupture.py / gradcam_rupture.py.

Usage:
  python make_noblood_patches.py --patch_dir /path/patches_05_32 --out_dir /path/patches_05_32_noblood
  python make_noblood_patches.py --patch_dir /path/patches_05_32 --out_dir /path/patches_05_32_ctrl1 \\
      --mode control --seed 1
"""
import os
import re
import glob
import shutil
import zlib
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, binary_dilation

COMPANION = re.compile(r"_(mask|vessel|vesselness|axis|artery)(_[A-Za-z0-9]+)*$")
BANDS = [(0, 2), (2, 5), (5, 10), (10, np.inf)]


def tissue(hu, ia, ves, a):
    h = gaussian_filter(hu, sigma=1.0)
    lumen = (h > 150) & ~ia
    struct = ia | lumen | ves
    rim = (distance_transform_edt(~struct, sampling=a["spacing"]) <= a["rim_mm"]) & ~struct
    free = ~(struct | rim)
    blood = free & (h >= a["hu_lo"]) & (h <= a["hu_hi"])
    dist_ia = distance_transform_edt(~ia, sampling=a["spacing"])
    if a["max_dist_mm"] is not None:
        blood &= dist_ia <= a["max_dist_mm"]
    if a["min_voxels"] > 1 and blood.any():
        lab, n = label(blood)
        sizes = np.bincount(lab.ravel())
        small = np.where(sizes < a["min_voxels"])[0]
        small = small[small > 0]
        if len(small):
            blood[np.isin(lab, small)] = False
    if a["grow_vox"] > 0 and blood.any():
        # the selection uses SMOOTHED HU; grow by a voxel (only into 'free' tissue) so the clot's
        # raw-HU edge does not survive as a faint hyperdense halo around the erased region
        blood = binary_dilation(blood, iterations=a["grow_vox"]) & free
    brain = free & ~blood & (h >= 20) & (h < 50)
    return blood, brain, free, dist_ia


def fill_values(hu, brain, n, rng):
    """Median brain HU + spatially correlated noise with the brain tissue's residual SD."""
    if brain.sum() >= 500:
        med = float(np.median(hu[brain]))
        sd = float(np.std((hu - gaussian_filter(hu, 1.0))[brain]))
    else:
        med, sd = 35.0, 10.0
    noise = gaussian_filter(rng.standard_normal(hu.shape), 0.7)
    noise *= sd / max(float(noise.std()), 1e-6)
    return med, sd, noise


_OFFS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


def control_mask(blood, free, dist_ia, rng):
    """Random non-blood voxels, same count per distance band as the blood mask, grown as small
    compact clusters (seed voxel + its 26-neighbourhood within the candidate set). Returns the
    mask and the total shortfall (voxels that could not be matched because a band had too few
    candidates; 0 in normal cases)."""
    pool = free & ~blood
    out = np.zeros_like(blood)
    shape = np.array(blood.shape)
    short = 0
    for lo, hi in BANDS:
        band = (dist_ia > lo) & (dist_ia <= hi) if lo > 0 else (dist_ia <= hi)
        need = int((blood & band).sum())
        if need == 0:
            continue
        cand = pool & band & ~out
        idx = np.flatnonzero(cand)
        if len(idx) <= need:                       # not enough room: take everything there is
            out.flat[idx] = True
            short += need - len(idx)
            continue
        got = np.zeros(blood.size, bool)
        n_got = 0
        for s_ in rng.permutation(idx):
            if n_got >= need:
                break
            if got[s_]:
                continue
            nb = np.array(np.unravel_index(s_, blood.shape)) + _OFFS
            nb = nb[((nb >= 0) & (nb < shape)).all(axis=1)]
            fl = np.ravel_multi_index(nb.T, blood.shape)
            fl = fl[cand.flat[fl] & ~got[fl]]
            got[fl] = True
            n_got += len(fl)
        sel = np.flatnonzero(got)
        if len(sel) > need:                        # trim to the exact count
            sel = rng.choice(sel, need, replace=False)
        out.flat[sel] = True
    return out, short


def one(job):
    path, a = job
    cid = os.path.basename(path)[:-4]
    stem = path[:-4]
    rng = np.random.default_rng([a["seed"], zlib.crc32(cid.encode())])   # reproducible per case
    row = {"case_id": cid}
    outs = [os.path.join(a["out_dir"], cid + suf + ".npy") for suf in ("", "_mask", "_vesselness")]
    try:
        hu = np.load(path).astype(np.float32)
        ia = np.load(stem + "_mask.npy") > 0.5
        vfile = stem + "_vesselness.npy"
        if not os.path.exists(vfile):
            raise FileNotFoundError("no _vesselness file")
        ves = np.load(vfile) > 0
        if not (hu.shape == ia.shape == ves.shape):
            raise ValueError(f"shape mismatch: patch {hu.shape}, mask {ia.shape}, vesselness {ves.shape}")
        if not ia.any():
            raise ValueError("empty aneurysm mask")
    except Exception as e:
        row["error"] = str(e)
        for f in outs:                           # never leave a stale file from an earlier run
            if os.path.lexists(f):
                os.remove(f)
        return row
    blood, brain, free, dist_ia = tissue(hu, ia, ves, a)
    short = 0
    if a["mode"] == "erase":
        target = blood
    else:
        target, short = control_mask(blood, free, dist_ia, rng)
    med, sd, noise = fill_values(hu, brain, int(target.sum()), rng)
    out = hu.copy()
    out[target] = med + noise[target]
    vox_ml = a["spacing"] ** 3 / 1000.0
    shell = (dist_ia <= 10) & ~ia
    row.update(n_blood_vox=int(blood.sum()), n_replaced_vox=int(target.sum()),
               replaced_ml=float(target.sum()) * vox_ml,
               blood_share_10mm=float((blood & shell).sum()) / max(int(shell.sum()), 1),
               control_shortfall_vox=short, fill_median_hu=med, fill_sd_hu=sd)
    np.save(os.path.join(a["out_dir"], cid + ".npy"), out.astype(np.load(path, mmap_mode="r").dtype))
    for suf in ("_mask", "_vesselness"):
        src = stem + suf + ".npy"
        dst = os.path.join(a["out_dir"], cid + suf + ".npy")
        if os.path.lexists(dst):
            os.remove(dst)
        if a["link"]:
            os.symlink(os.path.abspath(src), dst)
        else:
            shutil.copy2(src, dst)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch_dir", required=True, help="original patches (<id>.npy + _mask + _vesselness)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["erase", "control"], default="erase")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hu_lo", type=float, default=50.0)
    ap.add_argument("--hu_hi", type=float, default=100.0)
    ap.add_argument("--rim_mm", type=float, default=1.0)
    ap.add_argument("--max_dist_mm", type=float, default=None, help="only blood within this distance of the IA")
    ap.add_argument("--min_voxels", type=int, default=1, help="drop blood components smaller than this")
    ap.add_argument("--grow_vox", type=int, default=1,
                    help="grow the blood mask by this many voxels into free tissue (removes the raw-HU halo)")
    ap.add_argument("--spacing_mm", type=float, default=0.5)
    ap.add_argument("--link", action="store_true", help="symlink _mask/_vesselness instead of copying")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if os.path.abspath(a.out_dir) == os.path.abspath(a.patch_dir):
        raise SystemExit("--out_dir must differ from --patch_dir (originals are never overwritten)")
    os.makedirs(a.out_dir, exist_ok=True)
    cfg = dict(mode=a.mode, seed=a.seed, hu_lo=a.hu_lo, hu_hi=a.hu_hi, rim_mm=a.rim_mm,
               max_dist_mm=a.max_dist_mm, min_voxels=a.min_voxels, grow_vox=a.grow_vox, spacing=a.spacing_mm,
               link=a.link, out_dir=a.out_dir)
    paths = sorted(p for p in glob.glob(os.path.join(a.patch_dir, "*.npy"))
                   if not COMPANION.search(os.path.basename(p)[:-4])
                   and os.path.exists(p[:-4] + "_mask.npy"))
    print(f"{len(paths)} patches with a mask in {a.patch_dir} | mode {a.mode} | HU {a.hu_lo:g}-{a.hu_hi:g} | "
          f"rim {a.rim_mm} mm | max_dist {a.max_dist_mm} | seed {a.seed}")
    with Pool(a.workers) as pool:
        rows = pool.map(one, [(p, cfg) for p in paths], chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "changes.csv"), index=False)
    if "error" in df.columns and df["error"].notna().any():
        bad = df[df["error"].notna()]
        print(f"[WARN] {len(bad)} cases skipped (not written), e.g. {bad[['case_id', 'error']].head(3).values.tolist()}")
    ok = df[df.get("error", pd.Series(index=df.index, dtype=object)).isna()] if "error" in df.columns else df
    print(f"wrote {len(ok)} patches to {a.out_dir} | replaced voxels per case: median "
          f"{ok['n_replaced_vox'].median():.0f} ({ok['replaced_ml'].median():.3f} ml), "
          f"zero in {(ok['n_replaced_vox'] == 0).sum()} cases | changes.csv")
    if a.mode == "control" and len(ok) and ok["control_shortfall_vox"].sum() > 0:
        print(f"[WARN] control could not match the full voxel count in "
              f"{int((ok['control_shortfall_vox'] > 0).sum())} cases (see control_shortfall_vox)")


if __name__ == "__main__":
    main()