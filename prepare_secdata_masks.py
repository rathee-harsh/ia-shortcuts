#!/usr/bin/env python3
"""
Aneurysm masks for the SECDATA patches: read each case's segmentation and write <id>_mask.npy on
exactly the grid of its <id>.npy patch (same centre point, 32 mm at 0.5 mm, same orientation;
nearest neighbour). Run after prepare_secdata_patches.py; it reads data/cases.csv.

Expected naming (the only place looked at):
    <mask_dir>/<Patient_ID>_<IA_ID>.seg.nrrd      (Patient_ID, IA_ID exactly as in the sheet)
    .nrrd or .nii.gz with the same name also work (plain label / binary masks).
A case without such a file gets no mask (counted at the end); nothing else is searched.

Which voxels: all segments of the file (or only those whose name matches --segment_regex), then
the connected component that contains / is nearest to the clicked point. Skipped if that is more
than --max_dist_mm from the point. --recentre also re-cuts <id>.npy centred on the mask centroid
(as the Bo patches were); delete old eval/ predictions afterwards.

Outputs: <patch_dir>/<id>_mask.npy (float32 0/1), <out_dir>/masks.csv (file, segments used,
distance point -> mask, voxels), <out_dir>/masks_skipped.csv.

    python prepare_secdata_masks.py --mask_dir /nfs/home/<you>/masks
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_secdata_patches import ensure_3d, extract_patch, output_direction, read_ct   # noqa: E402

sitk.ProcessObject_SetGlobalWarningDisplay(False)

MASK_EXTS = (".seg.nrrd", ".nrrd", ".nii.gz")


def find_seg(row, mask_dir):
    for ext in MASK_EXTS:
        p = os.path.join(mask_dir, f"{row['Patient_ID']}_{row['IA_ID']}{ext}")
        if os.path.isfile(p):
            return p
    return None


def read_mask(path, segment_regex):
    """-> (binary uint8 image on the segmentation's own grid, names of the segments used)"""
    seg = sitk.ReadImage(path)
    keys = set(seg.GetMetaDataKeys())
    ref = sitk.VectorIndexSelectionCast(seg, 0) if seg.GetNumberOfComponentsPerPixel() > 1 else seg
    arr = sitk.GetArrayFromImage(seg)
    if arr.ndim == 3:
        arr = arr[..., None]                                  # (z, y, x, layer)
    segs, i = [], 0
    while f"Segment{i}_ID" in keys or f"Segment{i}_Name" in keys:
        g = lambda k, d: seg.GetMetaData(f"Segment{i}_{k}") if f"Segment{i}_{k}" in keys else d
        segs.append((g("Name", f"Segment_{i}"), int(g("LabelValue", "1")), int(g("Layer", "0"))))
        i += 1
    if segs:
        use = [s for s in segs if not segment_regex or re.search(segment_regex, s[0], re.I)]
        if not use:
            raise ValueError(f"no segment matches --segment_regex (segments: {[s[0] for s in segs]})")
        m = np.zeros(arr.shape[:3], bool)
        for _, value, layer in use:
            m |= arr[..., layer] == value
        names = [s[0] for s in use]
    else:                                                     # plain label map / binary mask
        m, names = arr.max(axis=-1) > 0, ["(no segment metadata: all voxels > 0)"]
    out = sitk.GetImageFromArray(m.astype(np.uint8))
    out.CopyInformation(ref)
    return out, names


def pick_component(mask, point):
    """component containing / nearest to the point -> (uint8 image, distance mm, voxels, centroid LPS)"""
    cc = sitk.ConnectedComponent(mask)
    lab = sitk.GetArrayFromImage(cc)
    if lab.max() == 0:
        raise ValueError("segmentation is empty")
    zyx = np.argwhere(lab > 0)
    D = np.asarray(mask.GetDirection()).reshape(3, 3)
    phys = np.asarray(mask.GetOrigin()) + (zyx[:, ::-1] * np.asarray(mask.GetSpacing())) @ D.T
    d = np.linalg.norm(phys - point, axis=1)
    labels_at = lab[tuple(zyx.T)]
    best = labels_at[np.argmin(d)]
    sel = labels_at == best
    comp = sitk.GetImageFromArray((lab == best).astype(np.uint8))
    comp.CopyInformation(mask)
    return comp, float(d.min()), int(sel.sum()), phys[sel].mean(axis=0), int(lab.max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="data", help="folder with cases.csv (prepare_secdata_patches.py --out_dir)")
    ap.add_argument("--patch_dir", default=None, help="default <out_dir>/patches_05_32")
    ap.add_argument("--mask_dir", required=True, help="folder with <Patient_ID>_<IA_ID>.seg.nrrd")
    ap.add_argument("--segment_regex", default=None, help="only segments whose name matches, e.g. 'aneurysm|IA'")
    ap.add_argument("--max_dist_mm", type=float, default=10.0)
    ap.add_argument("--recentre", action="store_true", help="also re-cut <id>.npy centred on the mask centroid")
    ap.add_argument("--overwrite", action="store_true", help="redo cases that already have a mask")
    ap.add_argument("--patch_size_mm", type=float, nargs=3, default=[32.0, 32.0, 32.0])
    ap.add_argument("--target_spacing_mm", type=float, nargs=3, default=[0.5, 0.5, 0.5])
    ap.add_argument("--pad_value", type=float, default=-1000.0)
    ap.add_argument("--orient", default="LPS", help="must be the same as for prepare_secdata_patches.py")
    a = ap.parse_args()

    pdir = a.patch_dir or os.path.join(a.out_dir, "patches_05_32")
    cases_csv = os.path.join(a.out_dir, "cases.csv")
    cases = pd.read_csv(cases_csv, dtype=str)
    done, skipped, n_none = [], [], 0
    for k, r in cases.iterrows():
        mpath = os.path.join(pdir, r["id"] + "_mask.npy")
        if os.path.exists(mpath) and not a.overwrite:
            continue
        seg_path = find_seg(r, a.mask_dir)
        if seg_path is None:
            n_none += 1
            continue
        point = np.array([float(v) for v in r["point_lps_mm"].split()])
        try:
            mask, names = read_mask(seg_path, a.segment_regex)
            comp, dist, nvox, centroid, ncomp = pick_component(mask, point)
        except Exception as e:                                # noqa: BLE001
            skipped.append({"id": r["id"], "seg": seg_path, "reason": f"{type(e).__name__}: {e}"}); continue
        if dist > a.max_dist_mm:
            skipped.append({"id": r["id"], "seg": seg_path,
                            "reason": f"nearest mask voxel {dist:.1f} mm from the point (> --max_dist_mm)"}); continue

        centre = point
        if a.recentre:
            img = ensure_3d(read_ct(r["ct"]), r["id"])
            centre = centroid
            patch = extract_patch(img, centre, a.patch_size_mm, a.target_spacing_mm,
                                  output_direction(img, a.orient), sitk.sitkLinear, a.pad_value)
            np.save(os.path.join(pdir, r["id"] + ".npy"), sitk.GetArrayFromImage(patch).astype(np.float32))
            cases.loc[k, "point_lps_mm"] = " ".join(f"{v:.2f}" for v in centre)
            cases.loc[k, "centre"] = "mask centroid"
        m = extract_patch(comp, centre, a.patch_size_mm, a.target_spacing_mm,
                          output_direction(comp, a.orient), sitk.sitkNearestNeighbor, 0)
        m = (sitk.GetArrayFromImage(m) > 0).astype(np.float32)
        np.save(mpath, m)
        done.append({"id": r["id"], "seg": seg_path, "segments": "; ".join(names),
                     "components": ncomp, "point_to_mask_mm": round(dist, 2), "mask_voxels_seg": nvox,
                     "mask_voxels_patch": int(m.sum()), "recentred": a.recentre})
        print(f"{r['id']:20s} mask {int(m.sum()):6d} vox  point->mask {dist:4.1f} mm  "
              f"{ncomp} component(s)  {os.path.basename(seg_path)}")

    pd.DataFrame(done).to_csv(os.path.join(a.out_dir, "masks.csv"), index=False)
    pd.DataFrame(skipped, columns=["id", "seg", "reason"]).to_csv(os.path.join(a.out_dir, "masks_skipped.csv"), index=False)
    if a.recentre and done:
        cases.to_csv(cases_csv, index=False)
    print(f"\n{len(done)} masks written, {len(skipped)} skipped (masks_skipped.csv), "
          f"{n_none} cases without a segmentation file -> {pdir}")


if __name__ == "__main__":
    main()