"""
Extract paired image+mask patches from CTA volumes, processed the same way as the BO patches
(extract_files.py):

  - one patch per case, centred on the mask centroid; origin = centre - D @ (n * spacing / 2),
    so the centroid lands on voxel n/2 (32 for 64^3), exactly as in extract_files.py
    (no component filtering; a warning is printed if a mask has several separate parts)
  - image: linear interpolation, pad -1000 HU;  mask: nearest neighbour
  - saved as float32 <id>.npy (z, y, x) and float32 binary <id>_mask.npy

Differences, because the SECDATA data come from 3D Slicer rather than .nii.gz pairs:
  - input: <case>.nrrd (or a DICOM folder) + <case>.seg.nrrd. Slicer often saves the
    segmentation cropped to the segment extent. A cropped mask is used if it lies on the CT's
    voxel grid (same spacing and direction, origin on a CT voxel) and inside the scan; it is
    then placed back into a full-size mask. Otherwise the case is skipped, as in the BO script.
  - --orient: the BO script keeps the SOURCE direction, so the patch axes follow how each
    file is stored. Slicer .nrrd are usually stored LPS, so "source" would give axes flipped
    relative to the BO patches. Set --orient to the orientation code inspect_format.py reports
    for a BO .nii.gz (default LIA); "source" reproduces extract_files.py literally.
  - cases with no .seg.nrrd but a .mrk.json point get a patch centred on that point and an
    empty mask (--use_points); these are not comparable to mask-centred patches.
  - writes <out>/patches.csv (id, volume_mm3, n_parts) like the BO labels CSV; the
    stable/unstable labels come from labels.py and are joined on id separately.

    python extract_patches.py --ct_dir <dir with .nrrd + .seg.nrrd> --out patches_05_32
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import SimpleITK as sitk

sitk.ProcessObject_SetGlobalWarningDisplay(False)


def parse_args():
    p = argparse.ArgumentParser(description="Extract BO-style image+mask patches.")
    p.add_argument("--ct_dir", required=True, help="folder with <case>.nrrd (+ <case>.seg.nrrd)")
    p.add_argument("--seg_dir", default=None, help="folder with <case>.seg.nrrd if not --ct_dir")
    p.add_argument("--point_dir", default=None, help="folder with <case>.mrk.json (for --use_points)")
    p.add_argument("--use_points", action="store_true",
                   help="cases without a segmentation: centre on the .mrk.json point, empty mask")
    p.add_argument("--out", required=True)
    p.add_argument("--out_csv", default=None, help="default <out>/patches.csv")
    p.add_argument("--patch_size_mm", type=float, nargs=3, default=[32.0, 32.0, 32.0],
                   metavar=("X", "Y", "Z"))
    p.add_argument("--target_spacing_mm", type=float, nargs=3, default=[0.5, 0.5, 0.5],
                   metavar=("X", "Y", "Z"))
    p.add_argument("--pad_value", type=float, default=-1000.0)
    p.add_argument("--orient", default="LIA",
                   help="patch axis orientation code (e.g. LIA), or 'source' to keep the file's direction")
    p.add_argument("--ts_every", type=int, default=0,
                   help="testing only: prefix every N-th case Ts and the rest Tr")
    return p.parse_args()


# ----------------------------------------------------------------------------- reading

def ensure_3d(img, case):
    if img.GetDimension() == 3:
        return img
    size = list(img.GetSize())
    if size[3] != 1:
        print(f"[WARN] {case}: 4D {size}, taking the first volume")
    return sitk.Extract(img, size[:3] + [0], [0, 0, 0, 0])


def read_ct(path):
    """.nrrd/.nii.gz file, or a DICOM folder (series with the most slices)."""
    if not os.path.isdir(path):
        return sitk.ReadImage(path)
    r = sitk.ImageSeriesReader()
    best = None
    for root, _, _ in os.walk(path):
        for sid in r.GetGDCMSeriesIDs(root) or []:
            files = r.GetGDCMSeriesFileNames(root, sid)
            if best is None or len(files) > len(best):
                best = files
    if best is None:
        raise RuntimeError(f"no DICOM series under {path}")
    r.SetFileNames(best)
    return r.Execute()


def read_seg(path):
    """Slicer .seg.nrrd -> binary uint8 mask (any segment / any layer)."""
    seg = sitk.ReadImage(path)
    if seg.GetNumberOfComponentsPerPixel() > 1:              # several layers -> union
        arr = sitk.GetArrayFromImage(seg).max(-1)
        out = sitk.GetImageFromArray((arr > 0).astype(np.uint8))
        out.CopyInformation(sitk.VectorIndexSelectionCast(seg, 0))
        return out
    return sitk.Cast(seg > 0, sitk.sitkUInt8)


def same_grid(a, b, tol=1e-4):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=tol))


def mask_on_ct_grid(image, mask, tol=1e-3):
    """Return the mask on the CT grid, or None (with the reason) if it does not fit.
    A Slicer-cropped mask fits if it shares spacing and direction, its origin falls on a CT
    voxel, and it lies inside the scan; it is then pasted into an empty full-size mask."""
    if same_grid(image, mask):
        return mask, ""
    if not (np.allclose(image.GetSpacing(), mask.GetSpacing(), atol=tol)
            and np.allclose(image.GetDirection(), mask.GetDirection(), atol=tol)):
        return None, "spacing/direction differ from the CT"
    start = np.array(image.TransformPhysicalPointToContinuousIndex(mask.GetOrigin()))
    if not np.allclose(start, np.round(start), atol=1e-2):
        return None, f"origin not on a CT voxel (index {np.round(start, 3).tolist()})"
    start = np.round(start).astype(int)
    stop = start + np.array(mask.GetSize())
    if (start < 0).any() or (stop > np.array(image.GetSize())).any():
        return None, f"segmentation extends outside the scan ({start.tolist()} .. {stop.tolist()})"
    full = np.zeros(sitk.GetArrayViewFromImage(image).shape, np.uint8)       # (z, y, x)
    full[start[2]:stop[2], start[1]:stop[1], start[0]:stop[0]] = sitk.GetArrayFromImage(mask)
    out = sitk.GetImageFromArray(full)
    out.CopyInformation(image)
    return out, ""


def markup_point(path):
    with open(path) as f:
        m = json.load(f)["markups"][0]
    p = np.array(m["controlPoints"][0]["position"], float)
    if m.get("coordinateSystem", "LPS").upper() == "RAS":
        p[:2] *= -1                                                  # RAS -> LPS (ITK)
    return p


# ----------------------------------------------------------------------------- as extract_files.py


def output_direction(image, orient):
    if orient == "source":
        return np.asarray(image.GetDirection(), float)
    probe = sitk.DICOMOrient(sitk.Image([2, 2, 2], sitk.sitkUInt8), orient.upper())
    return np.asarray(probe.GetDirection(), float)


def extract_patch(image, center_phys, patch_size_mm, spacing_mm, direction, interpolator, pad):
    """extract_patch_anisotropic from extract_files.py, with the centre given as a physical
    point and the output direction passed in."""
    spacing_mm = np.asarray(spacing_mm, float)
    n = np.maximum(1, np.round(np.asarray(patch_size_mm, float) / spacing_mm).astype(int))
    D = direction.reshape(3, 3)
    origin = np.asarray(center_phys) - D @ (n * spacing_mm / 2.0)
    r = sitk.ResampleImageFilter()
    r.SetInterpolator(interpolator)
    r.SetOutputSpacing(tuple(spacing_mm.tolist()))
    r.SetSize([int(v) for v in n])
    r.SetOutputOrigin(tuple(origin.tolist()))
    r.SetOutputDirection(tuple(direction.tolist()))
    r.SetTransform(sitk.Transform(3, sitk.sitkIdentity))
    r.SetDefaultPixelValue(float(pad))
    return r.Execute(image)


# ----------------------------------------------------------------------------- per case

def process_case(case, ct_path, seg_path, mrk_path, args):
    """-> (image patch, mask patch, volume_mm3, n_parts, centre source) or None"""
    try:
        image = ensure_3d(read_ct(ct_path), case)
        mask = ensure_3d(read_seg(seg_path), case) if seg_path else None
    except Exception as e:                                           # noqa: BLE001
        print(f"[WARN] {case}: could not read ({type(e).__name__}: {e}), skipping")
        return None
    D = output_direction(image, args.orient)
    kw = dict(patch_size_mm=args.patch_size_mm, spacing_mm=args.target_spacing_mm, direction=D)

    if mask is None:                                                 # point-only fallback
        img = extract_patch(image, markup_point(mrk_path), interpolator=sitk.sitkLinear,
                            pad=args.pad_value, **kw)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        return arr, np.zeros_like(arr), float("nan"), 0, "point"

    mask, why = mask_on_ct_grid(image, mask)
    if mask is None:
        print(f"[SKIP] {case}: {why}")
        return None
    arr = sitk.GetArrayViewFromImage(mask)
    zz, yy, xx = np.nonzero(arr)
    if len(zz) == 0:
        print(f"[SKIP] {case}: empty segmentation")
        return None
    cc = sitk.ConnectedComponentImageFilter()
    cc.Execute(mask)
    n_parts = cc.GetObjectCount()
    if n_parts > 1:
        print(f"[INFO] {case}: mask has {n_parts} separate parts, centring on all of them")

    centre = mask.TransformContinuousIndexToPhysicalPoint(
        (float(xx.mean()), float(yy.mean()), float(zz.mean())))
    img = extract_patch(image, centre, interpolator=sitk.sitkLinear, pad=args.pad_value, **kw)
    msk = extract_patch(mask, centre, interpolator=sitk.sitkNearestNeighbor, pad=0.0, **kw)
    img_arr = sitk.GetArrayFromImage(img).astype(np.float32)
    msk_arr = (sitk.GetArrayFromImage(msk).astype(np.float32) > 0.5).astype(np.float32)
    volume = len(zz) * float(np.prod(mask.GetSpacing()))
    return img_arr, msk_arr, volume, n_parts, "mask"


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    n = np.maximum(1, np.round(np.array(args.patch_size_mm) / np.array(args.target_spacing_mm)).astype(int))
    print(f"patch {args.patch_size_mm} mm @ {args.target_spacing_mm} mm -> numpy (z,y,x) {n[::-1].tolist()}, "
          f"orient={args.orient}, pad={args.pad_value}")

    seg_dir = args.seg_dir or args.ct_dir
    point_dir = args.point_dir or args.ct_dir
    cts = sorted(p for p in glob.glob(os.path.join(args.ct_dir, "*.nrrd")) if not p.endswith(".seg.nrrd"))
    rows, n_skip = [], 0
    for i, ct_path in enumerate(cts):
        case = os.path.basename(ct_path)[:-len(".nrrd")]
        seg_path = os.path.join(seg_dir, case + ".seg.nrrd")
        mrk_path = os.path.join(point_dir, case + ".mrk.json")
        if not os.path.exists(seg_path):
            seg_path = None
            if not (args.use_points and os.path.exists(mrk_path)):
                print(f"[SKIP] {case}: no segmentation")
                n_skip += 1
                continue
        res = process_case(case, ct_path, seg_path, mrk_path, args)
        if res is None:
            n_skip += 1
            continue
        img, msk, vol, n_parts, src = res
        oid = (("Ts" if i % args.ts_every == 0 else "Tr") if args.ts_every else "") + case
        np.save(os.path.join(args.out, oid + ".npy"), img)
        np.save(os.path.join(args.out, oid + "_mask.npy"), msk)
        rows.append({"id": oid, "volume_mm3": round(vol, 2), "n_parts": n_parts})
        print(f"{oid:12s} centre={src:5s} HU[{img.min():.0f},{img.max():.0f}] "
              f"mask_vox={int(msk.sum())} vol={vol:.1f} mm3")

    out_csv = args.out_csv or os.path.join(args.out, "patches.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "volume_mm3", "n_parts"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} patches ({n_skip} cases skipped) -> {args.out}; list -> {out_csv}")


if __name__ == "__main__":
    main()