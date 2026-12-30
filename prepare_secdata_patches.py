#!/usr/bin/env python3
"""
SECDATA cases with only a centre-point annotation (.mrk.json) -> patches for the image CNNs.

One row per aneurysm in the sheet (.xlsx or .csv). Rows are kept when Stable_Unstable is 0 or 1
(empty = no label -> skipped). For each row: read its .mrk.json (fpath), find the CT next to it,
and cut a 32 mm patch at 0.5 mm (64^3) centred on the point -- same grid, interpolation and
padding as the Bo patches (extract_files.py). No mask exists, so only models that do not need
one can be scored: C_scratch_full and C_full_w120 (eval_external_rupture.py --only ...).

Outputs (defaults; --out_dir, --patch_dir and --labels change them):
  data/patches_05_32/<id>.npy   float32 HU, (z, y, x); masks can be added later as <id>_mask.npy
  data/labels.csv               id, ruptured (yes = unstable / 1.0, no = stable / 0.0)
  data/cases.csv                id, Patient_ID, IA_ID, label, mrk.json, CT used, point (LPS mm), notes
  data/skipped.csv              rows that could not be processed, with the reason
id = <Patient_ID>_<k> (k = 1, 2, ... per patient), so collect_rupture_stats.py's default
--group_regex groups the aneurysms of one patient in the bootstrap.

CT lookup: the non-segmentation .nrrd / .nii(.gz) in the folder of the .mrk.json (if exactly
one), else one whose name starts with the markup's prefix, else the one of type --ct_ext
(default .nrrd; for a folder holding the same scan as .nrrd and .nii.gz), else a DICOM folder; or give
--ct_column if the sheet has the CT path. One .mrk.json (one point) per aneurysm.

    python prepare_secdata_patches.py --table cases.xlsx                   # -> data/patches_05_32/
    # only rows marked for segmentation:       --only_selected
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk

sitk.ProcessObject_SetGlobalWarningDisplay(False)


# ---- patch extraction: same geometry as extract_files.py (Bo), only the output axis orientation
#      is fixed (--orient) so that patches from differently stored volumes all match the Bo patches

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


# ----


def read_table(path, sheet):
    if path.lower().endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(path, sheet_name=sheet or 0, dtype=str)
        except ImportError:
            sys.exit("reading .xlsx needs openpyxl, which is not in the container: save the sheet as "
                     ".csv (LibreOffice: File > Save As > CSV) and pass that instead")
    return pd.read_csv(path, dtype=str, sep=None, engine="python")     # , or ; separated


def markup_points(path):
    """[(label, position LPS mm)] for all control points in a Slicer .mrk.json"""
    with open(path) as f:
        doc = json.load(f)
    out = []
    for m in doc.get("markups", []):
        ras = m.get("coordinateSystem", "LPS").upper() == "RAS"
        for cp in m.get("controlPoints", []):
            if cp.get("positionStatus", "defined") != "defined":
                continue
            p = np.array(cp["position"], float)
            if ras:
                p[:2] *= -1                                     # RAS -> LPS (ITK)
            out.append((str(cp.get("label", "")), p))
    return out


CT_EXT_ORDER = [".nrrd", ".nii.gz", ".nii"]     # preference when a folder has several CT files


def find_ct(mrk_path):
    folder = os.path.dirname(mrk_path)
    imgs = [p for p in glob.glob(os.path.join(folder, "*"))
            if re.search(r"\.(nrrd|nii|nii\.gz)$", p) and not re.search(r"\.seg\.nrrd$|seg|mask|label", os.path.basename(p), re.I)]
    if len(imgs) == 1:
        return imgs[0], ""
    prefix = os.path.basename(mrk_path).split(".")[0].split("_")[0]
    same = [p for p in imgs if os.path.basename(p).startswith(prefix)]
    if len(same) == 1:
        return same[0], "CT chosen by name prefix"
    # the same scan saved twice (e.g. .nrrd and .nii.gz): take the format given by --ct_ext
    for ext in CT_EXT_ORDER:
        hits = [p for p in imgs if p.endswith(ext)]
        if len(hits) == 1:
            others = ", ".join(os.path.basename(p) for p in imgs if p != hits[0])
            return hits[0], f"{os.path.basename(hits[0])} used (also present: {others})"
    if len(imgs) > 1:
        return None, f"{len(imgs)} candidate CTs in {folder}: {[os.path.basename(p) for p in imgs][:4]}"
    dicom = [d for d in glob.glob(os.path.join(folder, "**", "DICOM"), recursive=True) if os.path.isdir(d)]
    if dicom:
        return dicom[0], "DICOM series (longest one)"
    return None, f"no CT found in {folder}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, help=".xlsx or .csv, one row per aneurysm")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--out_dir", default="data", help="labels.csv, cases.csv, skipped.csv go here")
    ap.add_argument("--patch_dir", default=None, help="default <out_dir>/patches_05_32")
    ap.add_argument("--labels", default=None, help="default <out_dir>/labels.csv")
    ap.add_argument("--patient_column", default="Patient_ID")
    ap.add_argument("--ia_column", default="IA_ID")
    ap.add_argument("--point_column", default="fpath", help="path of the .mrk.json")
    ap.add_argument("--label_column", default="Stable_Unstable", help="1 = unstable (-> yes), 0 = stable (-> no)")
    ap.add_argument("--ct_column", default=None, help="CT path column, if the sheet has one")
    ap.add_argument("--selected_column", default="Selected for segmentation")
    ap.add_argument("--only_selected", action="store_true", help="keep only rows with 'Yes' in --selected_column")
    ap.add_argument("--patch_size_mm", type=float, nargs=3, default=[32.0, 32.0, 32.0])
    ap.add_argument("--target_spacing_mm", type=float, nargs=3, default=[0.5, 0.5, 0.5])
    ap.add_argument("--pad_value", type=float, default=-1000.0)
    ap.add_argument("--ct_ext", choices=[".nrrd", ".nii.gz", ".nii"], default=".nrrd",
                    help="preferred CT file type when a folder has several (e.g. both .nrrd and .nii.gz)")
    ap.add_argument("--orient", default="LPS", help="patch axis orientation code, must match the Bo patches ('source' = keep the file's)")
    a = ap.parse_args()

    CT_EXT_ORDER.remove(a.ct_ext)
    CT_EXT_ORDER.insert(0, a.ct_ext)
    df = read_table(a.table, a.sheet)
    df.columns = [c.strip() for c in df.columns]
    need = [a.patient_column, a.ia_column, a.point_column, a.label_column] + ([a.ct_column] if a.ct_column else [])
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"columns {miss} not in the sheet; it has: {list(df.columns)}")

    lab = pd.to_numeric(df[a.label_column], errors="coerce")
    keep = lab.isin([0, 1])
    print(f"{len(df)} rows, {int(keep.sum())} with a 0/1 label ({int((lab == 1).sum())} unstable, "
          f"{int((lab == 0).sum())} stable), {int((~keep).sum())} without -> dropped")
    if a.only_selected:
        sel = df[a.selected_column].fillna("").str.strip().str.lower().eq("yes")
        keep &= sel
        print(f"--only_selected: {int(keep.sum())} rows left")
    df, lab = df[keep].reset_index(drop=True), lab[keep].reset_index(drop=True)

    pdir = a.patch_dir or os.path.join(a.out_dir, "patches_05_32")
    labels_csv = a.labels or os.path.join(a.out_dir, "labels.csv")
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(os.path.dirname(labels_csv) or ".", exist_ok=True)
    labels, cases, skipped, counter = [], [], [], {}
    ct_cache = {}
    for i, r in df.iterrows():
        pid, ia = str(r[a.patient_column]).strip(), str(r[a.ia_column]).strip()
        mrk = str(r[a.point_column]).strip()
        base = {"Patient_ID": pid, "IA_ID": ia, "mrk_json": mrk}
        if not os.path.isfile(mrk):
            skipped.append({**base, "reason": "mrk.json not found"}); continue
        pts = markup_points(mrk)
        if len(pts) == 0:
            skipped.append({**base, "reason": "no defined point in mrk.json"}); continue
        point, note = pts[0][1], ""
        if a.ct_column:
            ct_path, ct_note = str(r[a.ct_column]).strip(), ""
        else:
            ct_path, ct_note = find_ct(mrk)
        if ct_path is None:
            skipped.append({**base, "reason": ct_note}); continue
        try:
            if ct_path not in ct_cache:                         # several aneurysms per CT: read once
                ct_cache = {ct_path: ensure_3d(read_ct(ct_path), pid)}
            img = ct_cache[ct_path]
        except Exception as e:                                  # noqa: BLE001
            skipped.append({**base, "reason": f"could not read CT {ct_path}: {type(e).__name__}"}); continue

        idx = img.TransformPhysicalPointToContinuousIndex(tuple(point))
        if any(c < 0 or c > n - 1 for c, n in zip(idx, img.GetSize())):
            skipped.append({**base, "reason": f"point {np.round(point, 1).tolist()} is outside the CT"}); continue

        counter[pid] = counter.get(pid, 0) + 1
        cid = f"{pid}_{counter[pid]}"
        patch = extract_patch(img, point, a.patch_size_mm, a.target_spacing_mm,
                              output_direction(img, a.orient), sitk.sitkLinear, a.pad_value)
        arr = sitk.GetArrayFromImage(patch).astype(np.float32)
        np.save(os.path.join(pdir, cid + ".npy"), arr)
        y = "yes" if lab[i] == 1 else "no"
        labels.append({"id": cid, "ruptured": y})
        cases.append({"id": cid, **base, "label": y, "ct": ct_path,
                      "point_lps_mm": " ".join(f"{v:.2f}" for v in point),
                      "notes": "; ".join(x for x in (note, ct_note) if x)})
        print(f"{cid:20s} {y:3s} HU[{arr.min():.0f},{arr.max():.0f}]  {note or ''}")

    pd.DataFrame(labels, columns=["id", "ruptured"]).to_csv(labels_csv, index=False)
    pd.DataFrame(cases).to_csv(os.path.join(a.out_dir, "cases.csv"), index=False)
    pd.DataFrame(skipped, columns=["Patient_ID", "IA_ID", "mrk_json", "reason"]).to_csv(
        os.path.join(a.out_dir, "skipped.csv"), index=False)
    n_pos = sum(l["ruptured"] == "yes" for l in labels)
    print(f"\n{len(labels)} patches ({n_pos} unstable, {len(labels) - n_pos} stable) from "
          f"{len(counter)} patients -> {pdir}; labels -> {labels_csv}; {len(skipped)} rows skipped "
          f"(see {os.path.join(a.out_dir, 'skipped.csv')})")


if __name__ == "__main__":
    main()