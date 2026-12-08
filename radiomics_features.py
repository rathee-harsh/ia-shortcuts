#!/usr/bin/env python3
"""
PyRadiomics feature extraction, following Xie et al. 2023 (Front Neurol 14:1126949):
PyRadiomics (van Griethuysen et al. 2017) on the CTA patch + aneurysm segmentation, the seven
standard feature classes on the ORIGINAL image (no wavelet/LoG filters):
    shape (3D), firstorder, glcm, glrlm, glszm, ngtdm, gldm      (14 + 18 + 24 + 16 + 16 + 5 + 14 = 107)
Xie et al. report 136 'radiomics features'; the difference is PyRadiomics' 'diagnostics_*' outputs
(image/mask meta-data such as the mask bounding box). Those are NOT image features -- the bounding
box is only the aneurysm's position inside the patch -- so they are dropped here.

Region: the aneurysm mask only (column prefix 'ia__'), as in Xie et al. Nothing outside the
aneurysm is extracted.

Intensity (--window):
    xie   (default)  WL 40 / WW 110 HU, i.e. clip to [-15, 95] HU, as in Xie et al. NOTE this is a
                     brain/haemorrhage window: contrast-filled lumen (>95 HU) is clipped flat, blood
                     (50-90 HU) keeps its full contrast.
    raw              no clipping (HU as stored)
    L,U              any other clip range in HU, e.g. 0,600
Discretisation: PyRadiomics' default fixed bin width (25), or --bin_width / --bin_count.
Voxels: the patches are already isotropic (--spacing_mm, default 0.5 mm); no resampling.
(Xie et al. resampled to 0.39 mm -- report the difference.)

Output: <out_dir>/<set>_radiomics.csv with columns case_id, ruptured (no/yes/blank),
n_vox_<region>, then <region>__<class>_<feature>. One row per
patch; failed regions are NaN (logged), never dropped silently.

Usage:
  python radiomics_features.py --out_dir runs_rupture/radiomics --workers 8 \\
    --set internal=/path/bo/patches_05_32=/path/bo/labels_with_rupture.csv \\
    --set boext=/path/bo/external/patches_05_32=runs_rupture/external_labels/boext_labels.csv \\
    --set cmha=/path/cmha/patches_05_32=runs_rupture/external_labels/cmha_labels.csv \\
    [--window xie|raw|L,U]
"""
import os
import re
import glob
import logging
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

CLASSES_IA = ["shape", "firstorder", "glcm", "glrlm", "glszm", "ngtdm", "gldm"]

_EXTRACTORS = {}


def _extractor(classes, settings_key, settings):
    """One RadiomicsFeatureExtractor per (classes, settings) per worker process."""
    key = (tuple(classes), settings_key)
    if key not in _EXTRACTORS:
        from radiomics import featureextractor
        logging.getLogger("radiomics").setLevel(logging.ERROR)
        ext = featureextractor.RadiomicsFeatureExtractor(**settings)
        ext.disableAllFeatures()
        ext.disableAllImageTypes()
        ext.enableImageTypeByName("Original")
        for c in classes:
            ext.enableFeatureClassByName(c)
        _EXTRACTORS[key] = ext
    return _EXTRACTORS[key]


def _to_sitk(arr, spacing):
    import SimpleITK as sitk
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((spacing,) * 3)
    return img


def _one(job):
    path, case_id, a = job
    out = {"case_id": case_id}
    try:
        img = np.load(path).astype(np.float32)
        mask = np.load(path[:-len(".npy")] + "_mask.npy") > 0.5
    except Exception as e:
        out["error"] = f"load: {e}"
        return out
    if a["window"] is not None:
        img = np.clip(img, a["window"][0], a["window"][1])
    settings = {"label": 1, "force2D": False, "resampledPixelSpacing": None,
                "correctMask": True, "additionalInfo": False}
    if a["bin_count"]:
        settings["binCount"] = a["bin_count"]
    else:
        settings["binWidth"] = a["bin_width"]
    skey = (a["bin_width"], a["bin_count"])
    sp = a["spacing"]
    image = _to_sitk(img, sp)

    regions = [("ia", mask, CLASSES_IA)]

    for name, reg, classes in regions:
        out[f"n_vox_{name}"] = int(reg.sum())
        if reg.sum() < 2:
            out[f"error_{name}"] = "region has < 2 voxels"
            continue
        try:
            res = _extractor(classes, skey, settings).execute(image, _to_sitk(reg.astype(np.uint8), sp))
            for k, v in res.items():
                if k.startswith("original_"):
                    out[f"{name}__{k[len('original_'):]}"] = float(v)
        except Exception as e:
            out[f"error_{name}"] = str(e)[:200]
    return out


COMPANION = re.compile(r"_(mask|vessel|vesselness|axis|artery)(_[A-Za-z0-9]+)*$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="NAME=PATCH_DIR=LABELS_CSV (repeatable)")
    ap.add_argument("--out_dir", default="runs_rupture/radiomics")
    ap.add_argument("--window", default="xie", help="xie (WL40/WW110 -> [-15,95] HU), raw, or L,U in HU")
    ap.add_argument("--bin_width", type=float, default=25.0, help="PyRadiomics fixed bin width (default 25)")
    ap.add_argument("--bin_count", type=int, default=None, help="use a fixed bin COUNT instead of bin width")
    ap.add_argument("--spacing_mm", type=float, default=0.5)
    ap.add_argument("--id_column", default="id")
    ap.add_argument("--target_column", default="ruptured")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    if a.window == "xie":
        window = (40 - 110 / 2, 40 + 110 / 2)
    elif a.window == "raw":
        window = None
    else:
        window = tuple(float(x) for x in a.window.split(","))
    cfg = dict(window=window, bin_width=a.bin_width, bin_count=a.bin_count, spacing=a.spacing_mm)
    print(f"window: {window} HU | region: IA mask | "
          f"{'binCount ' + str(a.bin_count) if a.bin_count else 'binWidth ' + str(a.bin_width)} | "
          f"spacing {a.spacing_mm} mm | original image only")

    for spec in a.set:
        name, pdir, lcsv = spec.split("=")
        paths = sorted(p for p in glob.glob(os.path.join(pdir, "*.npy"))
                       if not COMPANION.search(os.path.basename(p)[:-4])
                       and os.path.exists(p[:-4] + "_mask.npy"))
        jobs = [(p, os.path.basename(p)[:-4], cfg) for p in paths]
        print(f"[{name}] {len(jobs)} patches with a mask in {pdir}")
        with Pool(a.workers) as pool:
            rows = pool.map(_one, jobs, chunksize=4)
        df = pd.DataFrame(rows)

        err_cols = [c for c in df.columns if c.startswith("error")]
        for c in err_cols:
            bad = df[df[c].notna()]
            if len(bad):
                print(f"  [warn] {c}: {len(bad)} cases, e.g. {bad[['case_id', c]].head(3).values.tolist()}")
        df = df.drop(columns=err_cols)

        lab = pd.read_csv(lcsv)
        missing = [c for c in (a.id_column, a.target_column) if c not in lab.columns]
        if missing:
            raise ValueError(f"[{name}] {lcsv} has no column(s) {missing}; columns are "
                             f"{list(lab.columns)} (set --id_column / --target_column)")
        lab[a.id_column] = lab[a.id_column].astype(str)
        lab = lab[[a.id_column, a.target_column]].rename(columns={a.id_column: "case_id", a.target_column: "ruptured"})
        df = df.merge(lab, on="case_id", how="left")
        lead = ["case_id", "ruptured"] + [c for c in df.columns if c.startswith("n_vox_")]
        df = df[lead + [c for c in df.columns if c not in lead]]
        out = os.path.join(a.out_dir, f"{name}_radiomics.csv")
        df.to_csv(out, index=False)
        n_feat = len([c for c in df.columns if "__" in c])
        print(f"  wrote {out}: {len(df)} rows x {n_feat} features | labelled "
              f"{df.ruptured.notna().sum()}/{len(df)} | label values "
              f"{df.ruptured.value_counts(dropna=False).to_dict()}")
        if df.ruptured.notna().sum() == 0:
            print(f"  [WARN] no patch matched an id in {lcsv} -- check that the ids are the "
                  f"patch file names without .npy (e.g. {df.case_id.iloc[0]!r} vs "
                  f"{lab['case_id'].iloc[0]!r})")


if __name__ == "__main__":
    main()