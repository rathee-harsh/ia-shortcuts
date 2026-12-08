"""
Write a small synthetic dataset laid out like the SECDATA project folder, so the container and
the pipeline can be tested outside SECDATA. Nothing in it comes from real patients.

  <out>/project/CT_data_nrrd_3003/<case>.nrrd        CTA volume (int16 HU, LPS)
  <out>/project/CT_data_nrrd_3003/<case>.mrk.json    Slicer markup: one point at the aneurysm centre
  <out>/project/data_selected/<case>.nrrd            same CTA (segmented subset)
  <out>/project/data_selected/<case>.seg.nrrd        Slicer segmentation of the aneurysm
  <out>/project/DICOM/<case>/AI1/DICOM/...           (--dicom) the first case also as a DICOM series
  <out>/project/labels.csv                           id, label (stable/unstable); placeholder
                                                     for labels.py, adapt to its format

Synthetic head: air -1000, skull ~1000, brain ~35, contrast-filled vessel ~300, aneurysm ~300
on the vessel wall; "ruptured" cases get a ~70 HU haemorrhage blob next to the aneurysm.
Every 5th case (3rd, 8th, ...) has a second aneurysm in its mask, and the .seg.nrrd is
cropped to the segment extent (as Slicer often saves it), to exercise extract_patches.py.
"Ruptured" synthetic cases are labelled unstable, the rest stable.
Adapt names and folders to what inspect_format.py reports from the real data.

    python make_synthetic_secdata.py --out synth --n_cases 12 --dicom
"""
import argparse
import csv
import json
import os

import numpy as np
import SimpleITK as sitk

SPACING = (0.45, 0.45, 0.6)      # x, y, z in mm (typical CTA)
SIZE = (200, 200, 140)           # x, y, z voxels


def make_case(rng, ruptured, second=False):
    nx, ny, nz = SIZE
    z, y, x = np.meshgrid(np.arange(nz) * SPACING[2], np.arange(ny) * SPACING[1],
                          np.arange(nx) * SPACING[0], indexing="ij")          # mm, (z, y, x)
    c = np.array([nx * SPACING[0], ny * SPACING[1], nz * SPACING[2]]) / 2   # centre, (x, y, z)

    vol = np.full(x.shape, -1000.0, np.float32)
    r = np.sqrt(((x - c[0]) / 42) ** 2 + ((y - c[1]) / 42) ** 2 + ((z - c[2]) / 38) ** 2)
    vol[r < 1.0] = 1000.0                                    # skull
    vol[r < 0.92] = 35.0                                     # brain

    # vessel: tube along x with a gentle curve in y
    vy = c[1] + 6 * np.sin((x - c[0]) / 15)
    vz = c[2] + rng.uniform(-3, 3)
    vessel = (y - vy) ** 2 + (z - vz) ** 2 < 1.6 ** 2
    vol[vessel & (r < 0.92)] = 300.0

    # aneurysm: sphere on the vessel wall
    ax = c[0] + rng.uniform(-8, 8)
    ar = rng.uniform(1.5, 4.0)                                # radius mm
    ay = c[1] + 6 * np.sin((ax - c[0]) / 15) + 1.2 + ar
    az = vz + rng.uniform(-1, 1)
    aneurysm = (x - ax) ** 2 + (y - ay) ** 2 + (z - az) ** 2 < ar ** 2
    vol[aneurysm] = 300.0

    if ruptured:                                              # haemorrhage blob
        d = (x - ax) ** 2 + (y - ay - ar - 3) ** 2 + (z - az) ** 2
        blob = (d < rng.uniform(4, 7) ** 2) & ~aneurysm & ~vessel & (r < 0.92)
        vol[blob] = 70.0

    mask = aneurysm.astype(np.uint8)
    if second:                                                # a second aneurysm elsewhere
        bx = c[0] + 12
        by = c[1] + 6 * np.sin(12 / 15) - 1.2 - 2.5
        second_an = (x - bx) ** 2 + (y - by) ** 2 + (z - vz) ** 2 < 2.5 ** 2
        vol[second_an] = 300.0
        mask[second_an] = 1

    vol += rng.normal(0, 8, vol.shape).astype(np.float32)
    return vol.round().astype(np.int16), mask, (ax, ay, az)


def to_image(arr, dtype=None):
    img = sitk.GetImageFromArray(arr)                         # array is (z, y, x)
    img.SetSpacing(SPACING)
    img.SetOrigin((-SIZE[0] * SPACING[0] / 2, -SIZE[1] * SPACING[1] / 2, -40.0))
    img.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))             # LPS identity, as Slicer saves
    return img


def write_seg(mask, path, name="Aneurysm", crop=True):
    """Slicer-style .seg.nrrd; crop=True stores only the segment extent (as Slicer often does),
    so its grid differs from the CT's."""
    img = to_image(mask)
    zz, yy, xx = np.nonzero(mask)
    ext = f"{xx.min()} {xx.max()} {yy.min()} {yy.max()} {zz.min()} {zz.max()}"
    if crop:
        img = img[int(xx.min()):int(xx.max()) + 1, int(yy.min()):int(yy.max()) + 1,
                  int(zz.min()):int(zz.max()) + 1]
    meta = {
        "Segment0_ID": "Segment_1", "Segment0_Name": name, "Segment0_LabelValue": "1",
        "Segment0_Layer": "0", "Segment0_Color": "0.9 0.3 0.3", "Segment0_Extent": ext,
        "Segment0_Tags": "TerminologyEntry:Segmentation category and type - 3D Slicer General Anatomy list"
                         "~SCT^85756007^Tissue~SCT^85756007^Tissue~^^~Anatomic codes^^~^^|",
        "Segmentation_MasterRepresentation": "Binary labelmap",
        "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
        "Segmentation_ReferenceImageExtentOffset": "0 0 0",
    }
    for k, v in meta.items():
        img.SetMetaData(k, v)
    sitk.WriteImage(img, path, useCompression=True)


def write_markup(img, centre_xyz_mm, path):
    # array mm offsets -> physical LPS point
    idx = [centre_xyz_mm[i] / SPACING[i] for i in range(3)]
    pos = img.TransformContinuousIndexToPhysicalPoint(idx)
    doc = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/"
                   "Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [{
            "type": "Fiducial", "coordinateSystem": "LPS", "coordinateUnits": "mm",
            "locked": False, "fixedNumberOfControlPoints": False, "labelFormat": "%N-%d",
            "lastUsedControlPointNumber": 1,
            "controlPoints": [{
                "id": "1", "label": "F-1", "description": "", "associatedNodeID": "",
                "position": [round(p, 3) for p in pos],
                "orientation": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],
                "selected": True, "locked": False, "visibility": True, "positionStatus": "defined"}],
            "measurements": [],
        }],
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=4)


def write_dicom(img, folder, case):
    """Minimal CT series: one file per slice, extensionless names like the real export."""
    os.makedirs(folder, exist_ok=True)
    uid = "1.2.826.0.1.3680043.2.1125." + str(abs(hash(case)) % 10 ** 12)
    w = sitk.ImageFileWriter()
    w.KeepOriginalImageUIDOn()
    for k in range(img.GetDepth()):
        s = img[:, :, k]
        tags = {
            "0008|0060": "CT", "0010|0010": "SYNTHETIC^" + case, "0010|0020": case,
            "0020|000d": uid + ".1", "0020|000e": uid + ".1.1",
            "0008|0020": "20200101", "0008|103e": "CTA synthetic",
            "0020|0032": "\\".join(map(str, img.TransformIndexToPhysicalPoint((0, 0, k)))),
            "0020|0037": "1\\0\\0\\0\\1\\0", "0020|0013": str(k + 1),
            "0028|1052": "0", "0028|1053": "1",                   # rescale intercept / slope
        }
        for t, v in tags.items():
            s.SetMetaData(t, v)
        w.SetFileName(os.path.join(folder, f"{k:08X}"))
        w.SetImageIO("GDCMImageIO")
        w.Execute(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth")
    ap.add_argument("--n_cases", type=int, default=12)
    ap.add_argument("--dicom", action="store_true", help="also write the first case as a DICOM series")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    raw = os.path.join(a.out, "project", "CT_data_nrrd_3003")
    seg = os.path.join(a.out, "project", "data_selected")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(seg, exist_ok=True)

    rows = []
    for i in range(a.n_cases):
        case = f"SYN{i + 1:03d}"
        ruptured = i % 2 == 1
        vol, mask, centre = make_case(rng, ruptured, second=(i % 5 == 2))
        img = to_image(vol)
        sitk.WriteImage(img, os.path.join(raw, case + ".nrrd"), useCompression=True)
        write_markup(img, centre, os.path.join(raw, case + ".mrk.json"))
        sitk.WriteImage(img, os.path.join(seg, case + ".nrrd"), useCompression=True)
        write_seg(mask, os.path.join(seg, case + ".seg.nrrd"))
        if a.dicom and i == 0:
            write_dicom(img, os.path.join(a.out, "project", "DICOM", case, "AI1", "DICOM",
                                          "000000D0CF", "AAEA3E83", "AA663ADC"), case)
        rows.append({"id": case, "label": "unstable" if ruptured else "stable"})
        print(f"{case}  {rows[-1]['label']}")

    with open(os.path.join(a.out, "project", "labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "label"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.n_cases} cases under {a.out}/project")


if __name__ == "__main__":
    main()
