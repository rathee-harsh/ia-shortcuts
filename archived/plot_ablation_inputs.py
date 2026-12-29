#!/usr/bin/env python3
"""
Context-ablation examples for the thesis: the SAME case as each ablation model sees it.

For every entry in SETTINGS_LIST, the run's config.json is read and the input patch is built with
the same code as training / evaluation (ft.DownstreamDataset, no augmentation), so the keep radius,
the hidden IA sphere and the intensity window are applied exactly as for that model.

Each setting is saved as its own image in the same layout as plot_patch.py: three orthogonal
slices through the IA centroid, plane names on top, IA outline (green), 10 mm scale bar.

Put this file in the same folder as gradcam_rupture.py (it imports ft_utils from there).
Set the paths in the SETTINGS block, then run:
  python ia_stability/plot_ablation_inputs.py

Output: <OUT_PREFIX>_<name>.png / .pdf per setting.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ft_utils import data as _ftd, masks as _ftk, metrics as _ftx, model as _ftm  # noqa: E402
ft = SimpleNamespace(**{k: v for mod in (_ftm, _ftd, _ftk, _ftx) for k, v in vars(mod).items()
                        if not k.startswith("__")})

# ================================================================ SETTINGS
ROOT = "runs_rupture/cls"
SEED = "seed1"                          # any finished seed: the input does not depend on the seed
PATCH_PATH = "/scratch/cs/medai/ratheeh1/bo_data_o/external/patches_05_32/ExtA0027.npy"

SETTINGS_LIST = [   # (output name, config folder under ROOT) -- set to your run names
    ("full",      "C_scratch_full"),
    ("ia_only",   "C_keep_r0"),
    ("keep_r5",   "C_keep_r5"),
    ("ia_hidden", "C_hidesphere"),
]
OUT_PREFIX = "ablation_ExtA0027"        # files: <OUT_PREFIX>_<name>.png / .pdf

SHOW_OUTLINE = True                     # green IA outline (also where the IA is hidden)
PLANE_NAMES = ("Axial", "Coronal", "Sagittal")   # set to ("", "", "") to leave them out
SPACING_MM = 0.5
OUTLINE_COLOUR = "#1baf7a"
# ========================================================================


def model_input(cfg_dir):
    """Input patch exactly as the model of this run sees it, plus the IA mask."""
    with open(os.path.join(ROOT, cfg_dir, SEED, "config.json")) as f:
        args = SimpleNamespace(**json.load(f))
    args.data_dir = os.path.dirname(os.path.abspath(PATCH_PATH))
    args.device = "cpu"
    cfg = ft.build_arch_cfg(args)
    x, _m, _y = ft.DownstreamDataset([(PATCH_PATH, 0)], cfg, args)[0]     # target is a dummy
    x = np.clip(np.asarray(x[0], dtype=np.float32), 0, 1)
    ia = ft.load_mask_array(PATCH_PATH, args, suffix="_mask", dilate=False, threshold=0.5) > 0.5
    if ia.shape != x.shape:
        raise SystemExit(f"{cfg_dir}: mask {ia.shape} and input {x.shape} differ")
    return x, ia, ft.context_ablation_active(args)


def take(vol, axis, centre):
    sl = [slice(None)] * 3
    sl[axis] = centre[axis]
    return vol[tuple(sl)].T                 # same orientation as plot_patch.py


for name, cfg_dir in SETTINGS_LIST:
    x, ia, ablated = model_input(cfg_dir)
    centre = [int(round(c)) for c in ndimage.center_of_mass(ia)]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
    bar_vox = 10 / SPACING_MM
    for col, ax in enumerate(axes):
        im2d, m2d = take(x, col, centre), take(ia, col, centre)
        ax.imshow(im2d, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="bilinear")
        if SHOW_OUTLINE and m2d.any():
            ax.contour(m2d.astype(float), levels=[0.5], colors=OUTLINE_COLOUR, linewidths=1.0)
        if PLANE_NAMES[col]:
            ax.set_title(PLANE_NAMES[col], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        x0, y0 = im2d.shape[1] * 0.06, im2d.shape[0] * 0.06
        ax.plot([x0, x0 + bar_vox], [y0, y0], color="white", linewidth=2, solid_capstyle="butt")
        ax.text(x0 + bar_vox / 2, y0 + im2d.shape[0] * 0.03, "10 mm",
                color="white", fontsize=7, ha="center", va="bottom")
    out = Path(f"{OUT_PREFIX}_{name}")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}.png/.pdf  ({cfg_dir}, context ablation active: {ablated})")