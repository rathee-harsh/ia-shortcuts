#!/usr/bin/env python3
"""
Grad-CAM for the rupture-status models, using MONAI's implementation
(monai.visualize.GradCAM, Selvaraju et al. 2017) -- no Grad-CAM code of our own.
--method gradcampp uses MONAI's GradCAMpp (Chattopadhyay et al. 2018) instead, --method scorecam
Score-CAM (Wang et al. 2020; ScoreCAM3D below, a 3D port of pytorch-grad-cam's 2D-only ScoreCAM).
All three give the same kind of map at the same layer, so every statistic below is computed the
same way; only the output folder differs (<out_dir>, <out_dir>_gradcampp, <out_dir>_scorecam).

For each config (runs_rupture/cls/<CONFIG>/seed*/) the model of every seed is rebuilt from its
own config.json + best_model.pt (same code as eval_external_rupture.py), the input patch is built
exactly as at evaluation (DownstreamDataset, no augmentation; context ablation / mask injection
re-applied from the config), and Grad-CAM is computed for the 'ruptured' logit at one encoder
layer. MONAI computes the map (ReLU of the gradient-weighted activations) and upsamples it to the
64^3 patch (trilinear). MONAI's DEFAULT post-processing is NOT used: it min-max scales the map to
(1, 0), i.e. it INVERTS it (smallest -> 1, see monai.visualize.class_activation_maps.
default_normalizer). Instead each seed's map is divided by its own maximum (0 = no evidence for
'ruptured', 1 = strongest), and the seed maps are averaged. A seed whose map is all zero (no
positive evidence anywhere) contributes zeros; cases where every seed is zero are counted and
left out of the statistics (NaN).

Outputs (<out_dir>/<CONFIG>/<set>/):
  regions.csv   one row per case: label, ensemble prob, map mean/std and, for the aneurysm mask and
                the distance bands around it (0-2, 2-5, 5-10, >10 mm):
                  vol_<b>  share of the patch volume, mass_<b> share of the Grad-CAM mass,
                  enr_<b>  = mass / vol  (> 1: more evidence there than the band's size explains)
  tissue.csv    one row per case: the same enrichment per TISSUE CLASS of the raw CT (HU of the
                un-normalised patch, Gaussian-smoothed sigma = 1 voxel against noise), computed over
                the voxels the model could see (hidden voxels of a context-ablation model excluded):
                  aneurysm      the aneurysm mask
                  lumen_bone    > 150 HU (contrast-filled vessels, bone)
                  small_vessel  tubular vessels below 150 HU (Frangi vesselness, --vessel_source)
                  rim           within 1 mm of lumen_bone / small_vessel (partial-volume edges)
                  hyperdense    50-100 HU, not rim  (blood candidate: acute blood is ~50-90 HU;
                                on CTA also enhancing tissue, so 'consistent with blood' only)
                  brain         20-50 HU            csf  0-20 HU            low  < 0 HU (fat/air)
                plus two model-free blood-candidate features on the full patch (AUROC printed):
                hyperdense_ml_10mm (absolute volume, ml, of the hyperdense class in the 10 mm shell
                around the aneurysm) and hyperdense_frac_10mm (its share of that shell)
  cams/<id>.npy seed-averaged map (64^3, float16) + cams/_meta.json   (with --save_maps)
  png/<id>.png  three orthogonal slices through the aneurysm centre: model input (aneurysm outline
                green) and Grad-CAM alone (white = 0 -> dark blue = 1, colour bar)                                          (--n_png per class)
  summary.csv / tissue_summary.csv   per class (ruptured / unruptured) x band or tissue: mean
                shares, enrichment of the means, per-case enrichment median / p25 / p75
Re-analysis without a GPU: --from_maps reads cams/<id>.npy of an earlier --save_maps run
(no models are rebuilt; PNGs are redrawn; prob_ruptured is taken from the earlier regions.csv).

CAVEATS (write them in the thesis):
  * resolution: the last encoder layer of the 4x stride-2 encoder is 4^3 for a 64^3 patch, i.e.
    one Grad-CAM cell = 8 mm. The default layer is therefore the second-to-last (8^3, 4 mm);
    use --layer to change it. Either way, Grad-CAM is coarse and only indicative.
  * saliency maps are not proof of what a model uses (Adebayo et al. 2018); use them as
    qualitative illustration next to the ablations, which are the actual evidence.

Usage:
  python gradcam_rupture.py --root runs_rupture --configs C_scratch_full C_hidesphere \\
      --set "boext=/path/bo_data_o/external/patches_05_32=/path/bo_data_o/external/boext_labels.csv" \\
      --out_dir runs_rupture/gradcam --n_png 6
"""
import os
import sys
import json
import glob
import copy
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch.nn.functional as F                                               # noqa: E402
from monai.visualize import GradCAM, GradCAMpp                                # noqa: E402
from ft_utils import data as _ftd, masks as _ftk, metrics as _ftx, model as _ftm  # noqa: E402
ft = SimpleNamespace(**{k: v for mod in (_ftm, _ftd, _ftk, _ftx) for k, v in vars(mod).items()
                        if not k.startswith("__")})
from eval_external_rupture import build_model                                 # noqa: E402

BANDS = [("ia", None, None), ("0-2mm", 0, 2), ("2-5mm", 2, 5), ("5-10mm", 5, 10), (">10mm", 10, None)]


def encoder_layers(model):
    """Names of the encoder stages (MONAI AutoEncoder: encoder.full_model.encode.encode_i)."""
    names = [n for n, _ in model.named_modules() if n.startswith("encoder.full_model.encode.encode_")
             and n.count(".") == 3]
    if not names:
        raise RuntimeError("no 'encoder.full_model.encode.encode_*' layers found (CT-FM runs are not supported)")
    return names


class ScoreCAM3D:
    """Score-CAM (Wang et al., CVPR Workshops 2020) for 2D and 3D inputs.

    Follows pytorch-grad-cam's ScoreCAM (v1.5.7) step by step -- that implementation only supports
    2D (it upsamples with UpsamplingBilinear2d and broadcasts over two spatial axes):
      1. activations A_k of the target layer for the unmodified input
      2. each A_k upsampled to the input size (bilinear/trilinear, align_corners=True as in
         UpsamplingBilinear2d) and min-max scaled to [0, 1] -> mask M_k
      3. score s_k = 'ruptured' logit of the model on input * M_k (all input channels masked)
      4. weights w = softmax_k(s_k);  map = ReLU(sum_k w_k A_k)
    The map is then upsampled to the input size as MONAI's GradCAM does (trilinear,
    align_corners=False), so all three methods return the same (1, 1, D, H, W) map.
    No gradients are used. Cost: one forward pass per channel of the target layer."""

    def __init__(self, nn_module, target_layers, batch_size=16):
        self.model, self.bs = nn_module, batch_size
        self.layer = dict(nn_module.named_modules())[target_layers]

    @torch.no_grad()
    def weights(self, x, class_idx, **kwargs):
        store = {}
        hook = self.layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o.detach()))
        try:
            self.model(x, **kwargs)
        finally:
            hook.remove()
        acts = store["a"].float()                                     # (1, K, d, h, w)
        mode = {4: "bilinear", 5: "trilinear"}[x.dim()]
        up = F.interpolate(acts, size=x.shape[2:], mode=mode, align_corners=True)
        flat = up.flatten(2)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        mn, mx = flat.min(-1)[0].view(shape), flat.max(-1)[0].view(shape)
        up = (up - mn) / (mx - mn + 1e-8)
        scores = []
        for i in range(0, up.shape[1], self.bs):
            m = up[0, i:i + self.bs, None]                            # (b, 1, ...)
            xb = x * m                                                # (b, C_in, ...)
            kw = {k: (v.expand(xb.shape[0], *v.shape[1:]) if torch.is_tensor(v) else v)
                  for k, v in kwargs.items()}
            scores.append(self.model(xb, **kw)[:, class_idx].float())
        return torch.softmax(torch.cat(scores), 0), acts

    def __call__(self, x, class_idx, **kwargs):
        w, acts = self.weights(x, class_idx, **kwargs)
        cam = F.relu((w.view(1, -1, *[1] * (x.dim() - 2)) * acts).sum(1, keepdim=True))
        mode = {4: "bilinear", 5: "trilinear"}[x.dim()]
        return F.interpolate(cam, size=x.shape[2:], mode=mode, align_corners=False)


METHODS = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++", "scorecam": "Score-CAM"}
METHOD_LABEL = "Grad-CAM"


def band_masks(ia, spacing):
    dist = distance_transform_edt(~ia, sampling=spacing)
    out = {}
    for name, lo, hi in BANDS:
        if lo is None:
            out[name] = ia
        else:
            m = (~ia) & (dist > lo)
            out[name] = m & (dist <= hi) if hi is not None else m
    return out


def enrichment(cam, regions, within=None):
    """mass share / volume share of each region, restricted to `within` (bool) if given."""
    w = np.ones(cam.shape, bool) if within is None else within
    tot = float(cam[w].sum())
    n = int(w.sum())
    row = {}
    for name, m in regions.items():
        m = m & w
        vol = float(m.sum()) / n if n else np.nan
        row[f"vol_{name}"] = vol
        if tot <= 0:                       # no positive evidence anywhere: undefined, not 'uniform'
            row[f"mass_{name}"] = row[f"enr_{name}"] = np.nan
            continue
        row[f"mass_{name}"] = float(cam[m].sum()) / tot
        row[f"enr_{name}"] = row[f"mass_{name}"] / vol if vol > 0 else np.nan
    return row


def region_stats(cam, ia, sp):
    row = {"cam_mean": float(cam.mean()), "cam_std": float(cam.std()), "cam_zero": float(cam.sum()) <= 0}
    row.update(enrichment(cam, band_masks(ia, sp)))
    return row


TISSUES = ["aneurysm", "lumen_bone", "small_vessel", "rim", "hyperdense", "brain", "csf", "low"]
VESSEL_SOURCE = "frangi"          # set from --vessel_source in main()


def raw_hu(path, args):
    """Un-normalised patch in HU, same crop/pad geometry as the model input."""
    arr = np.load(path).astype(np.float32)
    return ft.center_crop_or_pad(arr, (args.patch_size_vox,) * 3, pad_value=-1024.0)


def small_vessels(h, path, args):
    """Vessels that a > 150 HU threshold misses: small / distal vessels whose blurred peak stays
    below 150 HU, i.e. exactly in the 50-100 HU 'blood' range. Tubular, so a vesselness filter
    separates them from blob- or sheet-like clot.
      frangi  skimage.filters.frangi on the patch (bright ridges, sigma 0.5-2 mm, fixed gamma 0.02),
              vessel = response > 0.2 and > 70 HU
      file    the <id>_vesselness companion (> 0); a set where any file is missing is skipped
              (checked up front, so methods are never mixed within a set)
      hu      none (only the > 150 HU lumen is excluded)"""
    if VESSEL_SOURCE == "hu":
        return np.zeros(h.shape, bool)
    if VESSEL_SOURCE == "file":
        v = ft.load_mask_array(path, args, suffix="_vesselness", dilate=False, threshold=0.0)
        if v is None:
            raise FileNotFoundError(f"{path}: no _vesselness file (--vessel_source file)")
        return v > 0.5
    from skimage.filters import frangi
    # FIXED gamma: skimage's default gamma is set per image, which makes the response relative
    # (in a patch without vessels a clot would become the 'most tubular' structure). With
    # gamma = 0.02 on HU/600 the threshold is absolute: on simulated data it keeps 1-3 mm
    # vessels (incl. ~1 mm vessels blurred to ~135 HU) and flags ~0% of 3-6 mm blob or sheet clot; very small
    # (~2 mm) clot blobs can still be partly flagged -- an inherent vessel/clot ambiguity.
    r = frangi(np.clip(h, 0, 600) / 600.0, sigmas=[1, 2, 3, 4], black_ridges=False, gamma=0.02)
    return (r > 0.2) & (h > 70)


def tissue_masks(hu, ia, sp, path=None, args=None):
    from scipy.ndimage import gaussian_filter
    h = gaussian_filter(hu, sigma=1.0)
    lumen = (h > 150) & ~ia
    sv = small_vessels(h, path, args) & ~ia & ~lumen
    rim = (distance_transform_edt(~(lumen | sv | ia), sampling=sp) <= 1.0) & ~lumen & ~sv & ~ia
    rest = ~(ia | lumen | sv | rim)
    return {"aneurysm": ia, "lumen_bone": lumen, "small_vessel": sv, "rim": rim,
            "hyperdense": rest & (h >= 50) & (h <= 100), "brain": rest & (h >= 20) & (h < 50),
            "csf": rest & (h >= 0) & (h < 20), "low": rest & (h < 0)}


def tissue_stats(cam, hu, ia, sp, visible, path=None, args=None):
    tm = tissue_masks(hu, ia, sp, path, args)
    row = enrichment(cam, tm, within=visible)
    near = (distance_transform_edt(~ia, sampling=sp) <= 10.0) & ~ia     # 10 mm shell around the IA
    row["hyperdense_ml_10mm"] = float((tm["hyperdense"] & near).sum()) * sp ** 3 / 1000.0
    # share of that shell: does not grow with aneurysm size / the shell being cut by the patch
    row["hyperdense_frac_10mm"] = float((tm["hyperdense"] & near).sum()) / max(int(near.sum()), 1)
    row["visible_frac"] = float(visible.mean())
    return row, tm["hyperdense"]


def ia_mask(path, args):
    """Aneurysm mask as bool, or None if the file is missing or empty. Every statistic here is
    defined relative to the aneurysm (distance bands, tissue classes, 10 mm shell); with an empty
    mask distance_transform_edt silently returns distances to the patch border instead."""
    m = ft.load_mask_array(path, args, suffix="_mask", dilate=False, threshold=0.5)
    if m is None or not (m > 0.5).any():
        return None
    return m > 0.5


def missing_vesselness(records):
    """Records without a _vesselness companion (only relevant for --vessel_source file)."""
    if VESSEL_SOURCE != "file":
        return []
    return [ft.record_case_id(p) for p, _t in records
            if not os.path.exists(ft.get_named_mask_path(p, "_vesselness"))]


def visible_region(path, args):
    """Voxels the model actually sees (context ablation re-applied from the run's config)."""
    if ft.context_ablation_active(args):
        return np.asarray(ft.compute_context_keep(path, args)) > 0.5
    return np.ones((args.patch_size_vox,) * 3, bool)


def summarise(df, names, key="band"):
    out = []
    for lab, g in df.groupby("label"):
        for name in names:
            r = {"label": "ruptured" if lab else "unruptured", key: name, "n": len(g),
                 "n_zero_maps": int(g["cam_zero"].sum()),
                 "volume_share": g[f"vol_{name}"].mean(), "mass_share": g[f"mass_{name}"].mean()}
            r["enrichment"] = r["mass_share"] / r["volume_share"] if r["volume_share"] > 0 else np.nan
            v = g[f"enr_{name}"].dropna()
            r["enr_case_median"], r["enr_case_p25"], r["enr_case_p75"] = (
                (v.median(), v.quantile(0.25), v.quantile(0.75)) if len(v) else (np.nan,) * 3)
            out.append(r)
    return pd.DataFrame(out)


def save_png(path, x, cam, ia, hyper, title):
    """Row 1: model input with the aneurysm outline (green); `hyper` is accepted but not drawn.
    Row 2: Grad-CAM alone (white = 0 -> dark blue = 1, colour bar). Map mean / std in the title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors
    c = np.round(np.argwhere(ia).mean(axis=0)).astype(int) if ia.any() else np.array(x.shape) // 2
    views = [("axial", lambda v: v[c[0]]), ("coronal", lambda v: v[:, c[1]]), ("sagittal", lambda v: v[:, :, c[2]])]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.4), dpi=150)
    for j, (name, sl) in enumerate(views):
        for i in range(2):
            ax = axs[i, j]
            if i == 1:
                im = ax.imshow(sl(cam), cmap="Blues", norm=colors.Normalize(0, 1), origin="lower")
            else:
                ax.imshow(sl(x), cmap="gray", vmin=0, vmax=1, origin="lower")
            if sl(ia).any():
                ax.contour(sl(ia).astype(float), levels=[0.5], colors="#1baf7a", linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=9)
    axs[0, 0].set_ylabel("model input", fontsize=9)
    axs[1, 0].set_ylabel(f"{METHOD_LABEL} (0-1)", fontsize=9)
    fig.suptitle(f"{title}\n{METHOD_LABEL} mean {cam.mean():.2f}, std {cam.std():.2f} | "
                 f"green = aneurysm", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    p = axs[1, 2].get_position()
    cax = fig.add_axes([0.935, p.y0, 0.015, p.height])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(path)
    plt.close(fig)


def _print_table(summ, key, order, what):
    t = summ.pivot(index=key, columns="label", values="enrichment").reindex(order)
    for lab in [c for c in ("ruptured", "unruptured") if c in t.columns]:
        g = summ[summ.label == lab].set_index(key).reindex(order)
        t[f"{lab} per-case median (IQR)"] = [f"{m:.2f} ({p:.2f}-{q:.2f})" for m, p, q in
                                            zip(g["enr_case_median"], g["enr_case_p25"], g["enr_case_p75"])]
    if (summ.label == "ruptured").any():
        t["vol share (rupt)"] = [f"{v:.3f}" for v in
                                 summ[summ.label == "ruptured"].set_index(key).reindex(order)["volume_share"]]
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200):
        print(f"    {what}:\n" + "\n".join("      " + l for l in t.to_string().splitlines()))


def report(df, tdf, out, tag):
    from sklearn.metrics import roc_auc_score
    df.to_csv(os.path.join(out, "regions.csv"), index=False)
    tdf.to_csv(os.path.join(out, "tissue.csv"), index=False)
    bands = [b[0] for b in BANDS]
    summ = summarise(df, bands, "band")
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)
    tsumm = summarise(tdf, TISSUES, "tissue")
    tsumm.to_csv(os.path.join(out, "tissue_summary.csv"), index=False)
    nz = int(df["cam_zero"].sum())
    print(f"  [{tag}] {len(df)} cases -> {out}"
          + (f"  ({nz} with an all-zero map, excluded from the enrichment statistics)" if nz else ""))
    _print_table(summ, "band", bands, f"{METHOD_LABEL} enrichment by distance band (mass share / volume share)")
    _print_table(tsumm, "tissue", TISSUES, f"{METHOD_LABEL} enrichment by tissue class (visible voxels only)")
    y = tdf["label"].values
    if 0 < y.sum() < len(y):
        for col, unit, what in (("hyperdense_ml_10mm", "ml", "volume"), ("hyperdense_frac_10mm", "", "share of the shell")):
            med = tdf.groupby("label")[col].median()
            print(f"    model-free: hyperdense (50-100 HU) {what} within 10 mm, median ruptured "
                  f"{med.get(1, np.nan):.3f}{unit} vs unruptured {med.get(0, np.nan):.3f}{unit}, "
                  f"AUROC {roc_auc_score(y, tdf[col].values):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    ap.add_argument("--configs", nargs="+", required=True, help="config folder names under <root>/cls/")
    ap.add_argument("--set", action="append", required=True, help="NAME=PATCH_DIR=LABELS_CSV (repeatable)")
    ap.add_argument("--id_prefix", default=None, help="only case ids starting with this (e.g. Ts)")
    ap.add_argument("--id_column", default="id")
    ap.add_argument("--target_column", default="ruptured")
    ap.add_argument("--layer", default="-2",
                    help="encoder stage: index into the encode_* stages (-1 = last, 4 mm cells at -2) "
                         "or a full module name")
    ap.add_argument("--method", choices=list(METHODS), default="gradcam",
                    help="gradcam / gradcampp (MONAI GradCAM, GradCAMpp) or scorecam (ScoreCAM3D above). "
                         "Results of gradcampp / scorecam go to <out_dir>_<method>/ so Grad-CAM results "
                         "are never overwritten")
    ap.add_argument("--scorecam_batch", type=int, default=16, help="masked inputs per forward pass (Score-CAM)")
    ap.add_argument("--out_dir", default="runs_rupture/gradcam")
    ap.add_argument("--n_png", type=int, default=6, help="PNG figures per class (most confident first)")
    ap.add_argument("--save_maps", action="store_true")
    ap.add_argument("--from_maps", action="store_true",
                    help="no models: recompute the region statistics from <out_dir>/<cfg>/<set>/cams/*.npy")
    ap.add_argument("--vessel_source", choices=["frangi", "file", "hu"], default="frangi",
                    help="how small vessels are excluded from the 50-100 HU 'hyperdense' class "
                         "(see small_vessels); the > 150 HU lumen is always excluded")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    global VESSEL_SOURCE, METHOD_LABEL
    VESSEL_SOURCE = a.vessel_source
    METHOD_LABEL = METHODS[a.method]
    out_root = a.out_dir.rstrip("/") + ("" if a.method == "gradcam" else f"_{a.method}")
    print(f"method: {METHOD_LABEL} -> {out_root}")

    for cfg_name in a.configs:
        seeds = sorted(d for d in glob.glob(os.path.join(a.root, "cls", cfg_name, "seed*"))
                       if os.path.isfile(os.path.join(d, "best_model.pt")))
        if not seeds:
            print(f"[skip] {cfg_name}: no finished seeds")
            continue
        models = []
        if a.from_maps:
            with open(os.path.join(seeds[0], "config.json")) as f:
                args0 = SimpleNamespace(**json.load(f))
            pos0 = getattr(args0, "positive_class_index", 1)
            pos0 = 1 if pos0 is None else int(pos0)
            for spec in a.set:
                set_name = spec.split("=")[0]
                out = os.path.join(out_root, cfg_name, set_name)
                meta = os.path.join(out, "cams", "_meta.json")
                if os.path.isdir(os.path.join(out, "cams")) and not os.path.isfile(meta):
                    print(f"[skip] {cfg_name}/{set_name}: the saved maps predate the fix for MONAI's "
                          f"inverting default normaliser (no cams/_meta.json) -- rerun without --from_maps")
                    continue
                if os.path.isfile(meta):
                    with open(meta) as f:
                        saved = json.load(f).get("method", "gradcam")
                    if saved != a.method:
                        print(f"[skip] {cfg_name}/{set_name}: maps in {out} are {saved}, not {a.method}")
                        continue
                old = os.path.join(out, "regions.csv")
                prob = (pd.read_csv(old, dtype={"case_id": str}).set_index("case_id")["prob_ruptured"].to_dict()
                        if os.path.isfile(old) else {})
                base = copy.copy(args0)
                base.data_dir, base.labels_csv = spec.split("=")[1], spec.split("=")[2]
                base.id_column, base.target_column = a.id_column, a.target_column
                miss = missing_vesselness([r for r in ft.build_records(base) if os.path.isfile(
                    os.path.join(out, "cams", f"{ft.record_case_id(r[0])}.npy"))])
                if miss:
                    print(f"[skip] {cfg_name}/{set_name}: {len(miss)} cases have no _vesselness file "
                          f"(e.g. {miss[:3]}); generate them or use --vessel_source frangi/hu")
                    continue
                rows, trows, hyp = [], [], {}
                sp = float(getattr(args0, "context_spacing_mm", None) or 0.5)
                for path, target in ft.build_records(base):
                    cid = ft.record_case_id(path)
                    f = os.path.join(out, "cams", f"{cid}.npy")
                    if not os.path.isfile(f):
                        continue
                    cam = np.load(f).astype(np.float32)
                    ia = ia_mask(path, args0)
                    if ia is None:
                        continue
                    head = {"case_id": cid, "label": int(int(target) == pos0), "prob_ruptured": prob.get(cid, np.nan)}
                    r = region_stats(cam, ia, sp)
                    rows.append({**head, **r})
                    t, hyp[cid] = tissue_stats(cam, raw_hu(path, args0), ia, sp, visible_region(path, base), path, base)
                    trows.append({**head, "cam_zero": r["cam_zero"], **t})
                if not rows:
                    print(f"[skip] {cfg_name}/{set_name}: no saved maps in {out}/cams")
                    continue
                df = pd.DataFrame(rows)
                report(df, pd.DataFrame(trows), out, f"{cfg_name}/{set_name}")
                if a.n_png > 0:      # redraw PNGs: input rebuilt exactly as at evaluation (no model needed)
                    os.makedirs(os.path.join(out, "png"), exist_ok=True)
                    cfg0 = ft.build_arch_cfg(base)
                    paths = {ft.record_case_id(p): (p, t) for p, t in ft.build_records(base)}
                    for lab in (1, 0):
                        d_ = df[df.label == lab]
                        d_ = (d_.sort_values("prob_ruptured", ascending=(lab == 0)) if d_.prob_ruptured.notna().any()
                              else d_).head(a.n_png)
                        for _, r in d_.iterrows():
                            p, t = paths[r.case_id]
                            x, _m, _y = ft.DownstreamDataset([(p, t)], cfg0, base)[0]
                            cam = np.load(os.path.join(out, "cams", f"{r.case_id}.npy")).astype(np.float32)
                            ia = ia_mask(p, base)
                            save_png(os.path.join(out, "png", f"{'rupt' if lab else 'unrupt'}_{r.case_id}.png"),
                                     np.clip(x[0].numpy(), 0, 1), cam, ia, hyp[r.case_id],
                                     f"{cfg_name} | {r.case_id} | {'ruptured' if lab else 'unruptured'} | "
                                     f"p(ruptured) = {r.prob_ruptured:.2f}")
            continue
        for d in seeds:
            with open(os.path.join(d, "config.json")) as f:
                args = SimpleNamespace(**json.load(f))
            args.device = a.device
            model, cfg = build_model(args, a.device)
            model.load_state_dict(torch.load(os.path.join(d, "best_model.pt"), map_location=a.device), strict=True)
            model.eval()
            layers = encoder_layers(model)
            layer = layers[int(a.layer)] if a.layer.lstrip("-").isdigit() else a.layer
            pos = getattr(args, "positive_class_index", 1)
            pos = 1 if pos is None else int(pos)
            # postprocessing=identity: MONAI's default_normalizer would INVERT the map (see docstring)
            if a.method == "scorecam":
                gc = ScoreCAM3D(nn_module=model, target_layers=layer, batch_size=a.scorecam_batch)
            else:
                gc = {"gradcam": GradCAM, "gradcampp": GradCAMpp}[a.method](
                    nn_module=model, target_layers=layer, postprocessing=lambda m: m)
            models.append((model, cfg, args, gc, pos))
        print(f"\n[{cfg_name}] {len(models)} seeds, {METHOD_LABEL} at '{layer}' (stages: {layers})")

        for spec in a.set:
            set_name, patch_dir, labels_csv = spec.split("=")
            out = os.path.join(out_root, cfg_name, set_name)
            os.makedirs(os.path.join(out, "png"), exist_ok=True)
            if a.save_maps:
                os.makedirs(os.path.join(out, "cams"), exist_ok=True)
                with open(os.path.join(out, "cams", "_meta.json"), "w") as f:
                    json.dump({"version": 2, "method": a.method, "layer": layer, "seeds": len(models),
                               "normalisation": "per-seed map / its max (MONAI post-processing disabled), "
                                                "then mean over seeds"}, f, indent=2)
            base = copy.copy(models[0][2])
            base.data_dir, base.labels_csv = patch_dir, labels_csv
            base.id_column, base.target_column = a.id_column, a.target_column
            records = ft.build_records(base)
            if a.id_prefix:
                records = [r for r in records if ft.record_case_id(r[0]).startswith(a.id_prefix)]
            sp = float(getattr(base, "context_spacing_mm", None) or 0.5)
            miss = missing_vesselness(records)
            if miss:
                print(f"[skip] {cfg_name}/{set_name}: {len(miss)} cases have no _vesselness file "
                      f"(e.g. {miss[:3]}); generate them or use --vessel_source frangi/hu")
                continue

            rows, trows, keep, no_mask, bad = [], [], {}, [], []
            for path, target in records:
                cid = ft.record_case_id(path)
                ia = ia_mask(path, models[0][2])
                if ia is None:
                    no_mask.append(cid)
                    continue
                cams, probs, x0 = [], [], None
                for model, cfg, args, gc, pos in models:
                    ext = copy.copy(args)
                    ext.data_dir, ext.labels_csv = patch_dir, labels_csv
                    x, mask, _y = ft.DownstreamDataset([(path, target)], cfg, ext)[0]
                    x, mask = x[None].to(a.device), mask[None].to(a.device)
                    with torch.no_grad():
                        probs.append(torch.softmax(model(x, mask=mask).float(), 1)[0, pos].item())
                    with torch.enable_grad():
                        cam = gc(x, class_idx=pos, mask=mask)       # (1,1,D,H,W): ReLU map, upsampled
                    cam = cam[0, 0].detach().float().cpu().numpy()
                    if not np.isfinite(cam).all():          # e.g. exp() overflow in Grad-CAM++
                        bad.append(cid)
                        cam = np.zeros_like(cam)            # counted as a zero seed, run continues
                    cam = np.clip(cam, 0, None)                     # trilinear upsampling keeps >= 0; safety
                    mx = float(cam.max())
                    cams.append(cam / mx if mx > 0 else np.zeros_like(cam))
                    if x0 is None:
                        x0 = x[0, 0].detach().cpu().numpy()
                cam = np.mean(cams, axis=0)
                head = {"case_id": cid, "label": int(int(target) == models[0][4]),
                        "prob_ruptured": float(np.mean(probs))}
                r = region_stats(cam, ia, sp)
                rows.append({**head, "n_zero_seeds": int(sum(float(c.max()) == 0 for c in cams)), **r})
                t, hyper = tissue_stats(cam, raw_hu(path, base), ia, sp, visible_region(path, base), path, base)
                trows.append({**head, "cam_zero": r["cam_zero"], **t})
                keep[cid] = (x0, cam, ia, hyper)
                if a.save_maps:
                    np.save(os.path.join(out, "cams", f"{cid}.npy"), cam.astype(np.float16))

            if no_mask:
                print(f"  [{cfg_name}/{set_name}] {len(no_mask)} cases without (or with an empty) aneurysm "
                      f"mask skipped: {no_mask[:5]}")
            if bad:
                print(f"  [{cfg_name}/{set_name}] non-finite {METHOD_LABEL} map for {len(set(bad))} cases "
                      f"(seed set to zero): {sorted(set(bad))[:5]}")
            if not rows:
                print(f"[skip] {cfg_name}/{set_name}: no cases left")
                continue
            df = pd.DataFrame(rows)
            # PNGs: most confident cases of each class
            for lab in (1, 0):
                sub = df[df.label == lab].sort_values("prob_ruptured", ascending=(lab == 0)).head(a.n_png)
                for _, r in sub.iterrows():
                    x0, cam, ia, hyper = keep[r.case_id]
                    save_png(os.path.join(out, "png", f"{'rupt' if lab else 'unrupt'}_{r.case_id}.png"),
                             np.clip(x0, 0, 1), cam, ia, hyper,
                             f"{cfg_name} | {r.case_id} | {'ruptured' if lab else 'unruptured'} | "
                             f"p(ruptured) = {r.prob_ruptured:.2f}")
            report(df, pd.DataFrame(trows), out, f"{cfg_name}/{set_name}")

if __name__ == "__main__":
    main()