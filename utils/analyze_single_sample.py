"""
Per-sample ("local") explainability: for ONE specific patch, shows exactly
what the model looked at to produce its prediction -- as opposed to
analyze_global_features.py, which characterizes what each channel
generally represents across the whole dataset.

Reuses the exact same mechanism as analyze_global_features.py
(analyze_one_sample: forward through the encoder, retain_grad(), forward
through the head, backward() from the real output, Grad x Input
attribution) -- it was already built generically enough that running it
for one sample you want to inspect, instead of aggregating over the whole
dataset, needed no changes to the core mechanism at all. Also reuses
resolve_target_selection/assert_analyzable_run/destandardize_prediction
from there, so a multi-target checkpoint (--target_columns at training
time) is handled identically in both scripts -- see analyze_global_features'
module docstring for why --target_name exists and what it selects.

Produces, for the one requested sample:
  - A COMBINED saliency map: Grad x Input summed across ALL channels
    (unnormalized before summing -- a channel contributing 10x more
    SHOULD dominate this view, that's an accurate reflection of what
    actually drove the prediction, not something to normalize away),
    upsampled to input resolution. This is the single "where did the
    network look for THIS prediction" answer, analogous to a Grad-CAM
    style overlay. For a multi-target checkpoint, this is specifically
    "where did it look to predict --target_name" -- a different target on
    the same sample can (and often does) light up a different region.
  - The ORIGINAL patch itself, saved alongside at the same geometry, so
    the two can be opened together in Slicer directly (same convention as
    real masks elsewhere in this pipeline).
  - A per-channel breakdown for the top channels BY THIS SAMPLE'S OWN
    importance (not the dataset-wide ranking -- a channel that matters a
    lot for THIS specific aneurysm might rank differently than in the
    global analysis).
  - The model's actual prediction vs. the true target for this sample
    (destandardized/de-logged back to original units), for context.

Usage:
    python analyze_single_sample.py \
        --finetune_dir runs/finetune_bo_ae_scratch \
        --data_dir bo_original_patches --labels_csv bo_original_labels.csv \
        --id_column id \
        --sample_id Tr0042 \
        --top_n_channels 8 \
        --output_dir runs/finetune_bo_ae_scratch/sample_explanations/Tr0042

    # Multi-target run -- pick ONE target to explain (matches this run's
    # own --target_columns exactly, read from config.json):
    python analyze_single_sample.py \
        --finetune_dir runs/finetune_multitarget_v1 \
        --data_dir CMHA_data/patches_05_32 --labels_csv CMHA_data/labels.csv \
        --id_column number --target_name UndulationIndex \
        --sample_id Tr0042 --top_n_channels 8 \
        --output_dir runs/finetune_multitarget_v1/sample_explanations/Tr0042_UndulationIndex
"""

import os
import sys
import json
import argparse
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_finetune import build_records, resolve_pretrain_cfg, load_model, EvaluationDataset
from ia_stability.utils.analyze_global_features import (
    analyze_one_sample,
    assert_analyzable_run,
    resolve_target_selection,
    destandardize_prediction,
)
from ft_utils.preprocess import get_named_mask_path


def parse_args():
    p = argparse.ArgumentParser(description="Per-sample explainability: what did the model look at for ONE patch.")

    p.add_argument("--finetune_dir", type=str, required=True)
    p.add_argument("--checkpoint_name", type=str, default="best_model.pt")

    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--labels_csv", type=str, required=True)
    p.add_argument("--id_column", type=str, default="name")
    p.add_argument("--target_column", type=str, default=None,
                    help="Override the CSV column to predict. Only meaningful for a "
                         "SINGLE-target run -- normally left unset, which reuses whatever "
                         "--target_column this run was actually trained with (read from "
                         "config.json). Ignored (with a warning) for a multi-target run -- use "
                         "--target_name instead to pick which of its --target_columns to explain.")
    p.add_argument("--target_name", type=str, default=None,
                    help="For a multi-target run (--target_columns at training time): which "
                         "target's prediction to explain -- REQUIRED, must exactly match one of "
                         "this run's own --target_columns (quote names with spaces/parentheses). "
                         "Ignored (with a warning) for a single-target run, which already has "
                         "exactly one output.")

    p.add_argument("--sample_id", type=str, required=True,
                    help="Filename stem of the patch to explain (matches --id_column in the "
                         "labels CSV, and the <id>.npy/<id>.nii.gz filename in --data_dir).")

    p.add_argument("--top_n_channels", type=int, default=8,
                    help="How many channels to save individual breakdowns for, ranked by THIS "
                         "sample's own importance (not the dataset-wide ranking from "
                         "analyze_global_features.py -- a channel can matter a lot for one "
                         "specific case without being globally important, or vice versa).")
    p.add_argument("--voxel_spacing_mm", type=float, default=0.5,
                    help="Spacing to write into the saved .nii.gz files, purely for correct "
                         "physical scaling when viewed in Slicer.")

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", type=str, required=True)

    return p.parse_args()


def save_nii(arr, path, spacing):
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing((spacing,) * 3)
    sitk.WriteImage(img, path)


def save_overlay_png(base_arr, overlay_arr, path, title, mask_arr=None, colorbar_label="saliency (Grad x Input)"):
    """base_arr: the actual patch (grayscale). overlay_arr: the saliency
    map (hot colormap, alpha-blended on top) -- three orthogonal mid-slices,
    high resolution. mask_arr (optional): the REAL segmentation mask,
    drawn as a green contour outline -- lets you directly compare where
    the saliency map concentrates against where the aneurysm actually is,
    rather than relying on eyeballing the grayscale patch alone. Useful
    specifically for telling apart two different possible causes of an
    apparent saliency/anatomy mismatch: if the mask itself sits centered
    but saliency is offset from it, that points to upsampling imprecision
    (the latent is heavily downsampled -- e.g. 4x for --strides 2,2,1 --
    and naive trilinear upsampling back to input resolution doesn't
    perfectly preserve the network's true receptive-field geometry, a
    well-documented limitation of CAM/Grad-CAM-style visualizations
    generally). If the MASK ITSELF looks off-center in the patch, that's
    a data/extraction problem instead, not a visualization one -- a
    different thing to go fix.
    """
    d, h, w = base_arr.shape
    overlay_vmax = overlay_arr.max() if overlay_arr.max() > 0 else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    slices = [
        (base_arr[d // 2, :, :], overlay_arr[d // 2, :, :],
         mask_arr[d // 2, :, :] if mask_arr is not None else None, "Axial (mid)"),
        (base_arr[:, h // 2, :], overlay_arr[:, h // 2, :],
         mask_arr[:, h // 2, :] if mask_arr is not None else None, "Coronal (mid)"),
        (base_arr[:, :, w // 2], overlay_arr[:, :, w // 2],
         mask_arr[:, :, w // 2] if mask_arr is not None else None, "Sagittal (mid)"),
    ]
    for ax, (base_slice, overlay_slice, mask_slice, label) in zip(axes, slices):
        ax.imshow(base_slice, cmap="gray", interpolation="bicubic")
        im = ax.imshow(overlay_slice, cmap="hot", alpha=0.55, interpolation="bicubic",
                        vmin=0, vmax=overlay_vmax)
        if mask_slice is not None and mask_slice.max() > 0:
            # Contour, not a filled overlay -- so it doesn't visually
            # compete with the saliency heatmap, just marks the boundary.
            ax.contour(mask_slice, levels=[0.5], colors="lime", linewidths=1.5)
        ax.set_title(label, fontsize=13)
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.7, label=colorbar_label)
    if mask_arr is not None:
        title += "\n(green outline = real segmentation mask, for direct comparison)"
    fig.suptitle(title, fontsize=14)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def compute_combined_gradient_saliency(importance_np, patch_size_vox):
    """Sums Grad x Input importance across ALL channels (unnormalized --
    a channel contributing 10x more SHOULD dominate this view, an
    accurate reflection of what actually drove the prediction) and
    upsamples to input resolution. Extracted as a standalone function so
    other scripts (e.g. compute_saliency_dice.py) can reuse the exact same
    combined-saliency definition rather than reimplementing it slightly
    differently.
    """
    combined_latent = importance_np.sum(axis=0, keepdims=True)  # (1, D', H', W')
    combined_t = torch.as_tensor(combined_latent, dtype=torch.float32).unsqueeze(0)  # (1,1,D',H',W')
    combined_upsampled = F.interpolate(
        combined_t, size=(patch_size_vox,) * 3, mode="trilinear", align_corners=False
    )[0, 0].numpy()  # (D, H, W) at input resolution
    return combined_upsampled


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.finetune_dir, "config.json"), "r") as f:
        train_args = SimpleNamespace(**json.load(f))

    assert_analyzable_run(train_args, args.finetune_dir)

    train_args.data_dir = args.data_dir
    train_args.labels_csv = args.labels_csv
    train_args.id_column = args.id_column
    multi_target_from_config = bool(getattr(train_args, "target_columns", None))
    if args.target_column is not None:
        if multi_target_from_config:
            print(f"[WARN] --target_column {args.target_column!r} given, but this run used "
                  f"--target_columns (multi-target) -- ignored. Use --target_name to pick which "
                  f"target to explain instead.")
        else:
            train_args.target_column = args.target_column

    pretrain_cfg = resolve_pretrain_cfg(train_args)

    model = load_model(
        train_args=train_args, pretrain_cfg=pretrain_cfg, device=args.device,
        finetune_dir=args.finetune_dir, checkpoint_name=args.checkpoint_name,
    )
    model.eval()

    multi_target, target_idx, target_display_name = resolve_target_selection(train_args, args.target_name)

    sparsity = getattr(model.encoder, "sparsity", "none")
    # BUG FIX: same fix as analyze_global_features.py's analyze_one_sample caller
    # -- this used to be just (sparsity == "topk"), ignoring
    # --reapply_topk_sparsity. PretrainedEncoder.forward() (finetune.py) only
    # actually applies top-k masking when BOTH self.sparsity == "topk" AND
    # self.reapply_topk_sparsity are true, so a --reapply_topk_sparsity false
    # checkpoint has model.encoder.sparsity=="topk" but a fully dense z --
    # without this fix, every printed "fired=True/False" label below would be
    # wrong (near-always True, since a dense latent is almost never exactly 0).
    is_topk = (sparsity == "topk") and getattr(model.encoder, "reapply_topk_sparsity", True)

    # -------------------------------------------------------------
    # Find the one requested sample
    # -------------------------------------------------------------

    records = build_records(train_args)
    matching = [r for r in records if os.path.splitext(os.path.basename(r[0]))[0] == args.sample_id
                or os.path.basename(r[0]).startswith(args.sample_id + ".")]
    if len(matching) == 0:
        raise ValueError(f"No record found matching --sample_id {args.sample_id!r} in {args.data_dir} "
                          f"-- check the id matches a filename stem there and has a label in "
                          f"{args.labels_csv}.")
    if len(matching) > 1:
        print(f"[WARN] {len(matching)} records matched {args.sample_id!r}, using the first: "
              f"{matching[0][0]}")

    dataset = EvaluationDataset([matching[0]], pretrain_cfg, train_args)
    x, mask, y, filename = dataset[0]
    x = x.unsqueeze(0).to(args.device)
    mask_batched = mask.unsqueeze(0).to(args.device)

    # y is a scalar tensor for a single-target run, or a (n_targets,) vector
    # for a multi-target one -- select the SAME target this analysis is
    # explaining.
    true_value = float(y[target_idx]) if multi_target else float(y)
    print(f"Explaining: {filename} (target={target_display_name}, true value: {true_value:.4f})")

    # -------------------------------------------------------------
    # Prediction (for context) -- destandardize using this run's own stats
    # -------------------------------------------------------------

    target_stats_path = os.path.join(args.finetune_dir, "target_standardization.json")
    with open(target_stats_path, "r") as f:
        target_stats = json.load(f)

    with torch.no_grad():
        raw_out = model(x, mask=mask_batched)  # (1, out_dim)
    raw_value = float(raw_out[0, target_idx]) if multi_target else float(raw_out.squeeze())
    pred_original = destandardize_prediction(raw_value, target_stats, multi_target, target_idx, target_display_name)
    print(f"Predicted: {pred_original:.4f}  (error: {pred_original - true_value:+.4f})")

    # -------------------------------------------------------------
    # Gradient-based attribution for this ONE sample
    # -------------------------------------------------------------

    patch_size_vox = train_args.patch_size_vox
    importance, active_mask, _ = analyze_one_sample(
        model, x, mask_batched, target_idx=target_idx
    )
    importance_np = importance.cpu().numpy()  # (C, D', H', W')
    n_channels = importance_np.shape[0]

    # -------------------------------------------------------------
    # Combined map: sum across ALL channels (unnormalized -- see docstring),
    # upsampled to input resolution
    # -------------------------------------------------------------

    combined_upsampled = compute_combined_gradient_saliency(importance_np, patch_size_vox)

    patch_arr = x[0, 0].detach().cpu().numpy()  # (D, H, W), the actual input patch (first channel --
    # for --mask_injection concat/mask_only this is the patch or the first mask channel
    # respectively, matching whatever channel 0 of the model's actual input is).
    mask_arr = mask_batched[0, 0].detach().cpu().numpy()  # (D, H, W), the real segmentation mask
    # (already loaded above for the forward pass -- reused here purely for
    # visual comparison against the saliency map, see save_overlay_png's
    # docstring for why this matters). EvaluationDataset falls back to an
    # all-ONES mask when no real mask file exists for this sample (e.g.
    # CMHA) -- a contour of that would just outline the whole patch
    # boundary, meaningless as a comparison reference, so detect and
    # suppress it rather than draw something misleading.
    #
    # BUG FIX: this used to infer "no real mask" from mask_arr.min() ==
    # mask_arr.max() (a degenerate/uniform array) -- that correctly catches
    # EvaluationDataset's all-ones fallback, but ALSO misfires on a genuinely
    # real mask file whose content happens to be uniform within this cropped
    # patch (e.g. an all-zero mask from a mis-centered crop that misses the
    # annotated region, or an all-positive tight crop) -- either would be
    # silently (and wrongly) reported as "no real mask file". Checking the
    # mask FILE's actual existence on disk directly, the same way
    # load_mask_array itself decides, is unambiguous regardless of what the
    # file's content happens to be.
    mask_suffix_for_overlay = getattr(train_args, "mask_suffix", ["_mask"])[0]
    has_real_mask = os.path.exists(get_named_mask_path(matching[0][0], mask_suffix_for_overlay))
    if not has_real_mask:
        print(f"[INFO] No real mask file for {filename} -- omitting mask contour from the "
              f"saliency overlay (nothing meaningful to compare against).")

    save_nii(patch_arr, os.path.join(args.output_dir, "patch.nii.gz"), args.voxel_spacing_mm)
    if has_real_mask:
        save_nii(mask_arr, os.path.join(args.output_dir, "mask.nii.gz"), args.voxel_spacing_mm)
    save_nii(combined_upsampled, os.path.join(args.output_dir, "saliency_combined.nii.gz"), args.voxel_spacing_mm)
    save_overlay_png(
        patch_arr, combined_upsampled,
        os.path.join(args.output_dir, "saliency_combined.png"),
        title=f"{filename} -- combined saliency (all {n_channels} channels) -- target={target_display_name}\n"
              f"true={true_value:.3f}, predicted={pred_original:.3f}",
        mask_arr=mask_arr if has_real_mask else None,
    )

    # -------------------------------------------------------------
    # Per-channel breakdown, ranked by THIS sample's own importance
    # -------------------------------------------------------------

    per_channel_sum = importance_np.reshape(n_channels, -1).sum(axis=1)
    ranking = np.argsort(-per_channel_sum)  # descending

    print(f"\nTop {min(args.top_n_channels, n_channels)} channels for THIS sample "
          f"(target={target_display_name}):")
    channel_dir = os.path.join(args.output_dir, "per_channel")
    os.makedirs(channel_dir, exist_ok=True)

    # BUG FIX: this loop used to silently `continue` (no heatmap file written)
    # for any zero-importance channel with no warning at all -- unlike
    # analyze_global_features.py's equivalent skip, which explicitly prints a
    # [WARN]. The final summary print further down also used to unconditionally
    # claim "top {args.top_n_channels} breakdowns" regardless of how many were
    # actually saved. In the worst case -- a sample hit by the topk-sparsity +
    # masked_avg pooling collapse (see conversation/PR notes: small-aneurysm
    # samples get an exactly-zero pooled feature, hence exactly-zero Grad x
    # Input everywhere) -- EVERY channel has zero importance, so per_channel/
    # ends up completely empty and saliency_combined.png is entirely blank,
    # with nothing in the console output distinguishing "this is the known
    # collapse" from "something silently broke". n_saved tracks the real count
    # so the final message reports what actually happened.
    n_saved = 0
    for rank, c in enumerate(ranking[:args.top_n_channels]):
        c = int(c)
        fired = bool(active_mask[c].any().item()) if is_topk else None
        print(f"  rank {rank}: channel {c}  importance_sum={per_channel_sum[c]:.4f}"
              + (f"  fired={fired}" if is_topk else ""))

        if per_channel_sum[c] <= 0:
            print(f"    [WARN] channel {c} (rank {rank}): zero importance for this sample -- "
                  f"skipping heatmap (would be all-zero).")
            continue
        n_saved += 1

        chan_t = torch.as_tensor(importance_np[c:c+1], dtype=torch.float32).unsqueeze(0)  # (1,1,D',H',W')
        chan_upsampled = F.interpolate(
            chan_t, size=(patch_size_vox,) * 3, mode="trilinear", align_corners=False
        )[0, 0].numpy()

        save_nii(chan_upsampled, os.path.join(channel_dir, f"rank{rank:02d}_channel{c}.nii.gz"),
                 args.voxel_spacing_mm)
        save_overlay_png(
            patch_arr, chan_upsampled,
            os.path.join(channel_dir, f"rank{rank:02d}_channel{c}.png"),
            title=f"{filename} -- channel {c} (rank {rank} for this sample) -- target={target_display_name}\n"
                  f"importance_sum={per_channel_sum[c]:.4f}"
                  + (f", fired={fired}" if is_topk else ""),
            mask_arr=mask_arr if has_real_mask else None,
        )

    if n_saved == 0:
        print(f"\n[WARN] Every one of the top {min(args.top_n_channels, n_channels)} channels had "
              f"zero importance for this sample -- per_channel/ is empty and saliency_combined "
              f"is entirely blank. This is expected for a --sparsity topk checkpoint whose pooled "
              f"feature collapsed to zero for this sample (e.g. a small aneurysm whose mask never "
              f"overlaps a surviving top-k unit) -- NOT a sign this script failed silently.")
    print(f"\nSaved to {args.output_dir}: patch.nii.gz, saliency_combined.nii.gz/.png, "
          f"per_channel/ ({n_saved} of top {args.top_n_channels} requested breakdowns actually "
          f"saved -- see above for any skipped) -- target={target_display_name}")


if __name__ == "__main__":
    main()