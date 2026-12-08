"""
Run a trained VAE or sparse AE on a handful of IA patches and save both the
original patch and its reconstruction as .nii.gz files (viewable in 3D Slicer).

Supports:
    - VAE
    - plain AE
    - sparse AE with top-k sparsity

All normalization/model-architecture settings are read from the training
run's config.json, so the reconstruction path matches the training run.

Usage:

    python reconstruct_patches.py \
        --run_dir runs/ae_v1 \
        --data_dir RSNA_data/patches \
        --output_dir runs/ae_v1/recon_samples \
        --num_samples 8

Note on spatial metadata: individual patches don't carry the origin/direction
of the original full-brain scan they came from (only spacing was preserved
through extraction), so these are saved as standalone volumes with correct
physical size/spacing but identity origin/direction.
"""

import os
import sys
import glob
import json
import random
import argparse
from types import SimpleNamespace

import numpy as np
import torch
import SimpleITK as sitk


# train_vae.py must be importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_ae import build_model


def parse_args():
    p = argparse.ArgumentParser(
        description="Reconstruct sample IA patches through a trained VAE/AE."
    )

    p.add_argument(
        "--run_dir",
        type=str,
        required=True,
        help="Folder containing config.json and last_model.pt from training",
    )

    p.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Folder of .npy patches to sample from",
    )

    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Where to save original/reconstruction .nii.gz pairs",
    )

    p.add_argument(
        "--num_samples",
        type=int,
        default=8,
        help="How many patches to reconstruct (0 = all patches)",
    )

    p.add_argument(
        "--spacing_mm",
        type=float,
        default=None,
        help=(
            "Isotropic voxel spacing (mm) used when patches were extracted. "
            "If omitted, uses target_spacing_mm from config if available, "
            "otherwise assumes 1.0 mm."
        ),
    )

    return p.parse_args()


def load_config(run_dir):
    config_path = os.path.join(run_dir, "config.json")

    with open(config_path, "r") as f:
        config = json.load(f)

    return SimpleNamespace(**config)


def normalize_patch(arr, cfg):
    """
    Apply exactly the same deterministic normalization used during training.
    """

    if getattr(cfg, "normalize", None) == "hu_window":

        arr = np.clip(
            arr,
            cfg.norm_hu_min,
            cfg.norm_hu_max,
        )

        arr = (
            arr - cfg.norm_hu_min
        ) / (
            cfg.norm_hu_max - cfg.norm_hu_min
        )

    return arr.astype(np.float32)


def denormalize_patch(arr, cfg):
    """
    Convert model output back to approximately HU for Slicer viewing.
    """

    if getattr(cfg, "normalize", None) == "hu_window":

        arr = (
            arr * (cfg.norm_hu_max - cfg.norm_hu_min)
            + cfg.norm_hu_min
        )

    return arr.astype(np.float32)


def save_nifti(arr_dhw, spacing_mm, out_path):
    """
    Save (D,H,W) NumPy array as a standalone NIfTI volume.
    """

    img = sitk.GetImageFromArray(arr_dhw)

    img.SetSpacing(
        (
            spacing_mm,
            spacing_mm,
            spacing_mm,
        )
    )

    sitk.WriteImage(img, out_path)


def get_reconstruction(model, inp, cfg):
    """
    Run the model and extract the reconstruction regardless of whether
    the trained model is a VAE, AE, or sparse AE.

    Expected possibilities:

        VAE:
            model(x) -> (reconstruction, z_mu, z_sigma)

        AE:
            model(x) -> reconstruction

        Some AE implementations:
            model(x) -> (reconstruction, latent)

    The reconstruction is always assumed to be the first returned object
    when the model returns a tuple/list.
    """

    output = model(inp)

    # VAE / AE implementations returning multiple values
    if isinstance(output, (tuple, list)):

        if len(output) == 0:
            raise RuntimeError(
                "Model returned an empty tuple/list."
            )

        recon = output[0]

    # Plain AE returning just reconstruction
    elif torch.is_tensor(output):

        recon = output

    else:

        raise RuntimeError(
            f"Unexpected model output type: {type(output)}"
        )

    if not torch.is_tensor(recon):
        raise RuntimeError(
            f"Reconstruction is not a torch Tensor. "
            f"Got: {type(recon)}"
        )

    return recon


def describe_model(cfg):
    """
    Print useful information about the training run.
    """

    model_type = getattr(
        cfg,
        "model_type",
        "unknown",
    )

    sparsity = getattr(
        cfg,
        "sparsity",
        "none",
    )

    topk_k = getattr(
        cfg,
        "topk_k",
        None,
    )

    print()
    print("========================================")
    print("Training configuration")
    print("========================================")
    print(f"Model type: {model_type}")
    print(f"Sparsity:   {sparsity}")

    if sparsity == "topk":
        print(f"Top-k k:    {topk_k}")

    if hasattr(cfg, "latent_channels"):
        print(f"Latent channels: {cfg.latent_channels}")

    if hasattr(cfg, "latent_size"):
        print(f"Latent size:     {cfg.latent_size}")

    if hasattr(cfg, "normalize"):
        print(f"Normalization:   {cfg.normalize}")

    if getattr(cfg, "normalize", None) == "hu_window":
        print(
            f"HU window:       "
            f"{cfg.norm_hu_min} -> {cfg.norm_hu_max}"
        )

    print("========================================")
    print()


def main():

    args = parse_args()

    os.makedirs(
        args.output_dir,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # Load training configuration
    # ------------------------------------------------------------

    cfg = load_config(args.run_dir)

    describe_model(cfg)

    print(
        f"Loaded config from {args.run_dir}"
    )

    # ------------------------------------------------------------
    # Device
    # ------------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    # ------------------------------------------------------------
    # Build EXACT same model architecture
    # ------------------------------------------------------------

    model = build_model(cfg).to(device)

    checkpoint_path = os.path.join(
        args.run_dir,
        "last_model.pt",
    )

    if not os.path.exists(checkpoint_path):

        raise FileNotFoundError(
            f"Could not find checkpoint:\n"
            f"{checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    print(
        f"Loaded weights from {checkpoint_path}"
    )

    # ------------------------------------------------------------
    # Find patches
    # ------------------------------------------------------------

    all_files = sorted(
        glob.glob(
            os.path.join(
                args.data_dir,
                "*.npy",
            )
        )
    )

    if len(all_files) == 0:

        raise RuntimeError(
            f"No .npy patches found in {args.data_dir}"
        )

    # ------------------------------------------------------------
    # Select samples
    # ------------------------------------------------------------

    if (
        args.num_samples == 0
        or args.num_samples >= len(all_files)
    ):

        selected_files = all_files

    else:

        rng = random.Random(
            getattr(
                cfg,
                "seed",
                42,
            )
        )

        selected_files = rng.sample(
            all_files,
            args.num_samples,
        )

    print(
        f"Reconstructing "
        f"{len(selected_files)} / {len(all_files)} patches"
    )

    # ------------------------------------------------------------
    # Determine spacing
    # ------------------------------------------------------------

    if args.spacing_mm is not None:

        spacing_mm = args.spacing_mm

    else:

        spacing_mm = float(
            getattr(
                cfg,
                "target_spacing_mm",
                1.0,
            )
        )

        print(
            f"[WARN] --spacing_mm not given; "
            f"assuming {spacing_mm} mm."
        )

    # ------------------------------------------------------------
    # Reconstruction
    # ------------------------------------------------------------

    with torch.no_grad():

        for path in selected_files:

            stem = os.path.splitext(
                os.path.basename(path)
            )[0]

            # ----------------------------------------------------
            # Load raw patch
            # ----------------------------------------------------

            raw_arr = np.load(
                path
            ).astype(np.float32)

            # Expected:
            # (D,H,W)

            # ----------------------------------------------------
            # Normalize exactly as during training
            # ----------------------------------------------------

            norm_arr = normalize_patch(
                raw_arr,
                cfg,
            )

            # ----------------------------------------------------
            # Add batch/channel dimensions
            # ----------------------------------------------------

            inp = torch.from_numpy(
                norm_arr
            )[None, None, ...].to(device)

            # Shape:
            # (1,1,D,H,W)

            # ----------------------------------------------------
            # Run trained model
            # ----------------------------------------------------

            recon = get_reconstruction(
                model,
                inp,
                cfg,
            )

            # ----------------------------------------------------
            # Remove batch/channel dimensions
            # ----------------------------------------------------

            recon_arr = (
                recon
                .squeeze(0)
                .squeeze(0)
                .cpu()
                .numpy()
            )

            # ----------------------------------------------------
            # Convert back to HU
            # ----------------------------------------------------

            original_hu = denormalize_patch(
                norm_arr,
                cfg,
            )

            recon_hu = denormalize_patch(
                recon_arr,
                cfg,
            )

            # ----------------------------------------------------
            # Print statistics
            # ----------------------------------------------------

            print(
                f"{stem}: "
                f"original_hu["
                f"min={original_hu.min():.1f}, "
                f"max={original_hu.max():.1f}, "
                f"mean={original_hu.mean():.1f}"
                f"] | "
                f"recon_hu["
                f"min={recon_hu.min():.1f}, "
                f"max={recon_hu.max():.1f}, "
                f"mean={recon_hu.mean():.1f}"
                f"]"
            )

            # ----------------------------------------------------
            # Save original
            # ----------------------------------------------------

            save_nifti(
                original_hu,
                spacing_mm,
                os.path.join(
                    args.output_dir,
                    f"{stem}_original.nii.gz",
                ),
            )

            # ----------------------------------------------------
            # Save reconstruction
            # ----------------------------------------------------

            save_nifti(
                recon_hu,
                spacing_mm,
                os.path.join(
                    args.output_dir,
                    f"{stem}_recon.nii.gz",
                ),
            )

    print()
    print(
        f"Done. Saved "
        f"{len(selected_files)} "
        f"original/reconstruction pairs "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()