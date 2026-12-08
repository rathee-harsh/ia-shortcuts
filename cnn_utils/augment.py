"""
Data augmentation shared by train_cnn.py and train_ae.py: MONAI spatial / intensity
transforms and the DataLoader worker reseeding.
"""
import random

import numpy as np
import torch
from torch.utils.data import get_worker_info
from monai.transforms import (
    Compose,
    RandAdjustContrast,
    RandAffine,
    RandFlip,
    RandGaussianNoise,
    RandGaussianSmooth,
)


def build_spatial_transforms(aug_names, translate_vox=4.0):
    """Spatial augmentations (flip / affine / affine_rigid), applied jointly to the image and
    every channel stacked with it (masks, keep-regions), so they stay aligned. Returns None if
    none are requested. 'affine' includes a +/-5% scale change; 'affine_rigid' is rotation +
    translation only (use it for size-based regression targets)."""
    if not aug_names or aug_names == ["none"]:
        return None

    tfs = []
    if "flip" in aug_names:
        tfs.append(RandFlip(prob=0.5, spatial_axis=0))
        tfs.append(RandFlip(prob=0.5, spatial_axis=1))
        tfs.append(RandFlip(prob=0.5, spatial_axis=2))
    if "affine" in aug_names:
        tfs.append(RandAffine(
            prob=0.7,
            rotate_range=(0.15, 0.15, 0.15),        # radians, ~8.6 degrees max per axis
            translate_range=(translate_vox,) * 3,   # voxels
            scale_range=(0.05, 0.05, 0.05),
            padding_mode="border",
        ))
    if "affine_rigid" in aug_names:
        tfs.append(RandAffine(
            prob=0.7,
            rotate_range=(0.15, 0.15, 0.15),
            translate_range=(translate_vox,) * 3,
            scale_range=(0.0, 0.0, 0.0),            # no scaling
            padding_mode="border",
        ))
    return Compose(tfs) if tfs else None


def build_intensity_transforms(aug_names, noise_std=0.02):
    """Intensity augmentations (noise / contrast / smooth), applied to the image only.
    noise_std is in the model's input scale (~0.02 for [0, 1]-normalised data)."""
    if not aug_names or aug_names == ["none"]:
        return None

    tfs = []
    if "noise" in aug_names:
        tfs.append(RandGaussianNoise(prob=0.3, mean=0.0, std=noise_std))
    if "contrast" in aug_names:
        tfs.append(RandAdjustContrast(prob=0.3, gamma=(0.8, 1.2)))
    if "smooth" in aug_names:
        tfs.append(RandGaussianSmooth(
            prob=0.2, sigma_x=(0.25, 1.0), sigma_y=(0.25, 1.0), sigma_z=(0.25, 1.0)
        ))
    return Compose(tfs) if tfs else None


def worker_init_fn(worker_id):
    """Reseed each DataLoader worker's MONAI random transforms every epoch. Without this,
    workers forked with num_workers > 0 replay the same augmentation sequence every epoch.
    torch.initial_seed() differs per worker and per epoch."""
    worker_info = get_worker_info()
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)
    dataset = worker_info.dataset
    for attr in ("spatial_transform", "intensity_transform"):
        tf = getattr(dataset, attr, None)
        if tf is not None and hasattr(tf, "set_random_state"):
            tf.set_random_state(seed=seed)