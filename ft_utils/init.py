"""
Building blocks of finetune.py, split by purpose:

  cli         command-line arguments (parse_args)
  preprocess  image I/O, HU window, resampling, crop/pad, companion-file paths
  masks       mask channels (--mask_suffix/_thresholds/_dilate_mm/_shape/_union),
              context ablation regions (mask / sphere), sanity checks
  data        records + labels, train/val/test/CV splits, DownstreamDataset, dataloaders
  model       encoders (AE / CT-FM), prediction heads, optimiser
  metrics     losses, classification/regression metrics, per-case predictions CSV

finetune.py keeps build_run / run_epoch / main and imports what it needs from
here; other scripts import these modules directly.
"""
import os
import sys

# The modules import train_ae.py, which lives next to this package (one level up).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)