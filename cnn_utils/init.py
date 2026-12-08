"""
Building blocks of train_cnn.py, split by purpose:

  cli         command-line arguments
  preprocess  image I/O, HU window, resampling, crop/pad, companion-file names
  augment     spatial / intensity augmentation, DataLoader worker reseeding
  masks       mask channels and context-ablation regions
  data        records, labels, splits, DownstreamDataset, dataloaders
  model       encoders, prediction heads, optimiser
  metrics     losses, metrics, per-case predictions CSV
"""