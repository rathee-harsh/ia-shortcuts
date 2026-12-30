# Shortcuts in deep learning models for intracranial aneurysm rupture status classification

To see how to run the models, read the comments at the top of `run_secdata.sh` (SECDATA cases)
and `thesis_experiments.sh` (training and evaluation as done for the thesis).

## Background

CNNs and radiomics models were trained to classify intracranial aneurysms as ruptured or
unruptured from CTA patches. Training used the Bo internal dataset; Bo external, CMHA and RU are
external CTA test sets. RB is a longitudinal MRI (TOF-MRA) dataset with stability labels
(stable / unstable), used to test whether the rupture-status models transfer to stability.

## Files

| File / folder | What it does |
|---|---|
| `train_cnn.py` | Trains a CNN (encoder of MONAI's AutoEncoder + linear head) on 64³ patches; from scratch, or from a pretrained encoder. |
| `cnn_utils/` | Building blocks of `train_cnn.py`: CLI, preprocessing, augmentation, masks / context ablation, data loading, model, metrics. |
| `eval_external_rupture.py` | Scores every trained CNN (`<root>/cls/<CONFIG>/seed*/`) on external patch sets; writes per-case predictions. |
| `radiomics_features.py` | Extracts PyRadiomics features (shape, first-order, texture) inside the aneurysm mask, for a chosen HU window. |
| `radiomics_baseline.py` | Fits L2 logistic-regression models on the radiomics features (Bo Tr, C chosen on Bo Ts) and scores external sets; `--saved` applies an already trained model. |
| `gradcam_rupture.py` | Grad-CAM / Grad-CAM++ / Score-CAM maps and their enrichment by distance band and tissue class around the aneurysm. |
| `collect_saliency.py` | Stacks the saliency summaries of `gradcam_rupture.py` (all methods, configs, sets) into two tables. |
| `collect_rupture_stats.py` | All metrics from the prediction files: AUROC with patient-clustered bootstrap CIs, seed ensembles, model comparisons. |
| `rb_summary.py` | RB transfer result: AUROC (stable vs unstable) of the Bo-trained shape models with a bootstrap CI. |
| `prepare_secdata_patches.py` | SECDATA: cuts one 64³ patch per aneurysm from a table (.csv); the table gives the path of each aneurysm's `.mrk.json` point (`fpath`), the CT is found next to it. Writes `data/patches_05_32/`, `data/labels.csv`. |
| `prepare_secdata_masks.py` | SECDATA: converts the segmentations into `<id>_mask.npy` on the same patch grid. See the comment at the top for the expected file naming. |
| `run_secdata.sh` | SECDATA: runs everything in order (patches, masks, evaluation of all models, Grad-CAM, radiomics, stats); usage in the comment at the top. |
| `conda.def`, `environment_ia.yml`, `environment_radiomics.yml` | Recipe of the container: `ia` env (PyTorch, MONAI, …) and `radiomics` env (Python 3.11, pyradiomics 3.0.1). |
| `env.sif` | The built container (Apptainer/Singularity). `python` inside it is the `ia` env; radiomics: `/opt/conda/envs/radiomics/bin/python`. |

## Input data for `train_cnn.py`

```
<data_dir>/
  <id>.npy          CTA patch: float32, raw HU, shape 64x64x64 (z, y, x), 0.5 mm isotropic
                    (32 mm cube) centred on the aneurysm, LPS orientation
  <id>_mask.npy     aneurysm mask, same grid, 0/1 -- needed by the shape model and the
                    context ablations (keep / hide)
<labels_csv>        columns id, ruptured (no / yes); id = patch file name without .npy
```

`--val_prefix Ts` takes every id starting with `Ts` as the validation set (Bo: `Tr*` / `Ts*`).

## Settings and experiments

All training options and their defaults are defined in `cnn_utils/cli.py`
(`python train_cnn.py --help`). `thesis_experiments.sh` shows how the CNNs were trained and
evaluated for the thesis, including the exact parameters of every configuration.
