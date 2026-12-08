#!/usr/bin/env python3
"""
Score every trained rupture model on the external test sets.

Finds every run that has config.json + best_model.pt under
    <root>/cls/<CONFIG>/seed<N>/     (finetune.py runs)
    <root>/probes/<CONFIG>/          (frozen_finetune.py probes; their best_model.pt is a
                                      finetune-format checkpoint with the logistic regression
                                      folded into a linear head)
rebuilds each model EXACTLY from its own config.json (architecture, HU window, input
channels / mask injection, mask dilation, context ablation, pooling, head) and writes

    <run>/eval/<set>_predictions.csv   case_id, split, label (1 = positive class),
                                       prob_positive, true_class, pred_class, prob_<class>
    <run>/eval/<set>_metrics.json      n, n_pos, auroc, auprc, brier, accuracy

which collect_rupture_results.py picks up as split 'eval/<set>'.

External sets are given as NAME=PATCH_DIR=LABELS_CSV (labels in the internal format:
columns id, ruptured with no/yes; blank = excluded). Make them with
prepare_external_labels.py.

Example:
  python eval_external.py --root runs_rupture \
      --external boext=/scratch/.../bo_data_o/external/patches_05_32=runs_rupture/external_labels/boext_labels.csv \
      --external cmha=/scratch/.../CMHA_data/patches_05_32=runs_rupture/external_labels/cmha_labels.csv
"""
import os
import sys
import json
import glob
import copy
import argparse
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# finetune.py was modularised into ft_utils/: collect the building blocks under one name
from types import SimpleNamespace as _NS                        # noqa: E402
from ft_utils import data as _ftd, masks as _ftk, metrics as _ftx, model as _ftm  # noqa: E402
ft = _NS(**{k: v for mod in (_ftm, _ftd, _ftk, _ftx) for k, v in vars(mod).items() if not k.startswith("__")})


def find_runs(root):
    runs = sorted(glob.glob(os.path.join(root, "cls", "*", "seed*"))) + \
           sorted(glob.glob(os.path.join(root, "probes", "*")))
    return [r for r in runs if os.path.isfile(os.path.join(r, "config.json"))
            and os.path.isfile(os.path.join(r, "best_model.pt"))]


def build_model(args, device):
    """Rebuild EncoderWithHead from a run's saved config (args) and return (model, cfg).
    cfg carries the HU window used by DownstreamDataset (normalize/norm_hu_min/max)."""
    cfg = ft.build_arch_cfg(args)          # saved config already holds the RESOLVED fields
    if args.model_type == "ctfm":
        encoder, cfg = ft.load_encoder(args, cfg)   # CT-FM architecture (weights overwritten below)
    else:
        # pretrained / scratch / finetuned AE: same architecture, decoder freed BEFORE loading,
        # because finetune.py saved the checkpoint after freeing it.
        full = ft.build_architecture(cfg)
        ft.free_decoder_if_unused(full, cfg)
        encoder = ft.PretrainedEncoder(full, "ae", sparsity=getattr(cfg, "sparsity", "none"),
                                       topk_k=getattr(cfg, "topk_k", None),
                                       reapply_topk_sparsity=getattr(args, "reapply_topk_sparsity", True))
    encoder = encoder.to(device)
    latent_c, _ = ft.infer_latent_channels(encoder, args, device)
    if getattr(args, "target_columns", None):
        raise ValueError("multi-target regression runs are not supported here")
    head = ft.PredictionHead(latent_c, args.head_hidden_dim, args.num_classes,
                             pool_type=args.pool_type, dropout=args.dropout, head_type=args.head_type,
                             n_mask_channels=ft.effective_n_mask_channels(args))
    model = ft.EncoderWithHead(encoder, head).to(device)
    return model, cfg


@torch.no_grad()
def predict(model, records, cfg, args, device, batch_size, num_workers):
    ds = ft.DownstreamDataset(records, cfg, args)        # no augmentation
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    model.eval()
    probs, labels = [], []
    for x, mask, y in loader:
        out = model(x.to(device), mask=mask.to(device)).float()
        probs.append(torch.softmax(out, dim=1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="runs_rupture")
    ap.add_argument("--external", action="append", required=True,
                    help="NAME=PATCH_DIR=LABELS_CSV (repeatable)")
    ap.add_argument("--id_column", default="id")
    ap.add_argument("--target_column", default="ruptured")
    ap.add_argument("--only", nargs="*", default=None,
                    help="only runs whose path contains one of these substrings")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    sets = []
    for spec in a.external:
        parts = spec.split("=")
        if len(parts) != 3:
            raise SystemExit(f"--external {spec!r}: expected NAME=PATCH_DIR=LABELS_CSV")
        sets.append(tuple(parts))

    runs = find_runs(a.root)
    if a.only:
        runs = [r for r in runs if any(s in r for s in a.only)]
    print(f"{len(runs)} runs with config.json + best_model.pt under {a.root}")

    n_done = n_skip = n_fail = 0
    for run in runs:
        todo = [s for s in sets if a.overwrite or
                not os.path.isfile(os.path.join(run, "eval", f"{s[0]}_predictions.csv"))]
        if not todo:
            n_skip += 1
            continue
        with open(os.path.join(run, "config.json")) as f:
            args = SimpleNamespace(**json.load(f))
        if args.task != "classification":
            print(f"[skip] {run}: task {args.task}")
            continue
        args.device = a.device
        try:
            model, cfg = build_model(args, a.device)
            state = torch.load(os.path.join(run, "best_model.pt"), map_location=a.device)
            model.load_state_dict(state, strict=True)
        except Exception as e:  # keep going with the other runs, report at the end
            print(f"[FAIL] {run}: could not rebuild/load model: {e}")
            n_fail += 1
            continue

        os.makedirs(os.path.join(run, "eval"), exist_ok=True)
        pos = getattr(args, "positive_class_index", None)
        for name, patch_dir, labels_csv in todo:
            ext = copy.copy(args)
            ext.data_dir, ext.labels_csv = patch_dir, labels_csv
            ext.id_column, ext.target_column = a.id_column, a.target_column
            records = ft.build_records(ext)                      # applies the run's class mapping
            ft.validate_context_masks(records, ext, label=f"{name} records")
            ft.validate_injection_masks(records, ext, label=f"{name} records")
            probs, labels = predict(model, records, cfg, ext, a.device, a.batch_size, a.num_workers)
            preds = probs.argmax(axis=1)
            ids = [ft.record_case_id(p) for p, _t in records]
            df = ft.classification_predictions_df(ids, labels, probs, preds, ext, name)
            df.to_csv(os.path.join(run, "eval", f"{name}_predictions.csv"), index=False)
            m = ft.classification_prob_metrics(labels, probs, pos)
            m.update(n=int(len(labels)), n_pos=int(df["label"].sum()) if "label" in df else None,
                     accuracy=float((preds == labels).mean()))
            with open(os.path.join(run, "eval", f"{name}_metrics.json"), "w") as f:
                json.dump(m, f, indent=2)
            print(f"[{name}] {os.path.relpath(run, a.root)}: n={m['n']} AUROC {m['auroc']:.3f} "
                  f"AUPRC {m['auprc']:.3f} Brier {m['brier']:.3f}")
        n_done += 1
        del model
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    print(f"\ndone: {n_done} runs evaluated, {n_skip} already complete, {n_fail} failed")
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()