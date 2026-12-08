"""
LR range test ("LR finder") for finetune.py.

Same exponential-sweep idea as lr_finder_ae.py (see that file's docstring
for the method itself), applied to the two-stage fine-tuning schedule
finetune.py actually uses: a frozen-encoder stage trained at --lr, and
(for --finetune_mode staged/full) an unfrozen stage where the encoder
trains at its own --encoder_lr while the head keeps its --lr. Grid-
searching both jointly is wasteful; this script sweeps them one at a time,
matching how the real run treats them:

  1. --stage head:    encoder frozen, sweep --lr (the head's LR).
  2. --stage encoder:  encoder unfrozen, head LR held fixed at whatever
                       --lr you pass (normally the value chosen from step 1,
                       ideally after training the head at that LR for a
                       while first so the encoder sweep isn't fighting a
                       still-random head), sweep --encoder_lr.

This script reuses finetune.py's OWN parse_args(), build_run(), loss_fn,
run_epoch, set_encoder_trainable and build_optimizer -- it does not
reimplement the model-construction/data-pipeline logic (config
inheritance from a pretrained run, --mask_injection channel handling,
target standardization, etc). That ~300-line block lives in build_run()
in finetune.py precisely so a second copy never has to be written and
never drifts out of sync with it -- see build_run's and
split_records_cv's docstrings there.

Usage: pass every flag you'd give finetune.py (--data_dir, --labels_csv,
--model_type, --run_dir if applicable, etc.) plus --stage and the
--lrfind_* sweep options. It does NOT train a real model to completion or
overwrite a real run's checkpoints -- point --output_dir at a throwaway
directory; build_run() will still write a config.json/
target_standardization.json there since it always does, but nothing else
gets saved.

Example (stage 1, head LR, encoder frozen):
    python lr_finder_finetune.py --stage head \\
        --model_type pretrained --run_dir /path/to/ae_run \\
        --data_dir "$CMHA_DIR" --labels_csv labels.csv \\
        --target_column diameter --pool_type masked_avg \\
        --lrfind_out lr_find_head.png

Example (stage 2, encoder LR, encoder unfrozen, head LR fixed at the value
picked from stage 1):
    python lr_finder_finetune.py --stage encoder --lr 3e-4 \\
        --model_type pretrained --run_dir /path/to/ae_run \\
        --data_dir "$CMHA_DIR" --labels_csv labels.csv \\
        --target_column diameter --pool_type masked_avg \\
        --lrfind_out lr_find_encoder.png
"""
import sys
import argparse

import numpy as np
import torch

import ia_stability.train_cnn as ft


def parse_lrfind_args(argv):
    """Split argv into (lrfind-specific args, remaining finetune.py args).

    Same trick as lr_finder_ae.py: pull out this script's own flags with
    parse_known_args, hand the rest to finetune.parse_args() unchanged, so
    every finetune.py flag (--model_type, --run_dir, --pool_type, ...)
    works here exactly as it does for a real run.
    """
    # allow_abbrev=False: without it, argparse's prefix-matching treats
    # e.g. "--lr" or "--lrfind" itself (finetune.py flags -- --lr is one)
    # as an ambiguous abbreviation of --lrfind_min/--lrfind_max/etc
    # registered on THIS parser, and errors out before finetune.py's own
    # parser ever sees --lr at all.
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--stage", type=str, choices=["head", "encoder"], required=True,
                    help="'head': freeze the encoder and sweep --lr. 'encoder': unfreeze the "
                         "encoder, hold --lr fixed, and sweep --encoder_lr. Run 'head' first.")
    p.add_argument("--lrfind_min", type=float, default=1e-7,
                    help="Starting (smallest) LR of the sweep.")
    p.add_argument("--lrfind_max", type=float, default=1.0,
                    help="Ending (largest) LR of the sweep, if training doesn't diverge first.")
    p.add_argument("--lrfind_iters", type=int, default=150,
                    help="Number of training steps in the sweep. Fine-tuning datasets (e.g. "
                         "CMHA) are small, so 100-200 is usually plenty -- don't need to cover "
                         "more iterations than you'd see in a real epoch or two.")
    p.add_argument("--lrfind_smooth", type=float, default=0.05,
                    help="EMA smoothing factor for the loss curve. Smaller = smoother.")
    p.add_argument("--lrfind_diverge_factor", type=float, default=4.0,
                    help="Stop early once the smoothed loss exceeds this factor times its running minimum.")
    p.add_argument("--lrfind_out", type=str, default="lr_find_finetune.png",
                    help="Where to save the loss-vs-LR plot.")
    p.add_argument("--lrfind_csv", type=str, default=None,
                    help="Optional path to also dump the raw (lr, loss, smoothed_loss) curve as CSV.")
    lrfind_args, remaining = p.parse_known_args(argv)
    return lrfind_args, remaining


def suggest_lr(lrs, smoothed_losses, skip_start=10, skip_end=5):
    """Steepest-descent LR pick -- identical logic to lr_finder_ae.py's
    suggest_lr(); duplicated rather than imported because it has no
    dependency on either training script and importing across the two
    finder scripts for one small numpy function would be more indirection
    than it's worth. If this logic ever needs to change, change it in both
    places.
    """
    log_lrs = np.log10(np.asarray(lrs))
    losses = np.asarray(smoothed_losses)
    lo = min(skip_start, max(len(losses) - 3, 0))
    hi = len(losses) - min(skip_end, max(len(losses) - lo - 3, 0))
    if hi - lo < 3:
        lo, hi = 0, len(losses)
    if hi - lo < 3:
        return None
    grads = np.gradient(losses[lo:hi], log_lrs[lo:hi])
    idx = lo + int(np.argmin(grads))
    return float(lrs[idx])


def main():
    lrfind_args, remaining = parse_lrfind_args(sys.argv[1:])

    sys.argv = [sys.argv[0]] + remaining
    args = ft.parse_args()
    ft.set_seed(args.seed)
    import os
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[lr_finder_finetune] stage={lrfind_args.stage} -- sweeping LR from "
          f"{lrfind_args.lrfind_min:.2e} to {lrfind_args.lrfind_max:.2e} over "
          f"{lrfind_args.lrfind_iters} iterations")

    (model, train_loader, val_loader, test_loader, loss_fn, target_mean, target_std,
     train_target_abs_mean, train_target_abs_median, pretrain_cfg) = ft.build_run(args)

    if lrfind_args.stage == "head":
        encoder_trainable = False
    else:
        encoder_trainable = True
        if args.model_type == "scratch":
            print("[lr_finder_finetune] [WARN] --stage encoder with --model_type scratch: "
                  "build_optimizer() ties the encoder LR to --lr for scratch models (there's "
                  "no separate warm-started encoder to protect with a smaller LR), so this "
                  "sweep still moves the encoder's LR independently but the head's LR was "
                  "already fixed at whatever --lr you passed, same as a real scratch run.")

    ft.set_encoder_trainable(model, encoder_trainable)
    optimizer = ft.build_optimizer(model, args, encoder_trainable=encoder_trainable)

    # Which param group's LR the sweep actually drives:
    #   stage=head    -> only one group exists (head), index 0.
    #   stage=encoder -> two groups exist, [0]=head (kept fixed at --lr),
    #                    [1]=encoder (swept) -- matches the order
    #                    build_optimizer() constructs them in.
    sweep_group_idx = 0 if lrfind_args.stage == "head" else 1
    if lrfind_args.stage == "encoder":
        print(f"[lr_finder_finetune] head LR held fixed at {args.lr:.2e} "
              f"(param_groups[0]) while sweeping the encoder (param_groups[1]).")

    n_iter = lrfind_args.lrfind_iters
    gamma = (lrfind_args.lrfind_max / lrfind_args.lrfind_min) ** (1.0 / max(n_iter - 1, 1))

    def cycle(loader):
        while True:
            for b in loader:
                yield b

    data_iter = cycle(train_loader)

    lrs, raw_losses, smoothed_losses = [], [], []
    avg_loss = 0.0
    best_smoothed = float("inf")

    lr = lrfind_args.lrfind_min
    for it in range(n_iter):
        optimizer.param_groups[sweep_group_idx]["lr"] = lr

        batch = next(data_iter)
        # run_epoch() owns the entire forward/loss/backward/step for a
        # batch internally (unlike train_ae.py, this script's loss logic
        # was never split into a separate function) -- rather than copy
        # that block out here and risk it drifting from finetune.py's real
        # training loop, hand it a single-batch "loader" (any iterable of
        # (x, mask, y) tuples works, per run_epoch's own `for x, mask, y in
        # loader:`) so it runs exactly one optimizer step, using the exact
        # same code path a real epoch does.
        metrics = ft.run_epoch(
            model, [batch], args, loss_fn, optimizer=optimizer,
            target_mean=target_mean, target_std=target_std,
            train_target_abs_mean=train_target_abs_mean,
            train_target_abs_median=train_target_abs_median,
        )
        loss_val = metrics["loss"]

        beta = lrfind_args.lrfind_smooth
        avg_loss = beta * loss_val + (1 - beta) * avg_loss
        smoothed = avg_loss / (1 - (1 - beta) ** (it + 1))

        lrs.append(lr)
        raw_losses.append(loss_val)
        smoothed_losses.append(smoothed)

        if not np.isfinite(smoothed):
            print(f"[lr_finder_finetune] stopping at iter {it} (lr={lr:.2e}): loss is non-finite.")
            break

        best_smoothed = min(best_smoothed, smoothed)
        if it > 10 and smoothed > lrfind_args.lrfind_diverge_factor * best_smoothed:
            print(f"[lr_finder_finetune] stopping at iter {it} (lr={lr:.2e}): "
                  f"loss diverged past {lrfind_args.lrfind_diverge_factor}x its minimum.")
            break

        if it % max(n_iter // 20, 1) == 0:
            print(f"  iter {it:4d}  lr {lr:.3e}  loss {loss_val:.4f}  smoothed {smoothed:.4f}")

        lr *= gamma

    suggested = suggest_lr(lrs, smoothed_losses)

    if lrfind_args.lrfind_csv:
        import pandas as pd
        pd.DataFrame({"lr": lrs, "loss": raw_losses, "smoothed_loss": smoothed_losses}).to_csv(
            lrfind_args.lrfind_csv, index=False)
        print(f"[lr_finder_finetune] raw curve saved to {lrfind_args.lrfind_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(lrs, raw_losses, alpha=0.3, label="raw loss")
        ax.plot(lrs, smoothed_losses, label="smoothed loss")
        if suggested is not None:
            ax.axvline(suggested, color="red", linestyle="--",
                        label=f"steepest-descent LR = {suggested:.2e}")
        ax.set_xscale("log")
        ax.set_xlabel(f"learning rate ({'head' if lrfind_args.stage == 'head' else 'encoder'})")
        ax.set_ylabel("training loss")
        ax.set_title(f"LR range test -- finetune.py (--stage {lrfind_args.stage})")
        # Same reasoning as lr_finder_ae.py: the last few pre-divergence
        # iterations can blow up by orders of magnitude and would otherwise
        # flatten the informative part of the curve into an unreadable
        # line along the bottom of a linear y-axis.
        stable = np.asarray(smoothed_losses[: max(len(smoothed_losses) - 3, 1)])
        if len(stable) > 0 and np.all(np.isfinite(stable)):
            lo, hi = float(np.min(stable)), float(np.max(stable))
            pad = 0.1 * max(hi - lo, abs(hi) * 0.1, 1e-8)
            ax.set_ylim(lo - pad, hi + pad)
        ax.legend()
        fig.tight_layout()
        fig.savefig(lrfind_args.lrfind_out, dpi=150)
        print(f"[lr_finder_finetune] plot saved to {lrfind_args.lrfind_out}")
    except ImportError:
        print("[lr_finder_finetune] matplotlib not available -- skipping plot, use "
              "--lrfind_csv to get the raw curve instead.")

    flag_name = "--lr" if lrfind_args.stage == "head" else "--encoder_lr"
    if suggested is not None:
        print(f"\n[lr_finder_finetune] suggested {flag_name} (steepest descent point): {suggested:.2e}")
        print(f"[lr_finder_finetune] a reasonable value to actually train with is a few x to "
              f"10x below that, e.g. {suggested / 5:.2e} to {suggested / 10:.2e} -- look at "
              f"the plot before committing, this is a starting point, not a verdict.")
        if lrfind_args.stage == "head":
            print(f"[lr_finder_finetune] next: rerun with --stage encoder --lr <your chosen "
                  f"head LR> to sweep --encoder_lr.")
    else:
        print("\n[lr_finder_finetune] could not compute a suggestion (too few valid iterations "
              "before divergence/non-finite loss) -- inspect the plot/CSV manually.")


if __name__ == "__main__":
    main()