"""
LR range test ("LR finder") for train_ae.py.

Implements the classic exponential learning-rate sweep (Leslie Smith,
"Cyclical Learning Rates for Training Neural Networks"; popularized by
fastai's lr_find): start at a tiny LR, multiply it every step up to a large
LR over --num_iter steps, record the (EMA-smoothed) training loss at each
step, then plot loss vs. log10(LR). The useful LR region is where the
smoothed loss is falling fastest, well before the point where it blows up.

This script deliberately imports build_model / build_dataloaders /
forward_and_loss / head_slices / set_seed / parse_args straight out of
train_ae.py instead of reimplementing any of that -- it runs the *exact*
model, data pipeline and loss composition your real training run will use,
just with a throwaway optimizer and a few hundred batches. See
split_records_cv's docstring in finetune.py for why this codebase avoids
having the same logic living in two places.

Usage: give it every flag you'd give train_ae.py (patch_dir, aux_heads,
norm_hu_min/max, etc.) plus a handful of --lrfind_* flags. It does NOT
train a real model or write checkpoints -- model weights are thrown away
when the script exits.

Example:
    python lr_finder_ae.py \\
        --patch_dir "$DATA_DIR" --val_prefix Ts \\
        --aux_heads ia vessel --vessel_suffix _vesselness \\
        --structure_weight 0.1 --strides 2,2,2 \\
        --norm_hu_min 0 --norm_hu_max 600 \\
        --batch_size 16 --num_workers 4 \\
        --lrfind_min 1e-7 --lrfind_max 1.0 --lrfind_iters 200 \\
        --lrfind_out lr_find_ae.png

Then look at lr_find_ae.png (and the printed suggestion) and pick your
--lr for the real train_ae.py run: a rate a few x to 10x below where the
plotted loss bottoms out, never at the minimum itself (that point is
already unstable -- it's usually mid-blowup by the next step).
"""
import sys
import copy
import argparse

import numpy as np
import torch

import train_ae as ae


def parse_lrfind_args(argv):
    """Split argv into (lrfind-specific args, remaining train_ae.py args).

    Mirrors the trick used later in lr_finder_finetune.py: this script's own
    flags are pulled out first with parse_known_args, and everything left
    over is handed to train_ae.parse_args() unchanged, so this script always
    accepts the same data/model/loss flags train_ae.py does without having
    to duplicate that (large) argparse block.
    """
    # allow_abbrev=False: without it, argparse's prefix-matching treats
    # e.g. "--lr" (a train_ae.py flag) as an ambiguous abbreviation of
    # --lrfind_min/--lrfind_max/etc registered on THIS parser, and errors
    # out before train_ae.py's own parser ever sees --lr at all.
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--lrfind_min", type=float, default=1e-7,
                    help="Starting (smallest) LR of the sweep.")
    p.add_argument("--lrfind_max", type=float, default=1.0,
                    help="Ending (largest) LR of the sweep, if training doesn't diverge first.")
    p.add_argument("--lrfind_iters", type=int, default=200,
                    help="Number of training steps in the sweep. 100-300 is typical.")
    p.add_argument("--lrfind_smooth", type=float, default=0.05,
                    help="EMA smoothing factor for the loss curve (new_avg = smooth*loss + (1-smooth)*old_avg). "
                         "Smaller = smoother.")
    p.add_argument("--lrfind_diverge_factor", type=float, default=4.0,
                    help="Stop early once the smoothed loss exceeds this factor times its running minimum.")
    p.add_argument("--lrfind_out", type=str, default="lr_find_ae.png",
                    help="Where to save the loss-vs-LR plot.")
    p.add_argument("--lrfind_csv", type=str, default=None,
                    help="Optional path to also dump the raw (lr, loss, smoothed_loss) curve as CSV.")
    lrfind_args, remaining = p.parse_known_args(argv)
    return lrfind_args, remaining


def suggest_lr(lrs, smoothed_losses, skip_start=10, skip_end=5):
    """Pick the LR at the point of steepest descent on the smoothed loss curve.

    This is the same heuristic fastai's lr_find uses: look at d(loss)/d(log LR)
    and take the LR where that gradient is most negative (loss falling
    fastest), which sits comfortably before the eventual blow-up. The caller
    should still treat this as a starting point, not gospel -- a rate a bit
    below this suggestion is the usual final choice.

    skip_start/skip_end drop points from each end before searching: the
    very first points are dominated by EMA warmup noise (the smoothed loss
    hasn't stabilized yet) and the very last points are usually mid-blowup,
    right before or at the divergence stop -- neither region reflects a
    real "this LR trains well" signal, so including them can make the
    argmin land on a boundary artifact instead of the actual elbow.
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

    # train_ae.parse_args() reads sys.argv itself, so point it at the
    # leftover flags instead of re-plumbing every argument by hand.
    sys.argv = [sys.argv[0]] + remaining
    args = ae.parse_args()
    ae.set_seed(args.seed)

    print(f"[lr_finder_ae] sweeping LR from {lrfind_args.lrfind_min:.2e} to "
          f"{lrfind_args.lrfind_max:.2e} over {lrfind_args.lrfind_iters} iterations")

    train_loader, _ = ae.build_dataloaders(args)
    model = ae.build_model(args).to(args.device)

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp_dtype]
    autocast_enabled = amp_dtype is not None and args.device.startswith("cuda")

    ssim_loss_fn = None
    if args.structure_weight > 0.0:
        ssim_loss_fn = ae.SSIMLoss(spatial_dims=3, data_range=args.ssim_data_range)

    slices, _ = ae.head_slices(args)

    # Fresh throwaway optimizer -- momentum state from a real run would bias
    # the sweep, and nothing here is meant to be kept.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lrfind_args.lrfind_min,
                                   weight_decay=args.weight_decay)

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
    model.train()

    lr = lrfind_args.lrfind_min
    for it in range(n_iter):
        for g in optimizer.param_groups:
            g["lr"] = lr

        batch = next(data_iter)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=autocast_enabled):
            total_loss, _ = ae.forward_and_loss(
                model, batch, args, ssim_loss_fn,
                kl_weight_current=args.kl_weight, slices=slices,
            )

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()

        loss_val = float(total_loss.item())
        beta = lrfind_args.lrfind_smooth
        avg_loss = beta * loss_val + (1 - beta) * avg_loss
        # Bias-correct the EMA the way Adam does (avg_loss is initialized to
        # 0, so without this the first few smoothed values would be pulled
        # toward 0 regardless of the actual loss).
        smoothed = avg_loss / (1 - (1 - beta) ** (it + 1))

        lrs.append(lr)
        raw_losses.append(loss_val)
        smoothed_losses.append(smoothed)

        if not np.isfinite(smoothed):
            print(f"[lr_finder_ae] stopping at iter {it} (lr={lr:.2e}): loss is non-finite.")
            break

        best_smoothed = min(best_smoothed, smoothed)
        if it > 10 and smoothed > lrfind_args.lrfind_diverge_factor * best_smoothed:
            print(f"[lr_finder_ae] stopping at iter {it} (lr={lr:.2e}): "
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
        print(f"[lr_finder_ae] raw curve saved to {lrfind_args.lrfind_csv}")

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
        ax.set_xlabel("learning rate")
        ax.set_ylabel("training loss (total_loss)")
        ax.set_title("LR range test -- train_ae.py")
        # The final iterations right before/at the divergence stop are
        # often a near-vertical blowup (loss can jump by orders of
        # magnitude in one step). Left on a linear axis that swamps the
        # y-range and flattens the actually-useful part of the curve into
        # an unreadable line along the bottom, so clip the view to the
        # pre-blowup range -- the full data is still in the CSV/raw curve
        # for anyone who wants to see the blowup itself.
        stable = np.asarray(smoothed_losses[: max(len(smoothed_losses) - 3, 1)])
        if len(stable) > 0 and np.all(np.isfinite(stable)):
            lo, hi = float(np.min(stable)), float(np.max(stable))
            pad = 0.1 * max(hi - lo, abs(hi) * 0.1, 1e-8)
            ax.set_ylim(lo - pad, hi + pad)
        ax.legend()
        fig.tight_layout()
        fig.savefig(lrfind_args.lrfind_out, dpi=150)
        print(f"[lr_finder_ae] plot saved to {lrfind_args.lrfind_out}")
    except ImportError:
        print("[lr_finder_ae] matplotlib not available -- skipping plot, use --lrfind_csv "
              "to get the raw curve instead.")

    if suggested is not None:
        print(f"\n[lr_finder_ae] suggested LR (steepest descent point): {suggested:.2e}")
        print(f"[lr_finder_ae] a reasonable --lr to actually train with is a few x to 10x "
              f"below that, e.g. {suggested / 5:.2e} to {suggested / 10:.2e} -- "
              f"look at the plot before committing, this is a starting point, not a verdict.")
    else:
        print("\n[lr_finder_ae] could not compute a suggestion (too few valid iterations "
              "before divergence/non-finite loss) -- inspect the plot/CSV manually.")


if __name__ == "__main__":
    main()