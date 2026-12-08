"""
Encoders, prediction heads and optimiser: loading/constructing the AE (or CT-FM)
encoder, PredictionHead / MultiTargetHead, EncoderWithHead, AdamW param groups.

Part of the ft_utils package used by finetune.py.
"""
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_ae import apply_topk_sparsity, build_model

VAE_REMOVED_MSG = (
    "the VAE (MONAI AutoencoderKL) encoder option has been removed -- train_ae.py now only "
    "trains the plain AutoEncoder ('ae'). A pretrained run or fine-tuning run whose "
    "config.json says model_type/encoder_arch 'vae' (or has no such field, which in the old "
    "train_ae.py meant the 'vae' default) can no longer be loaded here; re-pretrain with the "
    "current train_ae.py (--model_type ae) or use --model_type scratch."
)


def _require_ae(arch, where):
    if str(arch).lower() != "ae":
        raise ValueError(f"{where}: architecture is {arch!r}, but " + VAE_REMOVED_MSG)


# --------------------------------------------------------------------------
# Model: pretrained encoder + new prediction head# --------------------------------------------------------------------------
# Model: pretrained encoder + new prediction head
# --------------------------------------------------------------------------

class PretrainedEncoder(nn.Module):
    """Wraps the loaded AE and exposes just its encoder as a plain
    forward(x) -> spatial latent (B, C', D', H', W'): encode() followed by
    the (identity-width) intermediate stage -- deterministic.

    If the pretrained run used top-k sparsity, that SAME masking (via
    train_ae.apply_topk_sparsity, not a reimplementation) is reapplied here
    when reapply_topk_sparsity=True -- so fine-tuning (and later
    explainability analysis) operates on the actual sparse representation
    the encoder was optimized to produce, not the full latent including
    units that got inconsistent gradient signal during pretraining (since
    they were rarely selected into the top-k)."""

    def __init__(self, full_model, model_type="ae", sparsity="none", topk_k=None, reapply_topk_sparsity=True):
        super().__init__()
        _require_ae(model_type, "PretrainedEncoder")
        self.full_model = full_model
        self.model_type = model_type
        self.sparsity = sparsity
        self.topk_k = topk_k
        self.reapply_topk_sparsity = reapply_topk_sparsity

    def forward(self, x):
        # "ae" -- confirmed submodule names from MONAI source
        z = self.full_model.intermediate(self.full_model.encode(x))

        if self.sparsity == "topk" and self.reapply_topk_sparsity:
            z = apply_topk_sparsity(z, self.topk_k)

        # Stashed (not detached -- gradient must still flow) so run_epoch
        # can compute an L1 sparsity penalty on the actual latent used,
        # without changing this forward()'s return type (multiple call
        # sites depend on it returning just z). NOTE: this simple
        # instance-attribute pattern assumes single-process, non-
        # parallelized training (no nn.DataParallel) -- true throughout
        # this project so far, but worth knowing if that ever changes.
        self.last_latent = z

        return z


# HuggingFace Hub repo for CT-FM's encoder-only checkpoint. Single source
# of truth -- the OFFICIAL project-lighter release (not a third-party
# mirror), loaded via lighter_zoo's documented from_pretrained() path
# rather than guessing at raw state-dict key names.
CTFM_HF_REPO = "project-lighter/ct_fm_feature_extractor"


class CTFMEncoder(nn.Module):
    """Wraps CT-FM's SegResEncoder (loaded via lighter_zoo) to expose the
    SAME forward(x) -> spatial latent (B, C, D', H', W') interface as
    PretrainedEncoder, so it works with the existing pooling/head/training
    code completely unchanged.

    SegResEncoder.forward() returns a LIST of multi-scale feature maps (one
    per downsampling stage, shallow to deep) -- this uses [-1], the
    deepest/most-downsampled one, matching CT-FM's own documented
    feature-extraction usage (see project-lighter/ct_fm_feature_extractor's
    model card): `output = model(x)[-1]`, then pooled.

    No sparsity, no decoder to worry about (the feature-extractor
    checkpoint never had one in the first place -- cleaner than our own
    from-scratch case, which needed an explicit del to free it)."""

    def __init__(self, segres_encoder):
        super().__init__()
        self.segres_encoder = segres_encoder
        self.sparsity = "none"  # for run_epoch's uniform hasattr(...).sparsity check

    def forward(self, x):
        features = self.segres_encoder(x)
        return features[-1]


def _coverage(mask, size):
    """Fraction of each output cell covered by `mask` (B, 1, D, H, W): exact area averaging
    (adaptive average pooling), so a small region keeps a non-zero weight in every latent cell
    it overlaps, however coarse the latent grid."""
    return F.adaptive_avg_pool3d(mask, tuple(int(s) for s in size))


class PredictionHead(nn.Module):
    def __init__(self, in_channels, hidden_dim, out_dim, pool_type="avg", dropout=0.2,
                 head_type="mlp", n_mask_channels=1):
        super().__init__()
        self.pool_type = pool_type
        self.head_type = head_type
        self.n_mask_channels = n_mask_channels
        self.pool = nn.AdaptiveAvgPool3d(1)  # unused for masked_avg/dual, kept for state_dict consistency

        # masked_avg concatenates ONE masked-avg-pooled vector PER mask
        # channel (n_mask_channels, e.g. 2 for --mask_suffix _mask
        # _vessel) -- see _masked_avg_pool's docstring for why this isn't
        # unioned into one pooled vector instead. dual adds one more
        # (the global, unmasked average) on top of that.
        if pool_type == "masked_avg":
            mlp_in_channels = in_channels * n_mask_channels
        elif pool_type == "dual":
            mlp_in_channels = in_channels * (n_mask_channels + 1)
        else:
            mlp_in_channels = in_channels

        if head_type == "linear":
            # Pure linear readout -- no hidden layer, no nonlinearity, no
            # dropout. Two motivations: (1) interpretability -- weights
            # map directly and unambiguously to "how much does each
            # pooled channel contribute to the prediction", with no ReLU-
            # induced mixing/interaction to reason through, the cleanest
            # possible readout to pair with gradient-based attribution.
            # (2) a genuine performance comparison -- when the encoder is
            # fine-tuned end-to-end, it does most of the work of making
            # features linearly readable, so a hidden layer's marginal
            # benefit over a linear readout is an empirical question worth
            # actually testing, not assuming.
            self.mlp = nn.Sequential(
                nn.Flatten(),
                nn.Linear(mlp_in_channels, out_dim),
            )
        else:
            self.mlp = nn.Sequential(
                nn.Flatten(),
                nn.Linear(mlp_in_channels, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )

    def _masked_avg_pool(self, z, mask):
        """mask: (B, n_mask_channels, D, H, W). Returns ONE masked-avg-
        pooled vector PER mask channel, concatenated along the feature
        dim -- e.g. n_mask_channels=2 (--mask_suffix _mask _vessel) gives
        pooled-by-mask[0] concatenated with pooled-by-mask[1]. Kept
        SEPARATE rather than unioned into one combined mask, because
        unioning would lose exactly the distinction ('is this feature
        answering for the aneurysm region or the vessel region') that
        motivates supporting more than one mask suffix in the first
        place. n_mask_channels=1 (the default, --mask_suffix _mask only)
        reduces to exactly the original single-mask behavior.
        """
        pooled_per_mask = []
        for i in range(mask.shape[1]):
            mask_i = mask[:, i:i + 1]  # (B, 1, D, H, W)
            # Resize the mask (originally at input-patch resolution) down
            # to the latent's own spatial resolution as the FRACTION of each
            # latent cell covered by the mask (area averaging). BUG FIX: this
            # used F.interpolate(mode="trilinear"), which does not average --
            # it samples the mask at one point per latent cell. At a 4^3
            # latent (16-voxel = 8 mm cells) every aneurysm with a radius up
            # to ~5-6 mm fell between the sample points, the resized mask was
            # all zero and the "masked average" was 0 / 1e-6 = 0: no signal.
            mask_resized = _coverage(mask_i, z.shape[2:])
            weighted = z * mask_resized
            # Sum over spatial dims, normalize by total mask weight (per
            # sample) -- degrades exactly to plain average pooling when
            # this mask channel is all-ones (see DownstreamDataset's
            # per-channel fallback).
            numerator = weighted.flatten(2).sum(dim=2)
            denominator = mask_resized.flatten(2).sum(dim=2).clamp_min(1e-6)
            pooled_per_mask.append(numerator / denominator)
        pooled = torch.cat(pooled_per_mask, dim=1)  # (B, n_mask_channels * C)
        return pooled.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    def forward(self, z, mask=None):
        if self.pool_type == "masked_avg":
            pooled = self._masked_avg_pool(z, mask)
        elif self.pool_type == "dual":
            masked_pooled = self._masked_avg_pool(z, mask)
            global_pooled = F.adaptive_avg_pool3d(z, 1)
            pooled = torch.cat([masked_pooled, global_pooled], dim=1)
        else:
            pooled = self.pool(z)
        return self.mlp(pooled)


class MultiTargetHead(nn.Module):
    """Multi-target regression head for --target_columns: ONE pooling pass
    (identical avg/masked_avg/dual semantics to PredictionHead -- see that
    class for the reasoning behind each pool_type), then a SEPARATE small
    readout module per target, concatenated to (B, n_targets).

    Deliberately separate per-target readouts rather than one shared
    nn.Linear(pooled_dim, n_targets) multi-output layer:
      - head_type="linear": mathematically IDENTICAL either way -- each
        output row of a shared linear layer only ever receives gradient
        from its own target's loss term, so there is no actual difference.
        Kept as separate single-row Linear modules anyway, purely so both
        head_type branches share one code path (uniform indexing into
        self.heads regardless of head_type).
      - head_type="mlp": NOT identical, and this is the one that matters.
        A shared hidden layer would force every target's readout through
        the same fixed-width hidden representation, which (a) reintroduces
        a capacity-competition-under-a-fixed-budget dynamic one layer past
        where it's supposed to happen -- we already saw empirically (aux
        heads under top-k sparsity) that shared capacity under a hard
        constraint makes objectives compete rather than coexist, and there
        is no reason to add a second, unintended instance of that same
        effect in the tiny downstream head -- and (b) makes "this channel/
        unit corresponds to this target" attribution ambiguous, since any
        hidden unit could be doing work for several targets at once. This
        head does capacity-share at the ENCODER (that's the whole point of
        comparing targets under a shared sparse encoder), not again here.
        Separate per-target hidden layers cost head_hidden_dim*n_targets
        more parameters than one shared layer -- cheap relative to the
        encoder, and each target's readout stays independently
        interpretable.

    PredictionHead above is left completely untouched by this addition.
    """

    def __init__(self, in_channels, hidden_dim, n_targets, pool_type="avg", dropout=0.2,
                 head_type="mlp", n_mask_channels=1):
        super().__init__()
        self.pool_type = pool_type
        self.head_type = head_type
        self.n_mask_channels = n_mask_channels
        self.n_targets = n_targets
        self.pool = nn.AdaptiveAvgPool3d(1)  # unused for masked_avg/dual, kept for state_dict consistency

        if pool_type == "masked_avg":
            in_features = in_channels * n_mask_channels
        elif pool_type == "dual":
            in_features = in_channels * (n_mask_channels + 1)
        else:
            in_features = in_channels

        def _make_head():
            if head_type == "linear":
                return nn.Sequential(nn.Flatten(), nn.Linear(in_features, 1))
            return nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_features, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        self.heads = nn.ModuleList([_make_head() for _ in range(n_targets)])

    def _masked_avg_pool(self, z, mask):
        """Identical logic to PredictionHead._masked_avg_pool -- duplicated
        rather than shared, so PredictionHead stays untouched by this
        addition."""
        pooled_per_mask = []
        for i in range(mask.shape[1]):
            mask_i = mask[:, i:i + 1]
            mask_resized = _coverage(mask_i, z.shape[2:])         # see PredictionHead (bug fix)
            weighted = z * mask_resized
            numerator = weighted.flatten(2).sum(dim=2)
            denominator = mask_resized.flatten(2).sum(dim=2).clamp_min(1e-6)
            pooled_per_mask.append(numerator / denominator)
        pooled = torch.cat(pooled_per_mask, dim=1)
        return pooled.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    def forward(self, z, mask=None):
        if self.pool_type == "masked_avg":
            pooled = self._masked_avg_pool(z, mask)
        elif self.pool_type == "dual":
            masked_pooled = self._masked_avg_pool(z, mask)
            global_pooled = F.adaptive_avg_pool3d(z, 1)
            pooled = torch.cat([masked_pooled, global_pooled], dim=1)
        else:
            pooled = self.pool(z)
        outs = [head(pooled) for head in self.heads]  # each (B, 1)
        return torch.cat(outs, dim=1)  # (B, n_targets)


class EncoderWithHead(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x, mask=None):
        z = self.encoder(x)
        out = self.head(z, mask=mask)
        return out


def build_arch_cfg(args):
    """Builds a config object shaped exactly like train_ae.py's own saved
    config.json (same attribute names), sourced from CLI args' own
    encoder_arch/channels/etc rather than reading a pretrained run's
    config.json from disk. Used for BOTH purposes a pretrain_cfg normally
    serves: architecture (build_model reads cfg.model_type/channels/etc)
    and intensity normalization (normalize_volume reads
    cfg.normalize/norm_hu_min/norm_hu_max).

    Works uniformly for ALL --model_type values: for scratch, args'
    own encoder_arch/channels/etc came straight from the CLI. For
    pretrained, main() copies the SAME fields onto args (from the
    pretrained run's config.json) right after loading it and before this
    is ever called -- so by the time this runs, args always has everything
    it needs regardless of where the values originally came from. This is
    what makes a fine-tuning run's OWN config.json fully self-contained
    afterward, independent of whether --run_dir still exists later.

    aux_heads is always [] here (never read from CLI args) -- a scratch
    encoder built for downstream fine-tuning has no IA/vessel/axis decoder
    heads to train (build_model's head_slices() needs SOME value for this
    now that train_ae.py supports multi-task decoding; a plain 1-channel
    reconstruction decoder is all this ever needs, and it's discarded right
    after construction anyway -- see free_decoder_if_unused). Only
    --model_type pretrained bypasses this entirely: it loads the pretrained
    run's OWN raw config.json (whatever aux_heads it actually trained with),
    not this function.
    """
    _require_ae(getattr(args, "encoder_arch", "ae"), "build_arch_cfg")
    return SimpleNamespace(
        model_type="ae",
        channels=args.channels,
        num_res_blocks=args.num_res_blocks,
        strides=args.strides,
        aux_heads=[],
        sparsity=args.sparsity,
        sparsity_weight=args.sparsity_weight,
        topk_k=args.topk_k,
        normalize=args.normalize,
        norm_hu_min=args.norm_hu_min,
        norm_hu_max=args.norm_hu_max,
        in_channels=getattr(args, "in_channels", 1),
    )


def build_architecture(cfg):
    """Pure construction (via train_ae.build_model) -- no side effects, no
    checkpoint loading, no --run_dir dependency. Deliberately does NOT free
    the decoder here (see free_decoder_if_unused) -- the two callers need
    that applied at DIFFERENT points relative to their own checkpoint
    loading: finetune.py's --model_type pretrained branch loads a RAW
    train_ae.py checkpoint (decoder weights intact) and must free the
    decoder AFTER loading it, or the load itself would fail on missing
    decode.* keys the checkpoint actually has. evaluate.py loads an
    ALREADY-fine-tuned checkpoint that may have had ITS decoder freed
    BEFORE it was ever saved (if that run used 'ae') -- so evaluate.py
    must free its own decoder BEFORE attempting to load that checkpoint,
    to match key sets exactly. This split exists because getting that
    ordering wrong (or duplicating the logic in two places, which is what
    happened before this refactor) is exactly what caused the sparsity-
    reapplication bug and the decoder state_dict mismatch bug -- both from
    finetune.py and evaluate.py independently reimplementing the same
    architecture-construction logic and drifting out of sync.
    """
    return build_model(cfg)


def free_decoder_if_unused(full_model, cfg):
    """Frees full_model's decoder IN PLACE (AE only -- the VAE no longer exists; see
    build_architecture's docstring for why this is a separate step, not
    bundled into construction, and why callers must apply it at the right
    point relative to their own checkpoint loading).

    The decoder half is never called anywhere in EncoderWithHead's forward
    path -- gradients never reach it, so PyTorch's optimizer skips it
    entirely (params with grad=None are never updated or weight-decayed).
    It's purely dead memory. Safe to free (confirmed directly from MONAI
    source: self.encode/self.intermediate/self.decode are plain submodule
    attributes -- deleting self.decode doesn't touch encode/intermediate at
    all). This also removes the 1x1x1 'decode.heads' conv that train_ae.py
    appends for aux-head / mask-input runs.
    """
    _require_ae(getattr(cfg, "model_type", "ae"), "free_decoder_if_unused")
    if hasattr(full_model, "decode"):
        del full_model.decode
        print("Freed decoder parameters (never used in the encoder-only forward path)")


def load_encoder(args, cfg):
    """
    Build the AE architecture from cfg (either loaded from a pretrained
    run's config.json, or freshly built by build_arch_cfg from CLI args).

    pretrained:
        Load the checkpoint weights.

    scratch:
        Use whatever architecture --channels/--strides/etc specify,
        with PyTorch's random initialization -- no checkpoint, no
        dependency on any prior train_ae.py run at all.

    ctfm:
        Early-returns before any of the above -- CT-FM's architecture is
        fixed (not configurable via --channels/etc) and lives outside this
        codebase entirely (loaded via lighter_zoo from HuggingFace Hub),
        so none of build_model()/decoder-cleanup/sparsity logic below
        applies to it at all.
    """

    if args.model_type == "ctfm":
        try:
            from lighter_zoo import SegResEncoder
        except ImportError:
            raise ImportError(
                "--model_type ctfm needs the lighter_zoo package. Install with: "
                "pip install lighter_zoo --break-system-packages"
            )
        segres_encoder = SegResEncoder.from_pretrained(CTFM_HF_REPO)
        print(f"Loaded CT-FM pretrained encoder ({CTFM_HF_REPO}, 77.8M params) from "
              f"HuggingFace Hub. NOTE: this pipeline does not replicate CT-FM's own "
              f"documented SPL-reorientation preprocessing step, and the optimal input "
              f"patch size for this model isn't officially established -- see module "
              f"docstring.")
        return CTFMEncoder(segres_encoder), cfg

    _require_ae(getattr(cfg, "model_type", "ae"), f"--model_type {args.model_type}")
    full_model = build_architecture(cfg)

    if args.model_type == "pretrained":
        checkpoint_path = os.path.join(
            args.run_dir,
            args.checkpoint_name
        )

        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        full_model.load_state_dict(state_dict)

        print(
            f"Loaded pretrained weights from {checkpoint_path}"
        )

    elif args.model_type == "scratch":
        print(
            f"Using randomly initialized AE encoder (scratch baseline): "
            f"channels={cfg.channels}, in_channels={getattr(cfg, 'in_channels', 1)}, "
            f"sparsity={cfg.sparsity}"
            + (f" (topk_k={cfg.topk_k})" if cfg.sparsity == "topk" else "")
        )

    elif args.model_type == "finetuned":
        # Warm-start from a PREVIOUS finetune.py run's checkpoint -- an
        # EncoderWithHead state dict (keys like "encoder.full_model.encode.*"
        # and "head.mlp.*"), NOT a bare AE checkpoint. Only the
        # encoder's weights are reused; the old task's head is discarded
        # entirely (a fresh PredictionHead gets built for the new task in
        # main(), same as scratch/pretrained).
        checkpoint_path = os.path.join(args.run_dir, args.checkpoint_name)
        full_state_dict = torch.load(checkpoint_path, map_location="cpu")

        encoder_prefix = "encoder.full_model."
        encoder_state_dict = {
            k[len(encoder_prefix):]: v
            for k, v in full_state_dict.items()
            if k.startswith(encoder_prefix)
        }
        if len(encoder_state_dict) == 0:
            raise ValueError(
                f"No keys starting with '{encoder_prefix}' found in {checkpoint_path} -- is "
                f"this really a checkpoint from a previous finetune.py run with "
                f"--model_type pretrained/scratch/finetuned? (A raw train_ae.py checkpoint "
                f"should use --model_type pretrained instead, not finetuned.)"
            )

        missing, unexpected = full_model.load_state_dict(encoder_state_dict, strict=False)
        # "decode.*" keys will legitimately show up as missing if the
        # source run had its decoder freed (see the cleanup below, which
        # every finetuned/scratch/pretrained run applies for 'ae') --
        # expected and harmless, since decode is never used regardless.
        # Only warn about genuinely concerning missing encode/intermediate
        # keys, which would indicate an architecture mismatch.
        concerning_missing = [k for k in missing if not k.startswith("decode.")]
        if concerning_missing:
            print(f"[WARN] {len(concerning_missing)} encoder keys missing from warm-start "
                  f"checkpoint (architecture mismatch between source and target run?): "
                  f"{concerning_missing[:5]}")
        if unexpected:
            print(f"[WARN] {len(unexpected)} unexpected keys in warm-start checkpoint (ignored): "
                  f"{unexpected[:5]}")

        print(f"Warm-started encoder from previous fine-tuning run: {checkpoint_path} "
              f"(the old task's prediction head is discarded -- a fresh head is built for "
              f"the new task)")

    else:
        raise ValueError(
            f"load_encoder() does not support "
            f"model_type={args.model_type}"
        )

    # Correctly positioned AFTER any --model_type pretrained checkpoint
    # loading above (that checkpoint has decode.* keys, from a raw
    # train_ae.py run -- freeing the decoder before that load would break
    # it). See free_decoder_if_unused's docstring for why this ordering
    # matters and why evaluate.py needs the OPPOSITE order for its own
    # checkpoint loading.
    free_decoder_if_unused(full_model, cfg)

    # For pretrained/finetuned: read the sparsity settings the encoder was
    # ACTUALLY trained with -- never re-specified, same principle as
    # normalization (guessing would silently mismatch what the encoder was
    # optimized to produce). For scratch: this IS the freshly-specified
    # architecture, so there's no separate "already trained with it"
    # phase -- sparsity is simply always applied if configured
    # (reapply_topk_sparsity=True unconditionally, --reapply_topk_sparsity
    # only has meaning for pretrained/finetuned modes).
    sparsity = getattr(cfg, "sparsity", "none")
    topk_k = getattr(cfg, "topk_k", None)
    source_had_weights = args.model_type in ("pretrained", "finetuned")
    reapply = args.reapply_topk_sparsity if source_had_weights else True

    if sparsity == "topk" and source_had_weights:
        if reapply:
            print(f"Source run used top-k sparsity (topk_k={topk_k}) -- "
                  f"reapplying the SAME masking during fine-tuning.")
        else:
            print(f"Source run used top-k sparsity (topk_k={topk_k}), but "
                  f"--reapply_topk_sparsity is False -- using the FULL unmasked latent instead.")

    encoder = PretrainedEncoder(
        full_model,
        "ae",
        sparsity=sparsity,
        topk_k=topk_k,
        reapply_topk_sparsity=reapply,
    )

    return encoder, cfg


def infer_latent_channels(encoder, args, device):
    dummy = torch.zeros((1, getattr(args, "in_channels", 1), args.patch_size_vox,
                          args.patch_size_vox, args.patch_size_vox), device=device)
    with torch.no_grad():
        z = encoder(dummy)
    return z.shape[1], tuple(z.shape[2:])  # (C', (D',H',W'))


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def set_encoder_trainable(model, trainable):
    for p_ in model.encoder.parameters():
        p_.requires_grad = trainable


def resolve_weight_decays(args):
    """(head_wd, encoder_wd): per-part overrides, falling back to --weight_decay."""
    head_wd = args.weight_decay if getattr(args, "head_weight_decay", None) is None else args.head_weight_decay
    enc_wd = args.weight_decay if getattr(args, "encoder_weight_decay", None) is None else args.encoder_weight_decay
    return head_wd, enc_wd


def build_optimizer(model, args, encoder_trainable=True):
    head_wd, enc_wd = resolve_weight_decays(args)

    # ----------------------------------------------------------
    # AE pretrained, scratch, finetuned, or ctfm
    # ----------------------------------------------------------

    if encoder_trainable:

        # Scratch model is trained completely from scratch, so there
        # is no reason to use the tiny fine-tuning LR by default.
        if args.model_type == "scratch":
            encoder_lr = args.lr
        else:
            encoder_lr = args.encoder_lr

        param_groups = [
            {
                "params": model.head.parameters(),
                "lr": args.lr,
                "weight_decay": head_wd,
            },
            {
                "params": model.encoder.parameters(),
                "lr": encoder_lr,
                "weight_decay": enc_wd,
            },
        ]

    else:

        param_groups = [
            {
                "params": model.head.parameters(),
                "lr": args.lr,
                "weight_decay": head_wd,
            }
        ]

    return torch.optim.AdamW(
        param_groups,
        weight_decay=args.weight_decay
    )


def count_batchnorm_layers(module):
    return sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in module.modules())


def encoder_is_frozen(model):
    enc = getattr(model, "encoder", None)
    return enc is not None and not any(p_.requires_grad for p_ in enc.parameters())