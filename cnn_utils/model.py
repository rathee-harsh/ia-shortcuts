"""
Encoders, prediction heads and optimiser: loading/constructing the AE (or CT-FM)
encoder, PredictionHead / MultiTargetHead, EncoderWithHead, AdamW param groups.
"""
import os
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import AutoEncoder


def _require_ae(arch, where):
    if str(arch).lower() != "ae":
        raise ValueError(f"{where}: encoder architecture is {arch!r}, but expected 'ae'")


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

HEAD_NUM_CHANNELS = {"ia": 1, "vessel": 1, "axis": 3}

def n_recon_channels(args):
    """Decoder channels devoted to reconstruction: 1 for the CTA image (the
    default, and what every cfg object without an `input_source` means), or
    one per mask/vessel input channel for --input_source mask/vessel/
    mask_vessel (each input channel is reconstructed, as a logit)."""
    if getattr(args, "input_source", "image") == "image":
        return 1
    return int(getattr(args, "in_channels", 1))

def head_slices(args):
    """Output-channel slices of the decoder output, in the fixed order
    recon, ia, vessel, axis (only enabled heads present). Returns
    (dict name -> slice, total_out_channels)."""
    n_rec = n_recon_channels(args)
    slices, c = {"recon": slice(0, n_rec)}, n_rec
    for name in ("ia", "vessel", "axis"):
        if name in args.aux_heads:
            n = HEAD_NUM_CHANNELS[name]
            slices[name] = slice(c, c + n)
            c += n
    return slices, c

def apply_topk_sparsity(z, k, activity_accumulator=None):
    """Zero out everything except the top-k activations (by magnitude) in
    the FLATTENED latent, independently per sample. Keeps original signed
    values for the selected units (the decoder needs real values, not just
    a mask). Gradients flow normally through the selected units; unselected
    units get zero gradient for this step (standard hard-sparsity masking).

    activity_accumulator: optional 1D float tensor, length == the flattened
    per-sample latent size (total_latent_size). When given, this call adds
    (in place, no-grad) how many samples in THIS batch selected each flat
    position into their top-k. Accumulated across a whole epoch by the
    caller (run_epoch), a position that ends the epoch still at count 0 was
    never selected for any sample all epoch -- a "dead" unit, which
    received zero gradient the entire epoch and is a known failure mode of
    top-k sparse autoencoders (see --track_topk_activity). Purely a
    diagnostic side effect -- never affects the returned tensor or any
    gradient.
    """
    b = z.shape[0]
    flat = z.reshape(b, -1)
    k = min(k, flat.shape[1])
    _, topk_idx = flat.abs().topk(k, dim=1)
    mask = torch.zeros_like(flat)
    mask.scatter_(1, topk_idx, 1.0)
    if activity_accumulator is not None:
        with torch.no_grad():
            activity_accumulator += mask.sum(dim=0)
    return (flat * mask).reshape(z.shape)

def build_model(args):
    channels = tuple(int(c) for c in args.channels.split(","))
    # Decoder output channels: recon (+ IA + vessel + 3 axis, whichever heads
    # are enabled). Only the LAST decoder layer depends on this; the encoder
    # (and therefore anything you transfer downstream) is unaffected.
    _, n_out_channels = head_slices(args)

    # MONAI's AutoEncoder has no separate narrow-bottleneck / projection
    # layer: its "latent" is just the raw output of the last --channels stage
    # (e.g. 64 channels for the default 32,64,64).
    strides = tuple(int(s) for s in args.strides.split(","))
    if len(strides) != len(channels):
        raise ValueError(
            f"--strides must have one entry per --channels stage "
            f"({len(channels)} expected, got {len(strides)})"
        )
    # MONAI's AutoEncoder ends in convT(-> out_channels) + InstanceNorm +
    # PReLU + a residual unit, i.e. its very last stage runs at
    # `out_channels` width. That's harmless for a single CTA reconstruction
    # channel (the original setup, kept bit-for-bit when no aux heads are
    # requested), but with several head channels it would squeeze every head
    # through a tiny, instance-normalised few-channel feature map. So when
    # aux heads are on -- or when the reconstruction itself is a set of
    # mask/vessel logits (--input_source != image) -- the AutoEncoder decodes
    # to a full-width feature map (channels[0]) and a 1x1x1 conv 'heads'
    # layer, appended to model.decode, produces the final output channels.
    # (encode.* / intermediate.* parameter names are unaffected.)
    multi_head = n_out_channels > 1 or getattr(args, "input_source", "image") != "image"
    model = AutoEncoder(
        spatial_dims=3,
        in_channels=getattr(args, "in_channels", 1),
        out_channels=channels[0] if multi_head else 1,
        channels=channels,
        strides=strides,
        num_res_units=args.num_res_blocks,
    )
    if multi_head:
        model.decode.add_module("heads", nn.Conv3d(channels[0], n_out_channels, kernel_size=1))
    return model


class PretrainedEncoder(nn.Module):
    # Exposes the AE's encoder (encode + intermediate) as forward(x) -> latent, with optional top-k masking.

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
    class for the reasoning behind each pool_type).

    Separate prediction heads are used for each target in multi-target prediction. 
    Final output concatenated to (B, n_targets).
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
    """
    Instead of reading configuration from a pretrained AE's `config.json`, settings are taken from CLI arguments. 
    The decoder head is disabled because only the encoder is needed.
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
    """
    Builds the model architecture using the configuration returned by build_arch_cfg() or read from a pretrained checkpoint.
    Does not load the checkpoint weights or remove the decoder.
    """
    return build_model(cfg)


def free_decoder_if_unused(full_model, cfg):
    """
    Removes the unused decoder from the AE model to free memory, since only the encoder is used during fine-tuning. 
    This also removes any auxiliary decoder heads.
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