#!/usr/bin/env python
"""
CPU inspection for REPRO_CHECKLIST.md, "Instructions for the agent", step 3.

Helper only: training never imports this file. It builds the model and the
optimizer exactly as `Trainer.__init__` does (`src/hyper3_clip/training/trainer.py:116-133`),
on the CPU, and prints:

  - every optimizer parameter group with its weight decay and parameter names (3.2-3.4);
  - every learnable scalar, raw and as the forward pass uses it (2.5);
  - the LR at optimizer steps 1, 2, 4000, 4001, 250000, 500000 (3.5), obtained by
    stepping the scheduler exactly as `Trainer.train_step` does (`trainer.py:184`):
    before optimizer step k (1-based) the loop calls `scheduler.step(k - 1)`;
  - supporting facts for 2.2 / 2.3 / 2.6: text activation, projection biases,
    empirical init stds of the text tower and projections, library versions.

Usage (repo root, conda env hvlm):

    python inspect_conformance.py --config configs/paper/hyper3_clip_vitb_500k.yaml \
        [--override model.vision_backbone=vit_small_mocov3_patch16_224]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from hyper3_clip.models.hyper3_clip import Hyper3CLIP  # noqa: E402
from hyper3_clip.training.config import load_run_config  # noqa: E402
from hyper3_clip.training.optim import CosineWithWarmup, build_optimizer  # noqa: E402

LR_STEPS = (1, 2, 4000, 4001, 250_000, 500_000)
MERU_REFERENCE = {1: 0.0, 2: 1.25e-7, 4000: 4.99875e-4, 4001: 5.0e-4, 250_000: 2.5317e-4, 500_000: 5.0e-15}


def inspect(config_path: str, overrides: list[str]) -> None:
    config = load_run_config(config_path, overrides)
    device = torch.device("cpu")
    torch.manual_seed(config.seed)
    model = Hyper3CLIP(config.model_config()).to(device)  # trainer.py:116
    optimizer = build_optimizer(  # trainer.py:120-127
        model,
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
        betas=config.training.betas,
        eps=config.optimizer.eps,
        no_decay_params=config.optimizer.no_decay_params,
        decay_gains_biases=config.optimizer.decay_gains_biases,  # fix F9, as trainer.py passes it
    )
    scheduler = CosineWithWarmup(  # trainer.py:128-133
        optimizer,
        warmup_steps=config.training.warmup_steps,
        total_steps=config.training.cosine_horizon,
        base_lr=config.training.lr,
    )

    print("== versions")
    import timm
    import transformers

    print(f"python {sys.version.split()[0]}  torch {torch.__version__}  timm {timm.__version__}  "
          f"transformers {transformers.__version__}")
    print(f"config {config_path}  overrides {overrides}")
    print(f"vision_backbone {config.model_config().vision_backbone}  seed {config.seed}")

    print("\n== optimizer (3.1)")
    defaults = optimizer.defaults
    print(f"{type(optimizer).__name__} lr={defaults['lr']} betas={defaults['betas']} eps={defaults['eps']}")

    print("\n== parameter groups (3.2-3.4)")
    names = {id(p): n for n, p in model.named_parameters()}
    grouped = set()
    for index, group in enumerate(optimizer.param_groups):
        params = group["params"]
        grouped.update(id(p) for p in params)
        numel = sum(p.numel() for p in params)
        print(f"-- group {index}: weight_decay={group['weight_decay']}  tensors={len(params)}  numel={numel}")
        for p in params:
            print(f"   {names[id(p)]}  {tuple(p.shape)}")
    frozen = [n for n, p in model.named_parameters() if id(p) not in grouped]
    print(f"-- not in any group (frozen): {frozen}")

    print("\n== learnable scalars (2.5): raw parameter -> value used by the forward")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 0:
                print(f"   {name}: raw={param.item():.6g}  exp={param.exp().item():.6g}  "
                      f"requires_grad={param.requires_grad}")
        print(f"   effective curvature kappa = {model.curvature.item():.6g} "
              f"(clamp [{model.curv_min}, {model.curv_max}])")
        print(f"   logit-scale clamp (log) <= {4.6052} -> exp {torch.tensor(4.6052).exp().item():.6g}; "
              "alphas clamped to log <= 0 (value <= 1)")

    print("\n== LR per optimizer step (3.5), stepped as trainer.py:184")
    for k in LR_STEPS:
        scheduler.step(k - 1)
        lrs = {g["lr"] for g in optimizer.param_groups}
        lr = optimizer.param_groups[0]["lr"]
        same = "all groups equal" if len(lrs) == 1 else f"GROUPS DIFFER {sorted(lrs)}"
        print(f"   step {k:>6}: lr={lr:.6g}   (MERU reference {MERU_REFERENCE[k]:.6g})  {same}")

    print("\n== text encoder (2.2, 2.6)")
    text_cfg = model.text_encoder.backbone.config
    for key in ("hidden_act", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "max_position_embeddings", "vocab_size", "layer_norm_eps", "attention_dropout", "dropout"):
        print(f"   {key} = {getattr(text_cfg, key, None)}")
    width, layers = text_cfg.hidden_size, text_cfg.num_hidden_layers
    print(f"   target stds: tok 0.02, pos 0.01, attn in {width ** -0.5:.4f}, "
          f"attn out / mlp out {(2 * width * layers) ** -0.5:.4f}, mlp in {(2 * width) ** -0.5:.4f}")
    inter = text_cfg.intermediate_size
    print(f"   target bias (meru_init, nn.Linear default U(+-1/sqrt(fan_in)), std = bound/sqrt(3)): "
          f"attn 0, mlp fc1 {width ** -0.5 / 3 ** 0.5:.4f} (|b| <= {width ** -0.5:.4f}), "
          f"mlp fc2 {inter ** -0.5 / 3 ** 0.5:.4f} (|b| <= {inter ** -0.5:.4f})")
    with torch.no_grad():
        for name, param in model.text_encoder.named_parameters():
            if "embedding" in name or ".layers.0." in name:
                if param.ndim >= 2:
                    print(f"   std {param.float().std().item():.4f}  {name}")
                elif name.endswith(".bias") and "layer_norm" not in name:
                    print(f"   std {param.float().std().item():.4f}  max|b| {param.abs().max().item():.4f}  {name}")

    print("\n== projections (2.3, 2.6)")
    with torch.no_grad():
        for name in ("image_proj", "text_proj"):
            layer = getattr(model, name)
            target = layer.in_features ** -0.5
            print(f"   {name}: {layer.in_features}->{layer.out_features}  bias={layer.bias is not None}  "
                  f"weight std {layer.weight.std().item():.4f} (target {target:.4f})")

    print("\n== vision encoder (2.1)")
    backbone = model.vision_encoder.backbone
    print(f"   {type(backbone).__name__} embed_dim={backbone.embed_dim} depth={len(backbone.blocks)} "
          f"heads={backbone.blocks[0].attn.num_heads} global_pool={backbone.global_pool}")
    print(f"   norm={type(backbone.norm).__name__} eps={getattr(backbone.norm, 'eps', None)}  "
          f"pos_embed.requires_grad={backbone.pos_embed.requires_grad}")
    drops = {n: m.p for n, m in backbone.named_modules() if isinstance(m, torch.nn.Dropout) and m.p > 0}
    paths = {n: getattr(m, "drop_prob", 0.0) for n, m in backbone.named_modules() if getattr(m, "drop_prob", 0.0)}
    print(f"   non-zero dropout: {drops or 'none'}  non-zero drop path: {paths or 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="configs/paper/hyper3_clip_vitb_500k.yaml")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    inspect(str(REPO / args.config), args.override)  # pipe through `tee` to keep a copy
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
