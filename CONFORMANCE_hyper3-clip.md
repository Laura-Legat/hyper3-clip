# CONFORMANCE: hyper3-clip vs REPRO_CHECKLIST.md

First pass (audit only; no training code changed). Audited commit `0ccdb0e` (clean work tree).
The only files added are this report, `conformance_adapter.py` and `inspect_conformance.py` (helpers; training never imports them).

**Second pass (2026-12-12): F1–F16 applied.** The fixes live in the fork `github.com/Laura-Legat/hyper3-clip`, cloned next to busemann-clip (`../../hyper3-clip` from `baselines/`): training-code fixes in `f54a75b`, this report's copy in `0020272`, inspection-script fix in `46401e9`. This folder (`baselines/hyper3-clip`) stays the unfixed audited copy at `0ccdb0e`; do not run it. In the table below, the description column is the first-pass state; the status column gives the fix and its new file:line in the fork. Fix locations: see "Second pass" after the fix plan.

- Method: hyper3-clip. Configs: ViT-B = `configs/paper/hyper3_clip_vitb_500k.yaml`, ViT-S = `configs/paper/hyper3_clip_vits_500k.yaml` (added by F16; the ViT-S arch is registered by F5). At `0ccdb0e` neither existed.
- Entry point: `scripts/train.py` → `training/config.py:load_run_config` → `training/trainer.py:run_training`. Configs have no inheritance. They are flat YAML with dataclass defaults (`training/config.py`), and `--override key.path=value` is parsed as YAML.
- File paths below are relative to `src/hyper3_clip/` unless they start with `configs/` or `scripts/`.
- **Verified on the GPU server (2026-12-08).** `hvlm` env (python 3.14.10, torch 2.14.1+cu130, timm 1.0.31, transformers 5.23.0, as pinned) on an NVIDIA H100 80GB (CC 9.0). Step-3 CPU inspection with `inspect_conformance.py` → `busemann-clip/baselines/checks/hyper3-clip/inspect_vitb.txt`; it confirms every value in the table that was first derived from the code (parameter groups, scalar inits, the six LR values, `hidden_act = quick_gelu`, text init stds 0.0200 / 0.0200 / 0.0090 q,k,v / 0.0442 out / 0.0313 fc1 / 0.0090 fc2, projection bias and std 0.0208 / 0.0255, ViT-B 768/12/12 with LayerNorm eps 1e-5, frozen pos_embed, no dropout or drop path). Group 0 (wd 0.2): 131 tensors, 156,736,768 params. Group 1 (wd 0): 236 tensors, 213,254 params, i.e. all 6 scalars plus every bias and norm gain. The ViT-B bf16 dtype check passes (see 6.5).
- **Re-verified on the fixed fork (2026-12-12),** same env and GPU type: ViT-S and ViT-B bf16 dtype checks PASS (`busemann-clip/baselines/checks/hyper3-clip/hyper3-clip_{vits,vitb}_bf16_post_fixes.{json,log}`), and the ViT-S CPU inspection with the protocol overrides (`busemann-clip/baselines/checks/hyper3-clip/inspect_vits_fixed.txt`) shows F5–F9 as intended. Details and the comparison with the first pass: "Second pass" below.
- The repo itself states that it **cannot reproduce the paper** (`docs/method.md`, "Restoring these terms is necessary but not sufficient": a 3000-step H100 run on GRIT keeps `contrastive_global` at ln(B)). See Q1.

## Conformance table (§1–§5, 6.1)

| item | target | what the repo does (file:line) | OK / DIFFERS / UNCLEAR | smallest fix |
|---|---|---|---|---|
| 1.1 data | all 2,000 shards (`<GRIT_ROOT>` = local GRIT shard directory, set at launch, never in the repo) `<GRIT_ROOT>/coyo_*/*.tar`, no own preprocessing | `data.tarfiles` is a placeholder `/path/to/grit-processed/shard-{000000..000999}.tar` (`configs/paper/hyper3_clip_vitb_500k.yaml:69-70`). Patterns are expanded with `glob.glob` and sorted (`data/grit.py:138-143`). Brace ranges are **not** expanded, and a pattern without a match is kept silently as a literal path (`grit.py:142`). Loader reads `child.jpg`, `child.txt`, `numparents.txt`, `parentNNN.jpg/.txt` (`grit.py:102-113`). Parts per image per step: all parts, capped at `max_parts: 5`; above 5, a random subset is drawn and put back in ascending order (`grit.py:115-121`). Queries: ≤ 6 per image, built from the caption and part texts by `data/query_hierarchy.py` in the collator (`data/collate.py:104-149`). No offline preprocessing or filtering in the training path (`scripts/scan_grit_parts.py` and `build_multilabel_manifest.py` are eval/stats tools only). | FIXED at launch (F1): `data.tarfiles` override with the 2000-shard glob | F1 |
| 1.2 augmentation | RRC(224, scale (0.5,1), bicubic) → ToTensor, independently for image and each crop; no jitter/gray/flip [confirm] | Only preset `tight_crop_color_jitter_gray`: `RandomResizedCrop(224, scale=(0.8,1.0), bicubic)`, then `ColorJitter(0.4,0.4,0.4,0.1)` with p=0.8, `RandomGrayscale(0.2)`, `ToTensor`, `Normalize` (`data/transforms.py:66-79`). Any other preset raises (`transforms.py:62-63`). Drawn independently per image and per crop (`grit.py:108-110`). No flip. | FIXED (F2): preset `rrc_0.5` (`data/transforms.py:38,67-81`), override `data.train_transform=rrc_0.5` | F2 |
| 1.3 normalisation | ImageNet mean/std, exactly once | `Normalize(IMAGENET_MEAN, IMAGENET_STD)` in the transform (`transforms.py:27-28,78`, `data.image_normalization: imagenet`). The model does not normalise (`models/hyper3_clip.py:303`). | OK | – |
| 1.4 shuffle buffer | 4000, initial 4000 | `wds.shuffle(4000, initial=4000, rng=shuffle_rng)` (`grit.py:95`, `shuffle_buffer: 4000`) | OK | – |
| 1.5 tokenizer | CLIP BPE 49408, `ftfy.fix_text`, HTML unescape, whitespace collapse, lower case, 77 incl. SOT/EOT, truncation keeps first tokens and ends with EOT | Hugging Face `AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")` (`models/encoders.py:105`). Same BPE vocab (49408). Its normalizer does NFC, whitespace collapse and lower case. It runs **no `ftfy.fix_text` and no HTML unescape** (transformers 5 tokenizers backend; expected, not verified because the env is missing). Called with `padding=True, truncation=True, max_length=77` (`collate.py:75,79-81,141`): SOT + first 75 BPE tokens + EOT = 77, so truncation is equivalent to the target. Padding is to the longest sequence in the batch with the EOT id as pad. Because of the causal mask this does not change EOT outputs. | FIXED (F3): `_clean_text` = ftfy + 2× HTML unescape on caption and part texts (`data/grit.py:35,110,112,151-161`), always on; `ftfy` added to `pyproject.toml` | F3 |
| 1.6 data order | shards split by rank and worker, `num_workers=4`, GPUs×4 divides 2000 [confirm]; report seeds | Split by rank `tarfiles[rank::world]` (`grit.py:74`), then by worker `wds.split_by_worker` (`grit.py:93`). `num_workers: 8` (`configs/...vitb_500k.yaml:74`). Shard order: `SimpleShardList(seed=seed)` with the same seed on every rank after the rank split (`grit.py:92`). Shuffle buffer RNG `seed + 1_000_003·rank + worker` (`grit.py:88-89`). Part-subset RNG `seed + 31_415_926 + 1_000_003·rank + worker` (`grit.py:90`). Each pass deep-copies the pipeline (`grit.py:99`), so the sample order **repeats exactly on every pass** (as in the MERU family, not a DIFFERS). Part-subset draws differ between passes. | FIXED at launch (F4): `data.num_workers=4` | F4 |
| 2.1 image encoder | timm arch from grid, `global_pool="token"`, fixed MoCo-v3 2D sin-cos pos (`requires_grad=False`), `nn.LayerNorm` eps 1e-5, `pretrained=False`, dropout / attn-drop / drop-path 0; `vit_small_mocov3_patch16_224` registered (384, 12, 12) | `timm.create_model(name, pretrained=False, num_classes=0, global_pool="token", norm_layer=nn.LayerNorm)` (`encoders.py:59-66`), so LayerNorm eps is 1e-5. timm defaults give dropout 0, attention dropout 0, drop path 0. The sin-cos code is identical to MoCo-v3's `build_2d_sincos_position_embedding` (same meshgrid and w/h order, zero CLS position), frozen (`encoders.py:138-177`). ViT-B `vit_base_patch16_224` is OK. **`vit_small_mocov3_patch16_224` is not registered anywhere in the repo** (not a timm built-in), so ViT-S cannot be built. | FIXED (F5): `vit_small_mocov3_patch16_224` registered (`models/encoders.py:34-48`), hycoclip's definition; inspection: 384 wide, 12 heads, depth 12 | F5 |
| 2.2 text encoder | pre-LN, 12 L, width 512, 8 heads, MLP 2048, exact GELU, causal mask, EOT pooling, learned pos-emb, ctx 77, final LN | HF `CLIPTextModel(CLIPTextConfig.from_pretrained("openai/clip-vit-base-patch32"))` (`encoders.py:106`): pre-LN, 12×512, 8 heads, MLP 2048, learned positions (77), causal mask plus padding mask, `final_layer_norm`, pooled at the EOT position (`encoders.py:111-113`). That config has `hidden_act: "quick_gelu"`, so it uses **QuickGELU**. | FIXED (F6): `model.text_hidden_act` (`models/hyper3_clip.py:104,184`, `models/encoders.py:117,124-125`), override `gelu`; inspection: `hidden_act = gelu` | F6 |
| 2.3 projections | to 512, no bias | `nn.Linear(d_v, 512)` and `nn.Linear(512, 512)` **with bias** (`hyper3_clip.py:180-181`) | FIXED (F7): `model.proj_bias` (`hyper3_clip.py:105,187-188`), override `false`; inspection: `bias=False` for both | F7 |
| 2.4 no pretrained weights | none anywhere | timm `pretrained=False` (`encoders.py:60`). HF loads only tokenizer and config (`encoders.py:105-106`), no weights. `Hyper3CLIP.from_pretrained` and `models/checkpoints.py` are eval-only. The trainer loads only its own resume checkpoints (`training/checkpoint.py:97-122`). Note: `$RESUME_FROM_CHECKPOINT` takes priority (`checkpoint.py` `resolve_resume_path`); it must be unset for fresh runs. | OK | – |
| 2.5 shared scalars | logit scale 1/0.07, ≤100; alphas 512^-0.5, ≤1; curvature 1.0 learnable, [0.1,10] | `global_logit_scale = log(1/0.07)` (`hyper3_clip.py:196`), clamped in place to ≤ log(100) (`:65,388`), and `exp().clamp(max=100)` again (`models/contrastive.py:88`). `visual_alpha` / `textual_alpha = log(512^-0.5)`, clamped in place to ≤ 0, i.e. ≤ 1 (`:200-201,391-392`). `log_curv = log(1.0)`, learnable (`:202`). Effective `kappa = exp(log_curv).clamp(0.1, 10)` (`:203-212`). Unlike MERU, the clamp is on the value, not in place on the parameter. Extra scalars `local_logit_scale` and `global_local_logit_scale` → §7. | OK | – |
| 2.6 init [confirm] | timm ViT default; text CLIP-style (tok 0.02, pos 0.01, attn in W^-0.5, attn out & MLP out (2WL)^-0.5, MLP in (2W)^-0.5); projections N(0, width^-0.5) | ViT: timm default, then pos-emb overwritten by sin-cos: OK. Text: HF `CLIPPreTrainedModel._init_weights` with factor 1: token 0.02 ✓; **position 0.02** (target 0.01); **q/k/v std W^-0.5·(2L)^-0.5 ≈ 0.0090** (target W^-0.5 ≈ 0.0442); **attn out std W^-0.5 ≈ 0.0442** (target (2WL)^-0.5 ≈ 0.0090); MLP fc1 (2W)^-0.5 ✓; MLP fc2 W^-0.5·(2L)^-0.5 = (2WL)^-0.5 ✓; LN 1/0, biases 0. (From transformers' CLIP code; not checked against 5.23.0 because the env is missing.) Projections: PyTorch default `nn.Linear` (Kaiming-uniform, std 1/√(3·fan_in)) plus a uniform bias. Query pooling: PyTorch defaults (§7). | FIXED (F8): `model.meru_init` (`hyper3_clip.py:106,189-190,217-253`), override `true`. Also sets the text MLP biases to `nn.Linear`'s default U(±1/√fan_in) as in hycoclip (HF zeroes them; added 2026-12-10). Inspection: tok 0.0200, pos 0.0101, q/k/v 0.0442, attn out 0.0090, fc1 0.0312, fc2 0.0090, attn biases 0, fc1 bias std 0.0250 (max 0.0441), fc2 bias std 0.0129 (max 0.0221), projections 0.0510 / 0.0442 | F8 |
| 3.1 AdamW | lr 5e-4, betas (0.9,0.98), eps 1e-8, wd 0.2, one LR | `AdamW(lr=5e-4, betas=(0.9,0.98), eps=1e-8)`, decay group 0.2 (`training/optim.py:64-72`). The scheduler sets the same LR on every group (`optim.py:97-102`). | OK | – |
| 3.2 wd 0 on scalars | every learnable scalar, exclude list matches | Every 0-dim parameter has `ndim < 2`, so it goes to the no-decay group (`optim.py:46`). The leaf-name list (`configs/...:56-62`, `training/config.py:47`) also matches `global_logit_scale`, `local_logit_scale`, `global_local_logit_scale`, `visual_alpha`, `textual_alpha`, `log_curv`. | OK | – |
| 3.3 gains / biases [confirm] | wd 0.2 (effective) | Effective **0.0** for every parameter with `ndim < 2`, leaf `bias`, or `norm` in its name (`optim.py:46`): all LayerNorm gains/biases, all linear/attention/patch-embed biases, MHA `in_proj_bias`. | FIXED (F9): `optimizer.decay_gains_biases` (`training/optim.py:51-55`, `training/config.py:125`, `trainer.py:128`), override `true`. Inspection (ViT-S): wd 0.2 on 359 tensors incl. all 229 biases/norm gains; wd 0 only on the 6 scalars | F9 |
| 3.4 everything else | wd 0.2 | ViT `cls_token` (3-D) ✓, patch-embed weight ✓, HF `token_embedding.weight` and `position_embedding.weight` ✓, all weight matrices including query pooling ✓ → 0.2. The frozen `pos_embed` is in no group (`optim.py:42-43`). | OK | – |
| 3.5 LR schedule | warmup 0→5e-4 over 4000, cosine to 0 at 500k; one step per optimizer step incl. skipped | `lr_at(i) = 5e-4·(i+1)/4000` for i < 4000, else cosine over `[4000, 500000)` (`optim.py:90-95`). Set before each forward with `i = completed steps` (`trainer.py:184`), so every optimizer step advances it, including GradScaler-skipped steps. LR at optimizer step k (1-based): **k=1: 1.25e-7, k=2: 2.5e-7, k=4000: 5.0e-4, k=4001: 5.0e-4, k=250000: 2.53168e-4, k=500000: 5.01471e-15** (MERU reference: 0, 1.25e-7, 4.99875e-4, 5.0e-4, 2.5317e-4, 5.0e-15). Only the `(k+1)/4000` warmup offset differs. | OK (cosmetic warmup offset) | – (cosmetic, no one-line override) |
| 3.6 grad clipping [confirm] | none | `training.max_grad_norm: 1.0`: unscale, then `clip_grad_norm_(…, 1.0)` (`trainer.py:198-202`, `configs/...:52`) | FIXED (F10 + F14): the step no longer clips (`trainer.py:206-217`, `max_norm=inf`); `training.max_grad_norm=.inf` is still passed at launch | F10 |
| 3.7 no EMA / LS / LLRD / LR scaling | none | none; `F.cross_entropy` with defaults (`contrastive.py:42-43`) | OK | – |
| 4.1 bf16 autocast, no scaler | `torch.autocast("cuda", dtype=bfloat16)`, `GradScaler(enabled=amp_dtype=="float16")`; params fp32 | **fp16**: `torch.autocast(device_type, dtype=torch.float16, enabled=amp)` (`trainer.py:190`); `GradScaler(device, enabled=amp)` with defaults (`trainer.py:134`). No `.half()`/`.to(dtype)`/`set_default_dtype` on the model. | FIXED (F11): `training.amp_dtype`, default `bfloat16`, validated (`training/config.py:85,109-110`); autocast `getattr(torch, amp_dtype)` (`trainer.py:196-197`); GradScaler only for float16 (`trainer.py:136-139`) | F11 |
| 4.2 fp32 region | lift, inner products, distances, angles, apertures, norms entering a loss, logits, losses in fp32 | Every Lorentz op runs in `torch.autocast(enabled=False)` with `.float()` on every input: `lorentz_inner`, `pairwise_lorentz_inner`, `exp_map0`, `space_norm`, `pairwise_dist`, `paired_dist`, `half_aperture`, `exterior_angle` (`geometry/lorentz.py:53,60,75-83,88,95,101,111,144,160`). Alpha scaling is in fp32: `tangent.float() * alpha.exp().float()` (`hyper3_clip.py:216,220`). The whole objective (logit scaling, CE, cone terms, calibration) runs in `autocast(enabled=False)` (`hyper3_clip.py:357-359`) on fp32 inputs. `embedding_uncertainty` casts `.float()` (`contrastive.py:36`). Query pooling plus its projections and lift run with autocast off and `.float()` inputs (`hyper3_clip.py:474-479`). **Still bf16 before the region:** encoder outputs, `image_proj` for images and box crops (`hyper3_clip.py:304`) and `text_proj` for captions and box texts (`:323-324`). Outputs are bf16 and are then cast with `.float()`. | OK | – |
| 4.3 TF32 off | no TF32 enable | No `allow_tf32` or `set_float32_matmul_precision` anywhere in the repo, scripts or configs (grep). Imported frameworks are checked at runtime by `dtype_checker.py`. | OK | – |
| 4.4 gathered negatives with grad | autograd all-gather, rows vs all 768 | `torch.distributed.nn.all_gather` for image/text (`distributed.py:81-86`, `hyper3_clip.py:421-423`, targets `rank·B + i`). Padded differentiable gather for the packed part rows and their owner-repeated whole rows (`distributed.py:107-113,128-169`, `hyper3_clip.py:426-434`). | OK | – |
| 4.5 per-GPU-batch coupling | flag terms that depend on GPU count; report per-GPU batch | (a) **Calibration entropy** `H` of `softmax(u)` over this rank's rows, added to every calibrated row and not detached (`models/entailment.py:77-79`). It is used for 4 relations (`entailment.py:135-146,275-280`). It is batch-coupled, and the repo calls it load-bearing (`docs/method.md` "Uncertainty calibration"). Method part → Q2. (b) Query terms are reduced by the **local** weight mass `Σw` (`entailment.py:207-210`). Base cone terms are local means over packed rows that vary per rank (`entailment.py:91,117,134`). These are not rescaled with `global_mean_scale` (only the contrastive part terms are, `objective.py:147`, `contrastive.py:120-142`). Each is a per-sample mean, but its DDP average is not the global mean when per-rank counts differ. Contrastive: global negatives (OK). No BatchNorm. **Per-GPU batch = 768 / #GPUs** (`trainer.py:65-72`; 96 on 8 GPUs). | ACCEPTED (method part, Q2; all runs 4 GPUs, 192 per GPU) | – |
| 4.6 DDP comm | no fp16 compression or other hook | `DistributedDataParallel(..., broadcast_buffers=False, find_unused_parameters=True)`, no comm hook (`training/distributed.py:98-105`). Only wrapped when world size > 1. | OK | – |
| 4.7 GPUs / versions [confirm] | same GPU type/count, CC ≥ 8.0, same torch/timm/CUDA/cuDNN | Every baseline run: 4 × H100 80GB (CC 9.0, native bf16). Verified env on the server: torch 2.14.1+cu130, timm 1.0.31, transformers 5.23.0, python 3.14.10 (= `envs/requirements-train.txt`; `pyproject.toml` only asks `torch>=2.2, timm>=1.0, transformers>=5,<6`). The model builder downloads the HF tokenizer and config for `openai/clip-vit-base-patch32` (hub or cache needed on the server). CUDA/cuDNN versions are recorded by the launcher. | OK [confirm] | – |
| 4.8 hard-coded fp16 | list every fp16 reference | `dtype=torch.float16` (`trainer.py:190`): becomes the 4.1 switch (F11). `GradScaler(..., enabled=amp)` (`trainer.py:134`): switch (F11). `training.amp: true` (`configs/...:51`, `training/config.py:82`): stays, the switch adds the dtype. Exp-map clamp `math.asinh(2**15)` (`lorentz.py:80`): MERU method constant (§7). `torch.finfo(x.dtype).eps` (`lorentz.py:103,113,146,162`) is taken on fp32 tensors, so it is not fp16. Docs/docstrings saying "fp16" (`trainer.py:4`, `docs/training.md`) are text only. No `.half()`, 65504, apex or DeepSpeed. | FIXED (F11): no hard-coded fp16 left in the train step (`trainer.py:196-197,136-139`); `asinh(2**15)` stays (method constant) | F11 |
| 5.1 seed | grid seed from CLI, reaches every consumer | `seed: 31` (`configs/...:14`); overridable with `--override seed=N`. Reaches `set_seed(seed + rank)` (`trainer.py:114`) and the dataset (`trainer.py:83`). Checkpoint reseed uses the same `base_seed` (`trainer.py:157`). | FIXED at launch (F12): `seed=0` (ViT-S also 1, 2) | F12 |
| 5.2 seeded RNGs | report all; none unseeded | python `random`, numpy, torch, CUDA ← `seed + rank` (`training/checkpoint.py:56-62`). DataLoader workers: PyTorch seeds torch, python and numpy per worker from the seeded main torch RNG. Augmentation uses the torch RNG. Shard order ← `seed` (`grit.py:92`). Shuffle buffer ← `seed + 1_000_003·rank + worker` (`grit.py:89`). Part subset ← `seed + 31_415_926 + 1_000_003·rank + worker` (`grit.py:90`). Query construction is deterministic. Nothing unseeded. | OK | – |
| 5.3 cuDNN | `benchmark=True`, `deterministic=False` | Never set, so PyTorch defaults apply: `benchmark=False`, `deterministic=False`. | FIXED (F13): `cudnn.benchmark=True`, `deterministic=False` after `init_distributed()` (`trainer.py:295-297`) | F13 |
| 6.1 checkpoints / resume | every 10k; resume model+opt+sched+scaler; final = step 500k | `ckpt_interval: 10000` (`trainer.py:231-232`). Saves model, optimizer, scheduler, scaler, resolved config and per-rank RNG states (`checkpoint.py:65-94`). Resume restores all of them (`checkpoint.py:97-122`; RNG only if the world size is unchanged, otherwise reseeds `seed + rank`). Auto-resumes from the newest `checkpoint_step_*.pt` in `output_dir` (`resume: true`). The final model is `checkpoint_final.pt` = `checkpoint_step_500000.pt` (`trainer.py:217,314`); no best-of. **Data position is not restored:** the DataLoader is rebuilt and the stream restarts from the start of the seeded order (it replays the first samples). | OK (data position not restored) | – |

## Fix plan (nothing outside this list will be applied)

"Required" = the checklist target requires it. "Decision" = needs your OK. Overrides use `scripts/train.py --override`.

| ID | item | exact change | required / decision |
|---|---|---|---|
| F1 | 1.1 | override `data.tarfiles='["<GRIT_ROOT>/coyo_*/*.tar"]'`, (verified on the server 2026-12-10: the glob expands to 2000 shards) | required |
| F2 | 1.2 | `data/transforms.py`: add preset `"rrc_0.5"` to `TRAIN_PRESETS` (`:36`) and a branch in `build_train_transform` (`:62-63`) returning `Compose([RandomResizedCrop(image_size, scale=(0.5, 1.0), interpolation=BICUBIC), ToTensor(), Normalize(mean, std)])`; override `data.train_transform=rrc_0.5` | approved 2026-12-08 (Q3): shared hycoclip/meru augmentation for every baseline |
| F3 | 1.5 | `data/grit.py:109,111` (reader output, which feeds both query construction and the collator's tokenizer calls): pass the caption and every part text through `_clean(text)` = `ftfy.fix_text` → `html.unescape(html.unescape(·))`, the first two steps of hycoclip's tokenizer (`hycoclip/tokenizer.py:86-87`). The query splitting rules (`data/query_hierarchy.py`) stay unchanged and run on the cleaned text. Whitespace collapse and lower case are **not** applied here: the sentence splitter also cuts at line breaks (`query_hierarchy.py:52`), so collapsing first would change the splitting. Both are done at tokenization by the HF CLIP tokenizer's normalizer (whitespace → single space, lower case), and `add_query` already collapses whitespace in query texts (`query_hierarchy.py:121`). Result: the tokenizer sees the same text as hycoclip/meru's tokenizer would produce. | approved 2026-12-10 (Q6: clean, then split) |
| F4 | 1.6 | override `data.num_workers=4` | approved 2026-12-10 (4 × H100: 16 worker splits divide 2000) |
| F5 | 2.1 | `models/encoders.py` (top level, so training and eval both register it): copy hycoclip's definition verbatim (`baselines/hycoclip/hycoclip/encoders/image_encoders.py:14-28`): `@timm.models.register_model def vit_small_mocov3_patch16_224(**kwargs): return timm.models.vision_transformer._create_vision_transformer("vit_small_patch16_224", patch_size=16, embed_dim=384, depth=12, num_heads=12, **kwargs)`. Nothing else is needed: `VisionEncoder` already passes `pretrained=False, num_classes=0, global_pool="token", norm_layer=nn.LayerNorm` (as hycoclip's `build_timm_vit`), the sin-cos code works for 384 (divisible by 4), query pooling gets `visual_dim=384` with 8 heads (48 per head), and `image_proj` becomes 384→512 (F8 init std 384^-0.5). ViT-S runs use the F16 config | approved 2026-12-10 |
| F6 | 2.2 | `models/hyper3_clip.py:91`: add field `text_hidden_act: str = "quick_gelu"` (default keeps released checkpoints loadable) and pass it to `TextEncoder`; `encoders.py:101,106`: `CLIPTextConfig.from_pretrained(model_name, hidden_act=hidden_act)`; override `model.text_hidden_act=gelu` | approved 2026-12-10: switch to exact GELU |
| F7 | 2.3 | `hyper3_clip.py`: add field `proj_bias: bool = True`; `:180-181` `nn.Linear(..., bias=cfg.proj_bias)`; override `model.proj_bias=false` | approved 2026-12-10: remove the bias, as hycoclip `models.py:58-59` |
| F8 | 2.6 | `hyper3_clip.py`: add field `meru_init: bool = False`. When true, after building the towers: `normal_(image_proj.weight, std=d_v**-0.5)`, `normal_(text_proj.weight, std=512**-0.5)`, text tower `position_embedding` std 0.01, each layer's `q/k/v_proj.weight` std 512^-0.5, `out_proj.weight` std (2·512·12)^-0.5 (token embedding and MLP already match). Override `model.meru_init=true` | approved 2026-12-10 (Q5): shared MERU/hycoclip init, as hycoclip `models.py:61-63` for the projections |
| F9 | 3.3 | `training/optim.py:46`: add `optimizer.decay_gains_biases: bool = False` (`training/config.py:112-118`); when true the test becomes `param.ndim == 0 or leaf in no_decay_names` (scalars only). Override `optimizer.decay_gains_biases=true` | approved 2026-12-10 |
| F10 | 3.6 | override `training.max_grad_norm=.inf` (the call itself is replaced by F14) | required |
| F11 | 4.1 / 4.8 | `training/config.py:82`: add `amp_dtype: str = "bfloat16"` (validate ∈ {bfloat16, float16}); `trainer.py:190` `dtype=torch.float16` → `dtype=getattr(torch, training.amp_dtype)`; `trainer.py:134` `enabled=bool(config.training.amp)` → `enabled=bool(config.training.amp) and config.training.amp_dtype == "float16"`. Scaler object and its `scale`/`step`/`update` calls stay. | required |
| F12 | 5.1 | override `seed=0` (ViT-S also `seed=1`, `seed=2`) | required |
| F13 | 5.3 | `trainer.py:282` (after `init_distributed()`): `torch.backends.cudnn.benchmark = True; torch.backends.cudnn.deterministic = False` | approved 2026-12-10 |
| F14 | 6.2 | `trainer.py:192-204`: keep line 192 (`scaler.scale(loss / accum).backward()`); replace `:197-204` by the checklist snippet (`unscale_`, `clip_grad_norm_(max_norm=inf, error_if_nonfinite=not scaler.is_enabled())`, `scale_before`, `step`, `update`, `self.amp_skipped_total += int(scaler.get_scale() < scale_before)`); `grad_norm = float(norm)`; init `self.amp_skipped_total = 0` in `__init__` (`trainer.py:138`) | approved 2026-12-10 (instrumentation; same values as planned for hycoclip) |
| F15 | 6.3 | `hyper3_clip.py:370-376`: also return `"visual_alpha": visual_alpha.exp().detach()`, `"textual_alpha": textual_alpha.exp().detach()`; `trainer.py:245-257` add `"amp_skipped_total": self.amp_skipped_total` | approved 2026-12-10 (instrumentation; same values as planned for hycoclip) |
| F16 | run grid | new file `configs/paper/hyper3_clip_vits_500k.yaml`: copy of `hyper3_clip_vitb_500k.yaml` with `project.experiment: hyper3_clip_vits_500k`, `output_dir: runs/hyper3_clip_vits_500k`, `model.vision_backbone: vit_small_mocov3_patch16_224` and the header comment changed to ViT-S/16; nothing else differs. Replaces the `model.vision_backbone` override for ViT-S runs (needs F5) | approved 2026-12-10 |

**Decisions 2026-12-10.** Approved: F1–F16 (F2 = shared hycoclip/meru augmentation; F9 = weight decay 0.2 on gains and biases; F10 = no clipping; F11 = bf16; F12 = seeds 0, 1, 2). Logging: keep hyper3-clip's own local format (`train_log.jsonl` + stdout); no TensorBoard; W&B off for now (`WANDB_MODE=disabled`). F14/F15 add the 6.2/6.3 values (grad norm without clipping, stop on non-finite gradients, `amp_skipped_total`, alphas) to that format. ViT-S gets its own config (F16). All questions Q1–Q7 are answered.

## Second pass (2026-12-12): where the fixes are

Fork `Laura-Legat/hyper3-clip` at `46401e9`; paths relative to `src/hyper3_clip/` unless they start with `configs/`, `scripts/` or the repo root. All new switches default to the released behaviour (so released checkpoints and the repo's tests are unchanged) and are turned on by the launch overrides; F3, F5, F13, F14 and F15 are always on.

| ID | where (fork) | launch override | checked by |
|---|---|---|---|
| F1 | – | `data.tarfiles=["$GRIT_SHARDS"]` (glob in a shell variable, never in the repo) | shard count 2000 (2026-12-10); provenance `shards.txt` per run |
| F2 | `data/transforms.py:38` (preset list), `:67-81` (branch) | `data.train_transform=rrc_0.5` | smoke run |
| F3 | `data/grit.py:35,110,112`, `_clean_text` `:151-161`; `pyproject.toml` (`ftfy`) | – | smoke run |
| F4 | – | `data.num_workers=4` | smoke run |
| F5 | `models/encoders.py:34-48` | – (ViT-S config) | inspection ✓, ViT-S dtype check ✓ |
| F6 | `models/hyper3_clip.py:104,184`; `models/encoders.py:117,124-125` | `model.text_hidden_act=gelu` | inspection ✓ |
| F7 | `models/hyper3_clip.py:105,187-188` | `model.proj_bias=false` | inspection ✓ |
| F8 | `models/hyper3_clip.py:106,189-190`, `_apply_meru_init` `:217-253` | `model.meru_init=true` | inspection ✓ |
| F9 | `training/optim.py:36,51-55,70,73`; `training/config.py:125`; `training/trainer.py:128` | `optimizer.decay_gains_biases=true` | inspection ✓ |
| F10 | replaced by F14 (`training/config.py:88` kept, unused) | `training.max_grad_norm=.inf` | smoke run |
| F11 | `training/config.py:85,109-110`; `training/trainer.py:136-139,196-197` | `training.amp_dtype=bfloat16` (also the default) | dtype checks ✓ (autocast path), smoke run (scaler off) |
| F12 | – | `seed=0/1/2` | provenance `config.yaml` |
| F13 | `training/trainer.py:295-297` | – | smoke run |
| F14 | `training/trainer.py:144` (counter), `:199-217` (snippet, unchanged apart from variable names) | – | smoke run (`grad_norm`, `amp_skipped_total` = 0) |
| F15 | `models/hyper3_clip.py:423-424` (alphas); `training/trainer.py:261` (`amp_skipped_total`) | – | smoke run |
| F16 | `configs/paper/hyper3_clip_vits_500k.yaml` | – | ViT-S dtype check ✓ |

Helpers in the fork root: `conformance_adapter.py` (default config is the ViT-S config with the three model switches) and `inspect_conformance.py` (`46401e9`: now passes `decay_gains_biases` to the optimizer, as the trainer does, and prints the text-tower bias stds; its first post-fix output showed the old grouping because of this, `busemann-clip/baselines/checks/hyper3-clip/inspect_vits_fixed_v1_groups_wrong.txt`).

**Step 1 (violations → fix IDs):** both post-fix dtype checks report no violations, no failures, no low-precision parameters, no foreign low-precision tensors and no repo code from site-packages. Nothing outside F1–F16.

**Changes from the first pass** (first: ViT-B at `0ccdb0e`; now: ViT-B and ViT-S at the fork, both with `text_hidden_act=gelu`, `proj_bias=false`, `meru_init=true`):

| | first pass ViT-B | fixed ViT-B | fixed ViT-S |
|---|---|---|---|
| result | PASS | PASS | PASS |
| ops observed | 2181 | 2149 | 2149 |
| bf16 / fp32 matmuls | 123 / 20 | 123 / 20 | 123 / 20 |
| geometric tensors | 650, all fp32 | 650, all fp32 | 650, all fp32 |
| seed sites | `lorentz.py:78` exp_map0 ×5 | same | same |
| TF32 | matmul off, `cudnn.allow_tf32` True (default) | same | same |
| loss at init | 45.60 | 46.95 | 46.88 |

- 32 fewer ops: F6 and F7. QuickGELU is several elementwise ops (`x·sigmoid(1.702x)`), exact GELU one; bias-free projections drop the bias add. Not matched op by op; nothing else in the forward changed.
- Same matmul counts: a bias or activation adds no matmul; ViT-S and ViT-B have the same depth (12).
- Loss at init: different initial weights (F8) on one random step-0 batch; not a quality signal.
- Inspection, ViT-S vs first-pass ViT-B: `hidden_act` quick_gelu → gelu; projection bias gone and stds 0.0208/0.0255 → 0.0510/0.0442 (= width^-0.5); position std 0.0200 → 0.0101; q/k/v 0.0090 → 0.0442; attn out 0.0442 → 0.0090; text MLP biases 0 → U(±1/√fan_in); weight decay groups 131/236 tensors → 359/6. Scalars, optimizer and LR values unchanged.

Other settings at launch (not fixes): `output_dir=<run dir>` and `WANDB_MODE=disabled` (decided 2026-12-10: no W&B for now; set explicitly because the repo otherwise turns W&B on by itself when it finds a key in `.env` or `WANDB_API_KEY`, `wandb_tracking.py`). Logs stay local: `<output_dir>/train_log.jsonl`, stdout, `<output_dir>/config.yaml` and the checkpoints.

## Instrumentation report (6.2–6.5)

- **6.2** Present: unscale and clip with norm (`trainer.py:197-202`), returned as `grad_norm` and logged when `max_grad_norm > 0`. Missing: `error_if_nonfinite`, skipped-step counter. The snippet goes at `trainer.py:197-204` (F14). The backward at `:192` already matches `scaler.scale(loss).backward()` (with `/accum`, accum = 1). **Fixed:** snippet at fork `trainer.py:206-217`, backward `:201`, counter `:144`; `grad_norm` is logged on every log step.
- **6.3** Logged at step 1 and every `log_interval` (20) steps, rank 0 only, to `train_log.jsonl`, stdout and W&B (`trainer.py:229-268`): every scalar the objective returns (`loss`, `contrastive*`, `entailment*`, `calibration*`, `part_count`, `query_count`), `kappa`, the three logit scales (exp), `lr`, `grad_norm`, step time, throughput, CUDA memory. **Missing:** `visual_alpha`, `textual_alpha`, `amp_skipped_total` (F15). Loss values are rank 0's local values. **Fixed:** alphas at fork `hyper3_clip.py:423-424`, `amp_skipped_total` at `trainer.py:261`. The log also has `world_size` and `global_batch_size` (per-GPU batch = 768 / 4 = 192, 4.5).
- **6.4** Repo writes the resolved config (dataclass dump after overrides) to `<output_dir>/config.yaml` (`trainer.py:288-289`) and into each checkpoint and W&B. It logs parameter counts. It does **not** write git SHA/diff, pip freeze, torch/timm/CUDA/cuDNN versions, TF32 flags, `nvidia-smi`, the expanded shard list or resume events (only a `resumed from …` print, `trainer.py:163`). The launcher covers these.
- **6.5** `conformance_adapter.py` is written (repo root). It builds the model from the run config (`trainer.py:116`) and collates a random batch with the training collator: 2 parts and 6 queries per image (5 enter the query loss), so B, P = 2B, Q = 6B. It calls `model(batch, step=0, return_loss=True)` (`trainer.py:191`). Run on H100 (`busemann-clip/baselines/checks/hyper3-clip/hyper3-clip_vitb_bf16.{json,log}`): **PASS**. 650 geometric tensors, all fp32; 123 bf16 and 20 fp32 matmuls; matmul TF32 off (`cudnn.allow_tf32` is True, the PyTorch default, which affects only convolutions, i.e. the patch embed under bf16); loss 45.60. The only seed site is `src/hyper3_clip/geometry/lorentz.py:78 (exp_map0) linalg_vector_norm ×5`, consistent with the 5 lifts below; the later cosh/sinh ops are counted as spread, not as seeds. The ViT-S check was not run (it needs F5). The 50-step smoke run comes after F11/F14/F15. **Post-fix (2026-12-12):** ViT-S and ViT-B PASS on the fork, same seed sites (see "Second pass").
- **Lifts per training forward: 5** `exp_map0` calls (`lorentz.py:67-83`): (1) whole images and box crops in **one** call, B+P rows (`hyper3_clip.py:305`); (2) captions, B (`:323`); (3) box texts, P (`:324`); (4) query visual nodes, Q (`:478`); (5) query texts, Q (`:479`). Confirmed by the checker: one seed site, `geometry/lorentz.py:78` `linalg_vector_norm` ×5. Everything after it (cosh/sinh, distances, angles, losses) is spread from those seeds and was all fp32.
- **Encoder code with transcendental ops:** none in the forward path of the repo's own encoder code. `encoders.py:157-166` (sin/cos/pow) runs only at init. `models/query_pooling.py` uses `nn.MultiheadAttention`, LayerNorm and GELU. Their internal ops are attributed to `query_pooling.py:96-98`, but that block runs with autocast off in fp32 (`hyper3_clip.py:474`), so it cannot cause a violation. HF text and timm ops are attributed to site-packages files, not the repo. `--no-seed-in` is not needed.

### dtype_checker commands (GPU server, conda env `hvlm`)

**Post-fix (2026-12-12), as run:** from `baselines/`, no pip install (the checker puts `--repo` and `--repo/src` first on `sys.path`); HF access or cache for `openai/clip-vit-base-patch32` needed. `--repo` must be the fork, not `baselines/hyper3-clip`.

```bash
for B in vits vitb; do
  python dtype_checker.py --repo <fork clone> --autocast-dtype bfloat16 \
    --config "configs/paper/hyper3_clip_${B}_500k.yaml?model.text_hidden_act=gelu&model.proj_bias=false&model.meru_init=true" \
    --json checks/hyper3-clip/hyper3-clip_${B}_bf16_post_fixes.json 2>&1 | tee checks/hyper3-clip/hyper3-clip_${B}_bf16_post_fixes.log
done
```

First pass (`0ccdb0e`), kept for the record. These commands and verdicts are for the unfixed audited copy: run from `baselines/`, with the repo installed editable (`pip install --no-deps -e hyper3-clip`) and HF access or cache for `openai/clip-vit-base-patch32`. hyper3-clip is not meru, so there is no fp16 run.

```bash
conda activate hvlm
cd <path>/baselines
mkdir -p checks/hyper3-clip

# ViT-B/16, bf16
python dtype_checker.py --repo hyper3-clip --autocast-dtype bfloat16 \
    --config configs/paper/hyper3_clip_vitb_500k.yaml \
    --json checks/hyper3-clip/hyper3-clip_vitb_bf16.json 2>&1 | tee checks/hyper3-clip/hyper3-clip_vitb_bf16.log

# ViT-S/16, bf16 (ViT-B config + backbone override; the adapter parses "?key=value&...")
python dtype_checker.py --repo hyper3-clip --autocast-dtype bfloat16 \
    --config 'configs/paper/hyper3_clip_vitb_500k.yaml?model.vision_backbone=vit_small_mocov3_patch16_224' \
    --json checks/hyper3-clip/hyper3-clip_vits_bf16.json 2>&1 | tee checks/hyper3-clip/hyper3-clip_vits_bf16.log
```

Expected verdicts against the current code:

- `hyper3-clip_vitb_bf16`: **PASS**. All geometry is fp32 (see 4.2). The fp16 autocast lives in `trainer.py:190`, which the checker bypasses, so no fp16 tensor appears. TF32 is off, all parameters are fp32, and bf16 matmuls appear in both towers. Seed sites: the exp-map lines with ×5 (one per lift). This PASS does not cover 4.1: the fp16 autocast and enabled GradScaler in the train loop remain a static DIFFERS until F11.
- `hyper3-clip_vits_bf16`: **SETUP ERROR (exit 2), no JSON written** (hence the `.log`): `timm.create_model` raises `Unknown model (vit_small_mocov3_patch16_224)` at `encoders.py:66`. After F5 and F16 it is run with `--config configs/paper/hyper3_clip_vits_500k.yaml` instead and should PASS with the same seed sites as ViT-B.

## Launch commands (second pass, GPU server, conda env `hvlm`)

4 × H100 per run, single node, bf16. No pip installs (`scripts/train.py` puts the fork's `src/` first on `sys.path`). Every protocol override is written out in each command. Each run has its own directory, and the trainer writes `config.yaml`, `train_log.jsonl` and the checkpoints into it. Paths are shell variables: no data or server path goes into the repo.

```bash
conda activate hvlm
export H3=<fork clone>                                  # github.com/Laura-Legat/hyper3-clip at 46401e9 or later
export GRIT_SHARDS='<GRIT_ROOT>/coyo_*/*.tar'           # 2000 shards
export RUNS=<run root>/hyper3-clip                      # one subdirectory per run
export WANDB_MODE=disabled                              # W&B off (the repo otherwise turns it on when it finds a key)
unset RESUME_FROM_CHECKPOINT                            # would take priority over output_dir resume (2.4)
cd $H3

# provenance (6.4): written into the run directory before each launch
prov() {
  mkdir -p "$1"
  { date -Is; git -C "$H3" rev-parse HEAD; git -C "$H3" status --porcelain; git -C "$H3" diff HEAD; nvidia-smi -L
    python -c "import torch, timm, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'timm', timm.__version__, 'transformers', transformers.__version__); print('tf32 matmul', torch.backends.cuda.matmul.allow_tf32, 'cudnn', torch.backends.cudnn.allow_tf32, 'precision', torch.get_float32_matmul_precision())"
  } > "$1/provenance.txt" 2>&1
  pip freeze > "$1/pip_freeze.txt"
  python -c "import glob, os; s = sorted(glob.glob(os.environ['GRIT_SHARDS'])); print(len(s)); print('\n'.join(s))" > "$1/shards.txt"
}
```

**50-step smoke run** (ViT-S, seed 0, log every 10 steps; `scheduler_total_steps` keeps the real 500k schedule):

```bash
prov $RUNS/smoke_vits_seed0 && torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/paper/hyper3_clip_vits_500k.yaml \
  --override "data.tarfiles=[\"$GRIT_SHARDS\"]" \
  --override data.train_transform=rrc_0.5 \
  --override data.num_workers=4 \
  --override model.text_hidden_act=gelu \
  --override model.proj_bias=false \
  --override model.meru_init=true \
  --override optimizer.decay_gains_biases=true \
  --override training.max_grad_norm=.inf \
  --override training.amp=true \
  --override training.amp_dtype=bfloat16 \
  --override training.global_batch_size=768 \
  --override seed=0 \
  --override training.total_steps=50 \
  --override training.scheduler_total_steps=500000 \
  --override training.log_interval=10 \
  --override training.resume=false \
  --override output_dir=$RUNS/smoke_vits_seed0 \
  2>&1 | tee $RUNS/smoke_vits_seed0/stdout.log
```

Check in `$RUNS/smoke_vits_seed0`:
- `train_log.jsonl` has steps 1, 10, 20, 30, 40, 50, each with a finite `grad_norm`, `amp_skipped_total` 0, `visual_alpha` and `textual_alpha` ≈ 0.0442, `kappa` ≈ 1, the three logit scales (≈ 14.3 / 20 / 16.7), the losses, `lr` (step 1: 1.25e-7, then growing linearly), `world_size` 4 and `global_batch_size` 768 (per-GPU batch 192).
- `config.yaml` has every override above, including `amp_dtype: bfloat16`, `train_transform: rrc_0.5`, `num_workers: 4` and `decay_gains_biases: true`.
- `shards.txt` starts with 2000. `provenance.txt` shows the fork's commit with a clean status and matmul TF32 off.
- `stdout.log` has no GradScaler warning and no non-finite gradient error, and ends with `checkpoint_final.pt` written.

**Grid** (500k steps each, checkpoint every 10k, auto-resume on):

```bash
# ViT-S, seed 0
prov $RUNS/vits_seed0 && torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/paper/hyper3_clip_vits_500k.yaml \
  --override "data.tarfiles=[\"$GRIT_SHARDS\"]" \
  --override data.train_transform=rrc_0.5 \
  --override data.num_workers=4 \
  --override model.text_hidden_act=gelu \
  --override model.proj_bias=false \
  --override model.meru_init=true \
  --override optimizer.decay_gains_biases=true \
  --override training.max_grad_norm=.inf \
  --override training.amp=true \
  --override training.amp_dtype=bfloat16 \
  --override training.global_batch_size=768 \
  --override training.total_steps=500000 \
  --override training.resume=true \
  --override seed=0 \
  --override output_dir=$RUNS/vits_seed0 \
  2>&1 | tee -a $RUNS/vits_seed0/stdout.log

# ViT-S, seed 1
prov $RUNS/vits_seed1 && torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/paper/hyper3_clip_vits_500k.yaml \
  --override "data.tarfiles=[\"$GRIT_SHARDS\"]" \
  --override data.train_transform=rrc_0.5 \
  --override data.num_workers=4 \
  --override model.text_hidden_act=gelu \
  --override model.proj_bias=false \
  --override model.meru_init=true \
  --override optimizer.decay_gains_biases=true \
  --override training.max_grad_norm=.inf \
  --override training.amp=true \
  --override training.amp_dtype=bfloat16 \
  --override training.global_batch_size=768 \
  --override training.total_steps=500000 \
  --override training.resume=true \
  --override seed=1 \
  --override output_dir=$RUNS/vits_seed1 \
  2>&1 | tee -a $RUNS/vits_seed1/stdout.log

# ViT-S, seed 2
prov $RUNS/vits_seed2 && torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/paper/hyper3_clip_vits_500k.yaml \
  --override "data.tarfiles=[\"$GRIT_SHARDS\"]" \
  --override data.train_transform=rrc_0.5 \
  --override data.num_workers=4 \
  --override model.text_hidden_act=gelu \
  --override model.proj_bias=false \
  --override model.meru_init=true \
  --override optimizer.decay_gains_biases=true \
  --override training.max_grad_norm=.inf \
  --override training.amp=true \
  --override training.amp_dtype=bfloat16 \
  --override training.global_batch_size=768 \
  --override training.total_steps=500000 \
  --override training.resume=true \
  --override seed=2 \
  --override output_dir=$RUNS/vits_seed2 \
  2>&1 | tee -a $RUNS/vits_seed2/stdout.log

# ViT-B, seed 0
prov $RUNS/vitb_seed0 && torchrun --standalone --nproc_per_node=4 scripts/train.py \
  --config configs/paper/hyper3_clip_vitb_500k.yaml \
  --override "data.tarfiles=[\"$GRIT_SHARDS\"]" \
  --override data.train_transform=rrc_0.5 \
  --override data.num_workers=4 \
  --override model.text_hidden_act=gelu \
  --override model.proj_bias=false \
  --override model.meru_init=true \
  --override optimizer.decay_gains_biases=true \
  --override training.max_grad_norm=.inf \
  --override training.amp=true \
  --override training.amp_dtype=bfloat16 \
  --override training.global_batch_size=768 \
  --override training.total_steps=500000 \
  --override training.resume=true \
  --override seed=0 \
  --override output_dir=$RUNS/vitb_seed0 \
  2>&1 | tee -a $RUNS/vitb_seed0/stdout.log
```

**Resume:** run the same command again, unchanged. With `training.resume=true` the trainer loads the newest `checkpoint_step_*.pt` in `output_dir`: model, optimizer, scheduler, scaler and the per-rank RNG (on 4 GPUs again; on another GPU count it reseeds `seed + rank`). Checkpoints come every 10k steps, so at most 10k steps are lost. `stdout.log` gets a `resumed from …` line (`tee -a` appends), and `prov` overwrites `provenance.txt` with the state at the resume, so keep a copy if the code changed. The data stream restarts from the beginning of its seeded order (6.1; data position is not restored). `RESUME_FROM_CHECKPOINT` must stay unset. A run is finished when `checkpoint_final.pt` (= step 500k) exists; starting the command again then stops with "Resume start step 500000 is not below training.total_steps".

## Method parts (§7: kept as upstream, listed only)

- **Loss** `L = L_con + 0.2·(L_ent + L_query)` (`models/objective.py:208-209`; `entail_weight: 0.2`). `entail_weight_scale` is fixed at 1 (`hyper3_clip.py:344`; ramp hook unused: GENERIC, inactive).
- **Score function:** logits are `−d_L(x, y)·scale`, the Lorentz geodesic distance (`contrastive.py:92-93`, `lorentz.py:99-106`).
- **Contrastive** (UNCHA-inherited, `contrastive.py:88-149`): global image↔caption (scale init 1/0.07); local box crop↔box text (`local_logit_scale`, init 1/0.05, clamp ≤ log 100, `hyper3_clip.py:197,389`); global-local box↔owner's whole caption/image (`global_local_logit_scale`, init 1/0.06, same clamp, `:198,390`), rows multiplied by a detached temperature `clamp(exp(−0.5·softplus(−‖x̄‖)), 0.1, 10)` (`contrastive.py:131-134`). Each group is a symmetric CE average.
- **Entailment cone** `E(a≤b) = clamp(φ(a,b) − s·Θ(b), 0)`, `Θ(b) = asin(2·0.1 / (‖b̄‖√κ))` (`lorentz.py:138-181`). Apertures: inter 0.7 (cross-modal), intra 1.2 (within-modality).
- **Base relations** I≤T, I^box≤T^box (inter, plain mean), I≤I^box, T≤T^box (intra, `0.5·mean(r)` plus calibration) (`entailment.py:94-164`).
- **Calibration** `α·(0.5·sg(r)/σ + 0.5·u + H)`, α = 10, `σ = exp(u)`, `u = softplus(−‖b̄‖)` of the general node, stop-grad on r; `H` = entropy of softmax(u) over the relation's rows (`entailment.py:56-79`). The repo calls H load-bearing (`docs/method.md`). Note: the `calibration_rows` docstring (`entailment.py:71-73`) says H is dropped, but the code adds it. Batch-coupled (4.5, Q2).
- **Query relations**, for non-root queries with w > 0: I^q≤T^q (inter), I≤I^q and T^π(q)≤T^q (intra, calibrated), each ×0.5, reduced by `Σ w·E / Σ w` (`entailment.py:207-309`). Weights caption 0, sentence 1.0, text box 0.75, phrase 0.5 (`data/query_hierarchy.py:39-44`). Relation weights 1.0 each; `reverse_visual_order: false`.
- **Extra streams per image:** box crops and their phrases, all parts up to 5 (random subset above 5) (`grit.py:115-121`, `max_parts: 5`); queries ≤ 6 per image: caption root, ≤ 5 sentences, text boxes and lightweight phrases sharing a budget of 30, deduplicated, truncated to 6 (`query_hierarchy.py:100-166`, `max_sentences 5`, `max_phrases 30`, `max_queries_per_image 6`, `use_text_boxes true`).
- **Extra module:** `QueryConditionedPooling` (`models/query_pooling.py`): `Linear(512→d_v)`, `MultiheadAttention(d_v, 8 heads)` over the owning image's patch tokens (CLS dropped), then `v + MLP(LN(v))` with MLP ratio 4 and GELU. PyTorch default init. Training-only; runs in fp32.
- **Constants:** exp-map clamp `asinh(2**15)` (`lorentz.py:80`, MERU fp16-range constant); eps `max(1e-8, 16·finfo(fp32).eps)` (`lorentz.py:103,113,146,162`); entropy eps 1e-8, σ clamp [1e-6, 1e6] (`entailment.py:75-78`).
- **GENERIC:** `global_mean_scale` rescaling of the packed contrastive part terms for DDP (`objective.py:147`, `models/reduction.py`); DDP keep-alive zeros (`contrastive.py:98-116`, `hyper3_clip.py:490-501`, `entailment.py:250-253`); `find_unused_parameters=True`; `query_parent_mode` / `query_pooling_mode` ablation switches (paper values `true` / `conditioned`).

## Open questions

- **Q1** The repo says it cannot reproduce its paper (`docs/method.md`: the contrastive term stays at ln(B) and the temperature falls in a 3000-step H100 run). Commit `d2eb136` ("Correct the record: the calibration fix does not make training work") says the same. Do we still train it as a baseline in its current state, or wait for or locate the implementation that produced the paper numbers?
  - **Answer (2026-12-08):** train it as-is as a baseline (with the approved protocol fixes). The paper must state that the hyper3-clip release itself says it cannot reproduce its published results (`docs/method.md`, commit `d2eb136`).
- **Q2** (4.5) The calibration entropy `H` couples the rows of the per-GPU batch, and the query/base cone means are local means over per-rank row counts that vary. Both are method parts or method-adjacent, so I propose no change. Do you accept them as-is, with the GPU count fixed per Q4 so that all runs share the same per-GPU batch?
  - **Answer (2026-12-08):** accept as-is, no change. All runs use 4 GPUs (per-GPU batch 192), so the coupling is identical across runs.
- **Q3** (1.2) The repo docs present the UNCHA-style strong augmentation as the hyper3-clip recipe. Confirm that it is a training detail to replace with the shared RRC(0.5, 1) target (F2), not a method part.
  - **Answer (2026-12-08):** augmentation is shared across all baselines, so apply F2: replace the preset with the standard RRC(224, scale (0.5, 1), bicubic) → ToTensor.
- **Q4** (1.6 / 4.5) How many GPUs per run? With `num_workers=4`, #GPUs × 4 must divide 2000, so 4 GPUs (192 per GPU) works but **8 GPUs does not** (32 does not divide 2000).
  - **Answer (2026-12-08):** 4 × H100 for every baseline run (per-GPU batch 192; 4 GPUs × 4 workers = 16 divides 2000).
- **Q5** (2.6) F8: apply MERU-style init for the text tower and the projections, or keep the HF CLIP init (position std 0.02, scaled-down q/k/v, larger out-proj)?
  - **Answer (2026-12-10):** shared MERU/hycoclip init (F8), including hycoclip's text MLP bias init (`nn.Linear` default).
- **Q6** (1.5) F3 cleans captions before query construction, so ftfy/HTML fixes also change query texts. OK, or should the cleaning apply only right before tokenisation?
  - **Answer (2026-12-10):** clean first (ftfy + HTML unescape, as hycoclip/meru), then run hyper3-clip's unchanged splitting rules; whitespace collapse and lower case stay at tokenization (see F3).
- **Q7** The adapter self-test (`--device cpu`) and the step-3 CPU printout could not run here (no `hvlm` env; missing `torch`, `torchvision`, `timm`, `transformers`, `webdataset`, `numpy`, `ftfy`). Should I rerun step 3 where `hvlm` exists, or is the GPU-server checker run enough?
  - **Answer (2026-12-08):** everything that needs the `hvlm` env (CPU inspection, adapter self-test, dtype checks, smoke and grid runs) is run by the user on the GPU server. The agent writes code and commands only.
