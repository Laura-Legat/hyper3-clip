"""
conformance_adapter.py for hyper3-clip (REPRO_CHECKLIST.md, step 4).

Imported only by the shared `dtype_checker.py`; training never imports it.
It builds the model exactly as `Trainer.__init__` does
(`src/hyper3_clip/training/trainer.py:116`) and calls the same forward with the
same arguments as the training step (`trainer.py:187-191`):

    batch = {k: v.to(device) for k, v in batch.items()}
    losses = self.model(batch, step=self.step, return_loss=True)

minus the autocast context (the checker opens the training autocast), minus the
DDP wrapper (world size 1 -> `wrap_ddp` returns the bare model) and minus data
loading. The batch goes through the repo's own collator (`GroundedCollator`,
the training `collate_fn`, `trainer.py:103`) with random images in [0, 1] and
fixed captions.

Every image gets exactly 2 parts and exactly 6 queries (caption root, 2
sentences, 2 text boxes, 1 phrase; 5 of them enter the query loss), so every
packed row count is a multiple of `batch_size`: B images, P = 2B parts,
Q = 6B queries.

`config` is a YAML path relative to the repo, optionally followed by
`?key=value&key=value` with the same dotted overrides that
`scripts/train.py --override` accepts, e.g.

    configs/paper/hyper3_clip_vits_500k.yaml?model.text_hidden_act=gelu&model.proj_bias=false&model.meru_init=true
"""
from __future__ import annotations

import os

import torch

from hyper3_clip.data.collate import GroundedCollator
from hyper3_clip.models.hyper3_clip import Hyper3CLIP
from hyper3_clip.training.config import load_run_config

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = "configs/paper/hyper3_clip_vitb_500k.yaml"
PARTS_PER_IMAGE = 2

# (caption, part texts). Each caption has two sentences; with its two part texts
# build_query_hierarchy returns exactly 6 queries (checked on the laptop).
SAMPLES = [
    ("A brown dog runs across a green park. The sun shines on the wet grass.", ["a brown dog", "the wet grass"]),
    ("Two people ride bicycles along a river path. Tall buildings rise behind them.", ["two people", "the river path"]),
    ("A plate of pasta sits on a wooden table. Fresh basil lies next to the sauce.", ["a plate of pasta", "fresh basil"]),
    ("A red car is parked near an old brick building. A man walks past the door.", ["a red car", "an old brick building"]),
    ("A cat sleeps on a chair by the window. Morning light falls across the floor.", ["a sleeping cat", "the window"]),
    ("Children play football on a sandy beach. The sky turns orange at sunset.", ["children playing", "the sandy beach"]),
    ("A bowl of fruit stands on a kitchen table. Apples and oranges fill the bowl.", ["a bowl of fruit", "the kitchen table"]),
    ("A tall lighthouse stands on dark rocks. Waves crash against the stormy shore.", ["a tall lighthouse", "dark rocks"]),
    ("A woman reads a book on a park bench. A large tree shades the path.", ["a woman reading", "a park bench"]),
    ("A city bus drives down a busy street. Small shops line both sides of the road.", ["a city bus", "small shops"]),
    ("Snowy mountains rise above a calm lake. Their peaks reflect in the blue water.", ["snowy mountains", "a calm lake"]),
    ("A chef cooks vegetables in a small kitchen. Steam rises from the hot pan.", ["a chef cooking", "the hot pan"]),
    ("Ducks swim in a quiet pond near tall grass. A wooden bridge crosses the water.", ["swimming ducks", "a wooden bridge"]),
]


def _parse_config(config: str | None) -> tuple[str, list[str]]:
    spec = config or DEFAULT_CONFIG
    path, _, query = spec.partition("?")
    overrides = [item for item in query.split("&") if item]
    return os.path.join(REPO, path), overrides


def build(device: torch.device, batch_size: int, config: str | None = None):
    path, overrides = _parse_config(config)
    run_config = load_run_config(path, overrides)  # scripts/train.py:43
    model = Hyper3CLIP(run_config.model_config()).to(device)  # trainer.py:116
    model.train()  # trainer.py:211
    data = run_config.data
    collate = GroundedCollator(model.tokenizer, data.max_text_length, data.query_config())  # trainer.py:103
    size = int(data.image_size)

    def run():
        items = []
        for i in range(batch_size):
            caption, part_texts = SAMPLES[i % len(SAMPLES)]
            items.append(
                {
                    "image": torch.rand(3, size, size),  # pixels in [0, 1], like ToTensor
                    "caption": caption,
                    "part_images": [torch.rand(3, size, size) for _ in range(PARTS_PER_IMAGE)],
                    "part_texts": list(part_texts[:PARTS_PER_IMAGE]),
                    "key": f"adapter-{i}",
                }
            )
        batch = collate(items)
        batch = {key: value.to(device) for key, value in batch.items()}  # trainer.py:187
        return model(batch, step=0, return_loss=True)  # trainer.py:191

    return run
