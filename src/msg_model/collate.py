"""Dataset and collator: one instruction per sequence (from the tabletop training design §2, §3.2).

The prompt goes through the processor exactly as at inference. For training, the answer
tokens and the end token are appended to the prompt's token ids, so the model is trained on
precisely the sequence it will be asked to continue. Labels are -100 everywhere except the
answer tokens and the end token. The answer is a waypoint point, a refusal sentence or a
distance (``formatting.answer_string``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from msg_data.dataset import read_depth, read_meta

from .formatting import answer_string, render_prompt
from .xyz_processor import RGB_PATCH_DIM, depth_to_xyz_patches

IGNORE = -100


def identity_xyz(depth, K, index, dataset):
    return depth, K


class InstructionDataset(torch.utils.data.Dataset):
    """Each item is one instruction, processed for the model.

    ``use_xyz`` appends the XYZ patches to ``pixel_values`` (arm A4). ``depth_transform``
    (depth, K, index, dataset) -> (depth, K) lets the diagnostics replace the geometry.
    ``prompt_fn`` (instruction, width, height) -> str overrides the prompt (zero-shot variants).
    """

    def __init__(self, run_dir, instructions: list, processor, use_xyz: bool = False, train: bool = False,
                 depth_transform=None, prompt_fn=None, z_only: bool = False):
        self.run_dir = Path(run_dir)
        self.instructions = instructions
        self.processor = processor
        self.use_xyz = use_xyz
        self.train = train
        self.depth_transform = depth_transform or identity_xyz
        self.prompt_fn = prompt_fn or render_prompt
        self.z_only = z_only
        tok = processor.tokenizer
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id
        self._meta: dict = {}

    def __len__(self) -> int:
        return len(self.instructions)

    def camera(self, view: str):
        if view not in self._meta:
            cam = read_meta(self.run_dir / view)["camera"]
            self._meta[view] = (np.asarray(cam["K"], dtype=np.float64), cam["width"], cam["height"])
        return self._meta[view]

    def depth(self, view: str) -> np.ndarray:
        return read_depth(self.run_dir / view)

    def __getitem__(self, i: int) -> dict:
        ins = self.instructions[i]
        K, width, height = self.camera(ins["view"])
        image = Image.open(self.run_dir / ins["view"] / "rgb.png").convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt_fn(ins, width, height)}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=text, images=image, return_tensors="np")
        input_ids = enc["input_ids"][0].astype(np.int64)
        token_type = np.asarray(enc["token_type_ids"][0]).astype(np.int64)
        labels = np.full_like(input_ids, IGNORE)
        if self.train:
            answer = self.processor.tokenizer(answer_string(ins, width, height), add_special_tokens=False)["input_ids"]
            answer = np.asarray(list(answer) + [self.eos_id], dtype=np.int64)
            input_ids = np.concatenate([input_ids, answer])
            labels = np.concatenate([labels, answer])
            token_type = np.concatenate([token_type, np.zeros(len(answer), dtype=np.int64)])
        pixel_values = np.asarray(enc["pixel_values"], dtype=np.float32)
        if self.use_xyz:
            depth, K_used = self.depth_transform(self.depth(ins["view"]), K, i, self)
            xyz = depth_to_xyz_patches(depth, K_used)
            if self.z_only:
                xyz.reshape(xyz.shape[0], xyz.shape[1], -1, 4)[..., :2] = 0.0
            assert xyz.shape[:2] == pixel_values.shape[:2], (xyz.shape, pixel_values.shape)
            pixel_values = np.concatenate([pixel_values, xyz], axis=-1)
        return {
            "id": ins["id"],
            "input_ids": input_ids,
            "labels": labels,
            "token_type_ids": token_type,
            "pixel_values": pixel_values,
            "image_token_pooling": np.asarray(enc["image_token_pooling"], dtype=np.int64),
            "image_grids": np.asarray(enc["image_grids"], dtype=np.int64),
            "image_num_crops": np.asarray(enc["image_num_crops"], dtype=np.int64),
            "size": (width, height),
        }


class Collator:
    """Pads a list of items into model inputs. Right padding for training, left padding for
    generation (so every prompt ends at the last position)."""

    def __init__(self, pad_id: int, train: bool, max_seq_len: int = 1024):
        self.pad_id, self.train, self.max_seq_len = pad_id, train, max_seq_len

    def __call__(self, items: list) -> dict:
        n = max(len(it["input_ids"]) for it in items)
        if n > self.max_seq_len:
            raise ValueError(f"sequence of {n} tokens exceeds max_seq_len {self.max_seq_len}; nothing is truncated")
        b = len(items)
        input_ids = np.full((b, n), self.pad_id, dtype=np.int64)
        attention = np.zeros((b, n), dtype=np.int64)
        token_type = np.zeros((b, n), dtype=np.int64)
        labels = np.full((b, n), IGNORE, dtype=np.int64)
        for k, it in enumerate(items):
            m = len(it["input_ids"])
            sl = slice(0, m) if self.train else slice(n - m, n)
            input_ids[k, sl] = it["input_ids"]
            attention[k, sl] = 1
            token_type[k, sl] = it["token_type_ids"]
            labels[k, sl] = it["labels"]
        batch = {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attention),
            "token_type_ids": torch.from_numpy(token_type),
            # Kept float32: the backbone wrapper casts RGB itself, XYZ must stay float32.
            "pixel_values": torch.from_numpy(np.concatenate([it["pixel_values"] for it in items], axis=0)),
            "image_token_pooling": torch.from_numpy(np.concatenate([it["image_token_pooling"] for it in items], axis=0)),
            "image_grids": torch.from_numpy(np.concatenate([it["image_grids"] for it in items], axis=0)),
            "image_num_crops": torch.from_numpy(np.concatenate([it["image_num_crops"] for it in items], axis=0)),
        }
        if self.train:
            batch["labels"] = torch.from_numpy(labels)
        return {"inputs": batch, "ids": [it["id"] for it in items], "sizes": [it["size"] for it in items]}


def has_xyz(pixel_values: torch.Tensor) -> bool:
    return pixel_values.shape[-1] > RGB_PATCH_DIM
