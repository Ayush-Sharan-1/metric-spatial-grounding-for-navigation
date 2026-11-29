"""Batched greedy decoding -> prediction records (from the tabletop training design §5, §6).

A prediction record is ``{instruction_id, arm, raw_output, pred, parse_ok}`` where ``pred`` is
``formatting.parse_answer`` of the output (a point, a refusal, a distance, or
``{"type": "unparsed"}``). The evaluator joins it with ``instructions.jsonl``. An unparsed
output is a failure, never dropped.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .collate import Collator, InstructionDataset
from .formatting import parse_answer


@torch.no_grad()
def generate_batch(model, processor, batch: dict, max_new_tokens: int = 48) -> list:
    """Greedy-decode one collated (left-padded) batch. Returns the raw output strings."""
    inputs = {k: v.to(model.device) for k, v in batch["inputs"].items() if k != "labels"}
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                             pad_token_id=processor.tokenizer.pad_token_id)
    new = out[:, inputs["input_ids"].shape[1]:]
    return processor.tokenizer.batch_decode(new, skip_special_tokens=True)


def predict(model, processor, run_dir, instructions: list, arm: str, use_xyz: bool = False, batch_size: int = 8,
            max_new_tokens: int = 48, num_workers: int = 4, depth_transform=None, prompt_fn=None, z_only: bool = False,
            out_path=None, log=None, log_every: int = 20, append: bool = False) -> list:
    """Predict an answer for every instruction. Writes JSONL incrementally if ``out_path`` is given
    (appending to it if ``append``, e.g. to resume an interrupted run)."""
    ds = InstructionDataset(run_dir, instructions, processor, use_xyz=use_xyz, train=False,
                            depth_transform=depth_transform, prompt_fn=prompt_fn, z_only=z_only)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                                         collate_fn=Collator(ds.pad_id, train=False, max_seq_len=4096))
    was_training = model.training
    model.eval()
    rows, t0 = [], time.time()
    f = open(out_path, "a" if append else "w") if out_path else None
    try:
        for k, batch in enumerate(loader):
            for iid, (w, h), text in zip(batch["ids"], batch["sizes"], generate_batch(model, processor, batch, max_new_tokens)):
                pred = parse_answer(text, w, h)
                row = {"instruction_id": iid, "arm": arm, "raw_output": text, "pred": pred,
                       "parse_ok": pred["type"] != "unparsed"}
                rows.append(row)
                if f:
                    f.write(json.dumps(row) + "\n")
            if f:
                f.flush()
            if log and (k + 1) % log_every == 0:
                log(f"  decoded {len(rows)}/{len(ds)} ({(time.time() - t0) / len(rows):.2f} s each)")
    finally:
        if f:
            f.close()
        model.train(was_training)
    return rows


def read_predictions(path) -> list:
    with open(Path(path)) as f:
        return [json.loads(line) for line in f if line.strip()]
