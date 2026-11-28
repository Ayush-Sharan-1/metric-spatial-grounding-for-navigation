"""Collator and label mask (from the tabletop T1 tests), with Molmo2's real processor on CPU,
on the tiny InteriorGS fixture (waypoint points, refusals and distance answers).

Skipped if the processor has not been downloaded or the fixture has not been rendered. No
model weights are loaded.
"""

import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from msg_data.dataset import load_instructions  # noqa: E402
from msg_model.build import lora_target_regex  # noqa: E402
from msg_model.collate import IGNORE, Collator, InstructionDataset  # noqa: E402
from msg_model.config import REVISIONS, load_train_config  # noqa: E402
from msg_model.formatting import POINT_PLACEHOLDER, answer_string, parse_answer  # noqa: E402

REPO = "allenai/Molmo2-4B"


@pytest.fixture(scope="module")
def processor():
    try:
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(REPO, revision=REVISIONS[REPO], trust_remote_code=True, local_files_only=True)
    except Exception as e:
        pytest.skip(f"Molmo2 processor not available locally: {type(e).__name__}")


@pytest.fixture(scope="module")
def instructions(fixture_run):
    ins = load_instructions(fixture_run, "fixture")
    return [i for t in ("point", "refusal", "distance") for i in [x for x in ins if x["answer"]["type"] == t][:2]]


def test_fixture_covers_every_answer_type(instructions):
    assert [i["answer"]["type"] for i in instructions] == ["point", "point", "refusal", "refusal", "distance", "distance"]
    assert {i["answer"].get("reason") for i in instructions if i["answer"]["type"] == "refusal"} == \
        {"no_valid_waypoint", "not_visible"}


def test_label_mask_and_sequence(processor, fixture_run, instructions):
    tok = processor.tokenizer
    train = InstructionDataset(fixture_run, instructions, processor, train=True)
    infer = InstructionDataset(fixture_run, instructions, processor, train=False)
    for k, ins in enumerate(instructions):
        a, b = train[k], infer[k]
        n_prompt = len(b["input_ids"])
        # Training sees exactly the inference prompt, then the answer, then the end token.
        assert np.array_equal(a["input_ids"][:n_prompt], b["input_ids"])
        assert (a["labels"][:n_prompt] == IGNORE).all()
        assert np.array_equal(a["labels"][n_prompt:], a["input_ids"][n_prompt:])
        assert a["input_ids"][-1] == tok.eos_token_id and a["labels"][-1] == tok.eos_token_id
        answer = tok.decode(a["labels"][n_prompt:-1])
        assert answer == answer_string(ins, 640, 480)
        got = parse_answer(answer, 640, 480)
        assert got["type"] == ins["answer"]["type"]
        if got["type"] == "point":
            assert np.abs(np.array(got["px"]) - ins["answer"]["px"]).max() < 0.7
        elif got["type"] == "refusal":
            assert got["reason"] == ins["answer"]["reason"]
        else:
            assert got["value_m"] == pytest.approx(ins["answer"]["value_m"])
        assert (b["labels"] == IGNORE).all()
        # Image tokens are marked for bidirectional attention; text and answer tokens are not.
        assert a["token_type_ids"][:n_prompt].sum() > 700 and a["token_type_ids"][n_prompt:].sum() == 0
        text = tok.decode(b["input_ids"])
        assert text.endswith("<|im_start|>assistant\n")
        assert POINT_PLACEHOLDER not in text
        if "anchor" in ins:
            assert '<points coords="1 1 ' in text
        assert 700 < len(a["input_ids"]) < 1024
        assert a["pixel_values"].shape == (5, 729, 588) and a["image_token_pooling"].shape == (725, 4)


def test_answer_token_counts(processor, fixture_run, instructions):
    """How many tokens each answer type costs (printed with -s); all are short."""
    train = InstructionDataset(fixture_run, instructions, processor, train=True)
    infer = InstructionDataset(fixture_run, instructions, processor, train=False)
    tok = processor.tokenizer
    for k, ins in enumerate(instructions):
        n = len(train[k]["input_ids"]) - len(infer[k]["input_ids"])
        pieces = tok.convert_ids_to_tokens(train[k]["input_ids"][-n:])
        print(f"\n{ins['answer']['type']:9s} {n:2d} tokens: {pieces}")
        assert n <= 24


def test_collate_padding(processor, fixture_run, instructions):
    train = InstructionDataset(fixture_run, instructions, processor, train=True)
    items = [train[k] for k in range(4)]
    batch = Collator(train.pad_id, train=True)(items)["inputs"]
    assert batch["pixel_values"].shape == (20, 729, 588) and batch["pixel_values"].dtype == torch.float32
    assert batch["image_token_pooling"].shape == (4 * 725, 4) and batch["image_grids"].shape == (4, 4)
    for k, it in enumerate(items):
        m = len(it["input_ids"])
        assert batch["attention_mask"][k].sum() == m and batch["attention_mask"][k, :m].all()  # right padding
        assert (batch["labels"][k, m:] == IGNORE).all() and (batch["input_ids"][k, m:] == train.pad_id).all()
        assert (batch["labels"][k] != IGNORE).sum() == (it["labels"] != IGNORE).sum()
    infer = InstructionDataset(fixture_run, instructions, processor, train=False)
    items = [infer[k] for k in range(4)]
    out = Collator(infer.pad_id, train=False)(items)
    assert "labels" not in out["inputs"] and out["ids"] == [i["id"] for i in instructions[:4]]
    for k, it in enumerate(items):
        m = len(it["input_ids"])
        assert out["inputs"]["attention_mask"][k, -m:].all() and out["inputs"]["attention_mask"][k].sum() == m  # left padding
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        Collator(train.pad_id, train=True, max_seq_len=100)([train[0]])


def test_xyz_rides_on_pixel_values(processor, fixture_run, instructions):
    ds = InstructionDataset(fixture_run, instructions, processor, use_xyz=True, train=True)
    item = ds[0]
    assert item["pixel_values"].shape == (5, 729, 588 + 784)
    rgb_only = InstructionDataset(fixture_run, instructions, processor, train=True)[0]
    assert np.array_equal(item["pixel_values"][..., :588], rgb_only["pixel_values"])
    xyz = item["pixel_values"][..., 588:].reshape(5, 729, 196, 4)
    valid = xyz[..., 3] == 1.0
    assert valid.mean() > 0.95  # splat depth is valid almost everywhere indoors
    z = xyz[..., 2][valid]
    assert 0.05 < z.min() and z.max() < 30.0  # metres, not normalized
    # Interventions replace the geometry only.
    zero = InstructionDataset(fixture_run, instructions, processor, use_xyz=True, train=True,
                              depth_transform=lambda d, K, i, s: (np.zeros_like(d), K))[0]
    assert np.array_equal(zero["pixel_values"][..., :588], rgb_only["pixel_values"])
    assert zero["pixel_values"][..., 588:].max() == 0
    z_only = InstructionDataset(fixture_run, instructions, processor, use_xyz=True, train=True, z_only=True)[0]
    zo = z_only["pixel_values"][..., 588:].reshape(5, 729, 196, 4)
    assert zo[..., :2].max() == 0 and np.array_equal(zo[..., 2:], xyz[..., 2:])


def test_train_config_and_lora_targets():
    cfg = load_train_config("configs/train_v0.toml")
    assert cfg.lora.rank == 32 and cfg.lora.alpha == 64 and cfg.optim.geo_lr == 1e-3 and cfg.train.steps == 3750
    assert cfg.revision() == REVISIONS[REPO]
    pat = lora_target_regex(cfg.lora.targets)
    assert re.fullmatch(pat, "model.transformer.blocks.12.self_attn.att_proj")
    assert re.fullmatch(pat, "model.transformer.blocks.0.mlp.ff_out")
    assert not re.fullmatch(pat, "model.vision_backbone.image_vit.transformer.resblocks.3.attention.wq")
    assert not re.fullmatch(pat, "model.transformer.blocks.12.self_attn.att_proj.lora_A")
    with pytest.raises(ValueError):
        load_train_config("configs/train_v0.toml", ["train.nope=1"])
