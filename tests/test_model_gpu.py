"""Tests that need the Molmo2 weights and a CUDA GPU (from the tabletop training design §3.3),
on the tiny InteriorGS fixture:

    MSG_GPU_TESTS=1 conda run -n msg-nav python -m pytest -q tests/test_model_gpu.py -s

Skipped otherwise, so the default test run stays CPU-only.
"""

import os

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

if not (os.environ.get("MSG_GPU_TESTS") == "1" and torch.cuda.is_available()):
    pytest.skip("set MSG_GPU_TESTS=1 on a CUDA machine", allow_module_level=True)

from msg_data.dataset import load_instructions  # noqa: E402
from msg_model.build import add_geo_branch, build_model  # noqa: E402
from msg_model.collate import Collator, InstructionDataset  # noqa: E402
from msg_model.config import load_train_config  # noqa: E402
from msg_model.infer import generate_batch  # noqa: E402
from msg_model.loss import answer_logits, answer_loss  # noqa: E402


@pytest.fixture(scope="module")
def setup(fixture_run):
    cfg = load_train_config("configs/train_v0.toml")
    model, processor = build_model(cfg, "A1")
    ins = load_instructions(fixture_run, "fixture")
    # The fixture lists (point, refusal, distance) per view. One sample from each of 8 views,
    # cycling through the three answer types.
    pick = [ins[3 * j + j % 3] for j in range(8)]
    return cfg, model, processor, pick, fixture_run


def _logits_and_decodes(model, processor, run, instructions, use_xyz):
    train = InstructionDataset(run, instructions, processor, use_xyz=use_xyz, train=True)
    infer = InstructionDataset(run, instructions, processor, use_xyz=use_xyz, train=False)
    logits, texts = [], []
    for k in range(0, len(instructions), 2):
        batch = Collator(train.pad_id, train=True)([train[i] for i in range(k, k + 2)])["inputs"]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out, _ = answer_logits(model, {n: v.to(model.device) for n, v in batch.items()})  # the answer positions
        logits.append(out.float().cpu())
        texts += generate_batch(model, processor, Collator(infer.pad_id, train=False)([infer[i] for i in range(k, k + 2)]))
    return torch.cat(logits), texts


def test_fixture_mix(setup):
    _, _, _, instructions, _ = setup
    assert len({i["view"] for i in instructions}) == 8
    assert {i["answer"]["type"] for i in instructions} == {"point", "refusal", "distance"}


def test_answer_loss_matches_model_loss(setup):
    """The answer-only loss equals the loss Molmo2 computes itself from full logits."""
    _, model, processor, instructions, run = setup
    train = InstructionDataset(run, instructions, processor, train=True)
    for k in range(3):  # a point, a refusal and a distance answer
        batch = Collator(train.pad_id, train=True)([train[k]])["inputs"]
        inputs = {n: v.to(model.device) for n, v in batch.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ours = float(answer_loss(model, inputs))
            theirs = float(model(**inputs).loss)
        print(f"\n{instructions[k]['answer']['type']}: answer-only loss {ours:.4f}, model loss {theirs:.4f}")
        assert abs(ours - theirs) < 2e-2 * max(1.0, abs(theirs))


def test_end_token(setup):
    _, model, processor, _, _ = setup
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, int) else eos[0]
    assert eos == processor.tokenizer.eos_token_id == processor.tokenizer.convert_tokens_to_ids("<|im_end|>")


def test_zero_init_identity(setup):
    """With W_z = 0, arm A4 reproduces the base model: same logits (to bf16 noise) and the
    same greedy decodes on 8 real samples."""
    cfg, model, processor, instructions, run = setup
    base_logits, base_texts = _logits_and_decodes(model, processor, run, instructions, use_xyz=False)
    geo = add_geo_branch(model, cfg)
    assert float(geo.proj.weight.abs().max()) == 0.0
    geo_logits, geo_texts = _logits_and_decodes(model, processor, run, instructions, use_xyz=True)
    diff = float((geo_logits - base_logits).abs().max())
    print(f"\nmax |logit difference| = {diff:.2e}; decodes: {base_texts[:3]}")
    assert diff < 1e-2
    assert geo_texts == base_texts
    # And the branch is live: a non-zero W_z changes the logits.
    torch.nn.init.normal_(geo.proj.weight, std=0.02)
    changed, _ = _logits_and_decodes(model, processor, run, instructions[:2], use_xyz=True)
    assert float((changed - base_logits[: len(changed)]).abs().max()) > 1e-2
    torch.nn.init.zeros_(geo.proj.weight)
