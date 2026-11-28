"""Next-token cross-entropy on the answer tokens only.

Molmo2's own ``forward(labels=...)`` projects every position onto the 152k-token vocabulary
(about 0.5 GB per 800-token sequence in float32) although only the ~20 answer positions carry
a label. Here the language-model head is applied to those positions alone. The loss value is
the same: the mean over labelled tokens.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE = -100


def answer_logits(model, inputs: dict):
    """(logits [n_labelled, vocab], targets [n_labelled]) for a collated training batch.

    Position t predicts token t + 1, so the hidden states are taken one step before each label.
    """
    inputs = dict(inputs)
    labels = inputs.pop("labels")
    hidden = model.model(**inputs).last_hidden_state
    mask = labels[:, 1:] != IGNORE
    logits = model.lm_head(hidden[:, :-1][mask])
    return logits, labels[:, 1:][mask]


def answer_loss(model, inputs: dict) -> torch.Tensor:
    logits, targets = answer_logits(model, inputs)
    return F.cross_entropy(logits.float(), targets)
