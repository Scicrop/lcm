"""The auxiliary heads of Model B, used only during training.

The heads read the outputs of the final two encoder layers, joined and normalized. Classifiers read
the mean over the real input tokens. Each span head gives every input token two scores, for the
first and the last token of the field; padded positions never win.
"""

from typing import TypedDict

import torch
from torch import nn

from lcm.training.targets import CLASSES, SPANS

_NEVER = -1e4  # score of a padded position


class HeadOutputs(TypedDict):
    classes: dict[str, torch.Tensor]  # head: [batch, classes]
    spans: dict[str, torch.Tensor]  # head: [batch, tokens, 2], first and last token scores


class SemanticHeads(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(2 * width)
        self.classifiers = nn.ModuleDict({head: nn.Linear(2 * width, len(labels)) for head, labels in CLASSES.items()})
        self.pointers = nn.Linear(2 * width, 2 * len(SPANS))

    def forward(self, states: list[torch.Tensor], padding: torch.Tensor) -> HeadOutputs:
        features = self.norm(torch.cat(states, dim=-1))
        real = (~padding).unsqueeze(-1).to(features.dtype)
        pooled = (features * real).sum(1) / real.sum(1)
        points = self.pointers(features).float().masked_fill(padding.unsqueeze(-1), _NEVER)
        return {
            "classes": {head: layer(pooled).float() for head, layer in self.classifiers.items()},
            "spans": {head: points[..., 2 * i : 2 * i + 2] for i, head in enumerate(SPANS)},
        }
