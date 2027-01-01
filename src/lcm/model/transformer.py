"""The LCM encoder-decoder Transformer.

The encoder reads the task tag, the passage and the question with bidirectional attention. The
decoder writes the target one token at a time and sees only earlier target tokens. Layers use
pre-normalization and learned positions. One token table serves as the encoder input, the decoder
input and the output projection.
"""

from dataclasses import dataclass

import torch
from torch import nn

from lcm.tokenizer.bpe import MAX_INPUT, MAX_TARGET, VOCAB_SIZE

PAD, BOS, EOS = 0, 1, 2  # ids fixed by the order of SPECIAL_TOKENS


@dataclass(frozen=True)
class ModelConfig:
    encoder_layers: int
    decoder_layers: int
    width: int
    heads: int
    feed_forward: int
    vocab_size: int = VOCAB_SIZE
    max_input: int = MAX_INPUT
    max_target: int = MAX_TARGET
    dropout: float = 0.1


SIZES = {
    "pilot": ModelConfig(encoder_layers=4, decoder_layers=2, width=256, heads=4, feed_forward=1024),
    "reference": ModelConfig(encoder_layers=8, decoder_layers=4, width=512, heads=8, feed_forward=2048),
}


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        width = config.width
        self.tokens = nn.Embedding(config.vocab_size, width)
        self.input_positions = nn.Embedding(config.max_input, width)
        self.target_positions = nn.Embedding(config.max_target, width)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(width, config.heads, config.feed_forward, config.dropout, "gelu", batch_first=True, norm_first=True)
            for _ in range(config.encoder_layers)
        )
        self.decoder = nn.ModuleList(
            nn.TransformerDecoderLayer(width, config.heads, config.feed_forward, config.dropout, "gelu", batch_first=True, norm_first=True)
            for _ in range(config.decoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(width)
        self.decoder_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)
        for table in (self.tokens, self.input_positions, self.target_positions):
            nn.init.normal_(table.weight, std=0.02)

    def encode(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The encoder output and the padding mask the decoder needs to ignore padded inputs."""
        padding = input_ids.eq(PAD)
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        hidden = self.dropout(self.tokens(input_ids) + self.input_positions(positions))
        for layer in self.encoder:
            hidden = layer(hidden, src_key_padding_mask=padding)
        return self.encoder_norm(hidden), padding

    def decode(self, decoder_ids: torch.Tensor, memory: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        """Logits for the next token at every decoder position. Padding sits only after the target,
        so the causal mask alone keeps it away from real positions."""
        length = decoder_ids.size(1)
        positions = torch.arange(length, device=decoder_ids.device)
        future = torch.ones(length, length, dtype=torch.bool, device=decoder_ids.device).triu(1)
        hidden = self.dropout(self.tokens(decoder_ids) + self.target_positions(positions))
        for layer in self.decoder:
            hidden = layer(hidden, memory, tgt_mask=future, memory_key_padding_mask=padding)
        return self.decoder_norm(hidden) @ self.tokens.weight.T

    def forward(self, input_ids: torch.Tensor, decoder_ids: torch.Tensor) -> torch.Tensor:
        memory, padding = self.encode(input_ids)
        return self.decode(decoder_ids, memory, padding)


def parameter_count(model: nn.Module) -> int:
    """Each tensor once, so the shared token table counts once."""
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def greedy(model: Transformer, input_ids: torch.Tensor, max_length: int | None = None) -> list[list[int]]:
    """Generate from <BOS> alone, taking the most likely token each step. A row ends with its
    first <EOS>, which is kept; a row that never produces one stops at max_length tokens."""
    max_length = max_length or model.config.max_target
    memory, padding = model.encode(input_ids)
    output = torch.full((input_ids.size(0), 1), BOS, dtype=torch.long, device=input_ids.device)
    done = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
    for _ in range(max_length):
        step = model.decode(output, memory, padding)[:, -1].argmax(-1)
        step = step.masked_fill(done, PAD)
        output = torch.cat([output, step[:, None]], dim=1)
        done |= step.eq(EOS)
        if done.all():
            break
    rows = []
    for row in output[:, 1:].tolist():
        rows.append(row[: row.index(EOS) + 1] if EOS in row else row)
    return rows
