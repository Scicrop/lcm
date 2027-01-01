"""Save and reload model weights with the configuration that builds them."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from lcm.model.transformer import ModelConfig, Transformer


def save_model(model: Transformer, path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state": model.state_dict(), "metadata": metadata}, path)


def load_model(path: Path, device: torch.device) -> tuple[Transformer, dict[str, Any]]:
    record = torch.load(path, map_location=device, weights_only=True)
    model = Transformer(ModelConfig(**record["config"])).to(device)
    model.load_state_dict(record["state"])
    return model, record["metadata"]
