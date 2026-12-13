import json
from pathlib import Path
from types import SimpleNamespace
import hashlib

import pytest
import torch


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.hidden = torch.nn.Linear(8, 8, bias=False)
        self.norm = torch.nn.LayerNorm(8)
        self.lm_head = torch.nn.Linear(8, 16, bias=False)

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, **kwargs):
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            return SimpleNamespace(logits=self.lm_head(self.norm(torch.tanh(self.hidden(self.embed(input_ids))))))


@pytest.fixture
def policy():
    torch.manual_seed(1701)
    return TinyPolicy()


@pytest.fixture
def prepared_root(tmp_path):
    root = tmp_path / "study"
    (root / "models/model_20m_5.3B").mkdir(parents=True)
    (root / "models/model_20m_5.3B/config.json").write_text(json.dumps(dict(
        max_position_embeddings=3072, hidden_size=512, num_hidden_layers=6)))
    (root / "data").mkdir()
    splits = {}
    for name in ["train", "development", "test", "fixed_prompts"]:
        path = root / "data" / f"{name}.parquet"
        path.write_text("fixture")
        splits[name] = dict(path=str(path), rows=512, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root / "data/manifest.json").write_text(json.dumps(dict(splits=splits)))
    return root


@pytest.fixture
def source():
    return Path(__file__).resolve().parents[3]
