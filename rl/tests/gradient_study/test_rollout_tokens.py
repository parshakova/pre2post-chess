"""CPU regressions for sampled special tokens versus right-padding.

Load the pure helpers without importing the GPU worker's vLLM/FSDP dependencies.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def helpers():
    path = Path(__file__).resolve().parents[2] / "verl/workers/fsdp_workers.py"
    names = {"_extract_response_tokens_and_logprobs", "_response_mask_from_lengths"}
    tree = ast.parse(path.read_text())
    module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                              and node.name in names], type_ignores=[])
    namespace = {"torch": torch}
    exec(compile(module, str(path), "exec"), namespace)
    return SimpleNamespace(extract=namespace["_extract_response_tokens_and_logprobs"],
                           mask=namespace["_response_mask_from_lengths"])


@pytest.mark.parametrize("row,count,eos,pad,expected", [
    ([0, 0, 0], 1, 2, 0, [0]),  # First sampled token is BOS/pad, not an empty response.
    ([2, 0, 0], 1, 2, 0, [2]),  # Immediate EOS is also a policy action.
    ([0, 0, 0], 1, 0, 0, [0]),  # EOS and padding may share the same ID.
    ([7, 0, 8, 0], 3, 2, 0, [7, 0]),  # Keep terminal action; do not splice contexts.
    ([7, 2, 0, 0], 2, 2, 0, [7, 2]),
    ([0, 7, 9, 9], 2, 2, 9, [0, 7]),  # ID 0 is ordinary when it is not pad/EOS.
    ([7, 8, 9, 9], 2, 2, 9, [7, 8]),  # Exclude only true tensor padding.
])
@pytest.mark.parametrize("collect_logprobs", [True, False])
def test_exact_sample_lengths_preserve_policy_actions(helpers, row, count, eos, pad, expected, collect_logprobs):
    logprobs = torch.tensor([-float(i + 1) for i in range(count)] + [-1.] * (len(row) - count))
    tokens, kept, _ = helpers.extract(torch.tensor(row), logprobs if collect_logprobs else None,
                                      eos, pad, sampled_token_count=count)
    assert tokens == expected
    assert kept == (logprobs[:len(expected)].tolist() if collect_logprobs else None)


def test_masks_include_sampled_pad_but_exclude_tensor_padding(helpers):
    states = [SimpleNamespace(response_tokens=[0], policy_mask=[1]),
              SimpleNamespace(response_tokens=[7, 8, 2], policy_mask=[1, 0, 1])]
    mask = helpers.mask(states, 3, torch.device("cpu"), torch.long)
    assert mask.tolist() == [[1, 0, 0], [1, 1, 1]]
    policy = torch.tensor([[1, 0, 0], [1, 0, 1]])
    assert (policy.sum(-1) > 0).all()
    assert not (policy & ~mask).any()
    assert (mask & ~policy).sum(-1).tolist() == [0, 1]


@pytest.mark.parametrize("count", [0, -1, 4])
def test_invalid_backend_lengths_fail_explicitly(helpers, count):
    with pytest.raises(ValueError, match="sampled_token_count"):
        helpers.extract(torch.tensor([7, 0, 0]), None, 2, 0, sampled_token_count=count)
