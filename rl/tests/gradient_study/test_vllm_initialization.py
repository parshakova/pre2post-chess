import pickle

import pytest
from torch._dynamo.exc import BackendCompilerFailed

from verl.workers.rollout.vllm_rollout import vllm_rollout_spmd as rollout


def test_compiler_failure_preserves_cause_across_ray_serialization(monkeypatch):
    def fail(**kwargs):
        raise BackendCompilerFailed("inductor", PermissionError("workstation cache is inaccessible"))

    monkeypatch.setattr(rollout, "LLM", fail)
    with pytest.raises(RuntimeError, match="vLLM compilation failed") as caught:
        rollout._initialize_vllm_engine(model="fixture")
    restored = pickle.loads(pickle.dumps(caught.value))
    assert "PermissionError: workstation cache is inaccessible" in str(restored)
    assert "BackendCompilerFailed" in str(restored)


def test_vllm_initialization_preserves_compiled_settings(monkeypatch):
    received = {}
    engine = object()

    def initialize(**kwargs):
        received.update(kwargs)
        return engine

    monkeypatch.setattr(rollout, "LLM", initialize)
    assert rollout._initialize_vllm_engine(model="fixture", enforce_eager=False) is engine
    assert received == {"model": "fixture", "enforce_eager": False}


def test_noncompiler_error_keeps_original_type(monkeypatch):
    def fail(**kwargs):
        raise ValueError("invalid model configuration")

    monkeypatch.setattr(rollout, "LLM", fail)
    with pytest.raises(ValueError, match="invalid model configuration"):
        rollout._initialize_vllm_engine(model="fixture")
