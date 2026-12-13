import copy
import json

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from gradient_study.optimizers import build_optimizer


@pytest.fixture
def distributed(tmp_path):
    torch.distributed.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    yield
    torch.distributed.destroy_process_group()


def actor_and_data(policy, source, tmp_path, optimizer="adamw", mode="train", split=0):
    from verl import DataProto
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    config = OmegaConf.load(source / "rl/verl/trainer/config/ppo_trainer.yaml").actor_rollout_ref.actor
    config.ppo_mini_batch_size = 16
    config.ppo_micro_batch_size_per_gpu = 16
    config.use_kl_loss = True
    config.use_torch_compile = False
    config.entropy_from_logits_with_chunking = False
    config.gradient_diagnostics.update(dict(enable=True, directory=str(tmp_path / mode), mode=mode,
                                            coordinates=1024, component_batches=split))
    config.use_remove_padding = False
    optimizer = build_optimizer(policy, dict(name=optimizer, lr=1e-4, aux_lr=1e-4))
    actor = DataParallelPPOActor(config, policy, optimizer)
    inputs = torch.randint(0, 16, (16, 10), generator=torch.Generator().manual_seed(91))
    mask = torch.ones((16, 8))
    rewards = torch.zeros_like(mask)
    rewards[:, -1] = torch.arange(16) % 2
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, np.repeat(np.arange(2), 8))
    tensors = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                   position_ids=torch.arange(10).expand(16, -1), responses=inputs[:, 2:],
                   response_mask=mask, advantages=advantages)
    with torch.no_grad():
        _, old_log_probs, _ = actor._forward_micro_batch(tensors, temperature=1.0)
    tensors.update(old_log_probs=old_log_probs, ref_log_prob=old_log_probs - .2)
    data = DataProto.from_dict(tensors=tensors, meta_info=dict(temperature=1., global_step=1, last_step=True))
    return actor, data, optimizer


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_real_actor_full_batch_updates_and_records(policy, source, tmp_path, distributed, optimizer):
    actor, data, opt = actor_and_data(policy, source, tmp_path, optimizer)
    before = [p.clone() for p in policy.parameters()]
    result = actor.update_policy(data)
    assert any(not torch.equal(p, old) for p, old in zip(policy.parameters(), before))
    assert result["actor/grad_norm"][0] > 0
    files = list((tmp_path / "train").glob("samples_*.npz"))
    assert len(files) == 1
    with np.load(files[0], allow_pickle=False) as saved:
        record = json.loads(str(saved["records"][0]))
    assert record["update_norm"] > 0
    assert not record["update_skipped"]
    assert opt.state


def test_frozen_probes_preserve_parameters_and_optimizer_state(policy, source, tmp_path, distributed):
    actor, data, opt = actor_and_data(policy, source, tmp_path, mode="probe", split=32)
    before = [p.clone() for p in policy.parameters()]
    state = copy.deepcopy(opt.state_dict())
    actor.update_policy(data)
    for p, old in zip(policy.parameters(), before):
        torch.testing.assert_close(p, old, rtol=0, atol=0)
    assert opt.state_dict() == state
    with np.load(next((tmp_path / "probe").glob("samples_*.npz")), allow_pickle=False) as saved:
        np.testing.assert_allclose(saved["coordinates"], saved["reward_coordinates"] + saved["kl_coordinates"],
                                   rtol=1e-5, atol=1e-7)


def test_accumulation_is_rejected(policy, source, tmp_path, distributed):
    actor, data, _ = actor_and_data(policy, source, tmp_path)
    actor.config.ppo_micro_batch_size_per_gpu = 8
    with pytest.raises(ValueError, match="one complete batch"):
        actor.update_policy(data)
