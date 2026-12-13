import json
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from omegaconf import OmegaConf


def full_length_smoke(config, output, functional=False):
    from .diagnostics import atomic_json

    try:
        return _full_length_smoke(config, output, 128 if functional else 3072, 32 if functional else 512)
    except torch.cuda.OutOfMemoryError as error:
        atomic_json(Path(output) / "memory_smoke.json", dict(
            status="out_of_memory", gpu=torch.cuda.get_device_name(0), batch=512,
            sequence_length=128 if functional else 3072, accumulation=1,
            total_memory_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30, error=str(error)))
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _full_length_smoke(config, output, sequence_length, prompt_length):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from transformers import AutoModelForCausalLM
    from verl import DataProto
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.workers.fsdp_workers import _enable_fp32_lm_head

    from .optimizers import build_optimizer

    torch.cuda.set_device(0)
    store = str(Path(tempfile.mkdtemp(prefix="gs-dist-")) / "store")
    torch.distributed.init_process_group("nccl", init_method=f"file://{store}", rank=0, world_size=1)
    model = AutoModelForCausalLM.from_pretrained(config.actor_rollout_ref.model.path,
        trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="flash_attention_2")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    apply_monkey_patch(model, use_remove_padding=True, ulysses_sp_size=1)
    _enable_fp32_lm_head(model)
    model = FSDP(model, device_id=0, use_orig_params=True, sharding_strategy=ShardingStrategy.NO_SHARD,
                 auto_wrap_policy=get_fsdp_wrap_policy(model,
                     config=config.actor_rollout_ref.actor.fsdp_config.wrap_policy),
                 mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                buffer_dtype=torch.float32))
    actor_config = OmegaConf.create(OmegaConf.to_container(config.actor_rollout_ref.actor, resolve=True))
    actor_config.ppo_mini_batch_size = 512
    actor_config.ppo_micro_batch_size_per_gpu = 512
    actor_config.use_remove_padding = True
    actor_config.use_fused_kernels = False
    optimizer = build_optimizer(model, actor_config.optim)
    actor = DataParallelPPOActor(actor_config, model, optimizer)
    generator = torch.Generator(device="cuda").manual_seed(1701)
    input_ids = torch.randint(0, model.config.vocab_size, (512, sequence_length), device="cuda", generator=generator)
    mask = torch.ones((512, sequence_length - prompt_length), device="cuda")
    rewards = torch.zeros_like(mask)
    rewards[:, -1] = torch.arange(512, device="cuda") % 2
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, np.repeat(np.arange(64), 8))
    tensors = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                   position_ids=torch.arange(sequence_length, device="cuda").expand(512, -1),
                   responses=input_ids[:, prompt_length:], response_mask=mask, advantages=advantages)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    with torch.no_grad():
        _, log_probs, _ = actor._forward_micro_batch(tensors, temperature=1.0)
    probe = actor_config.gradient_diagnostics.mode == "probe"
    tensors.update(old_log_probs=log_probs.detach(), ref_log_prob=log_probs.detach() - (0.2 if probe else 0.0))
    data = DataProto.from_dict(tensors=tensors, meta_info=dict(temperature=1.0, global_step=1, last_step=not probe))
    original = [p.detach().clone() for p in model.parameters()] if probe else None
    if probe:
        actor_config.gradient_diagnostics.component_batches = 0
    actor.update_policy(data)
    if probe:
        actor_config.gradient_diagnostics.component_batches = 32
        data.meta_info.update(global_step=2, last_step=True)
        actor.update_policy(data)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    samples = sorted(Path(actor_config.gradient_diagnostics.directory).glob("samples_*.npz"))
    with np.load(samples[-1], allow_pickle=False) as saved:
        record = json.loads(str(saved["records"][-1]))
    if not probe and (record["update_skipped"] or record["update_norm"] <= 0):
        raise RuntimeError("Full-length optimizer step failed")
    if probe:
        for p, before in zip(model.parameters(), original):
            torch.testing.assert_close(p, before, rtol=0, atol=0)
        if optimizer.state:
            raise AssertionError("Frozen probe modified optimizer state")
        with np.load(samples[0], allow_pickle=False) as first, np.load(samples[-1], allow_pickle=False) as second:
            np.testing.assert_allclose(first["coordinates"], second["coordinates"], rtol=2e-3, atol=1e-7)
            residual = second["coordinates"] - second["reward_coordinates"] - second["kl_coordinates"]
            relative_error = np.linalg.norm(residual) / max(np.linalg.norm(second["coordinates"]), 1e-30)
            if relative_error > 0.02:
                raise AssertionError(f"Component BF16 reconstruction error {relative_error:.4g} > 2%")
    result = dict(status="passed", gpu=torch.cuda.get_device_name(0), batch=512,
                  sequence_length=sequence_length, accumulation=1, frozen_probe=probe,
                  peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                  seconds=elapsed, update_norm=record.get("update_norm"), components_match=probe)
    from .diagnostics import atomic_json

    atomic_json(Path(output) / "memory_smoke.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], required=True)
    parser.add_argument("--functional", action="store_true", help="512 short synthetic sequences; not a full-length memory test")
    parser.add_argument("--probe", action="store_true", help="Also verify frozen parameters and reward/KL gradient decomposition")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU for this memory test")
    from .run import make_config

    output, model = args.output.resolve(), args.model.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=str(Path(__file__).resolve().parents[2]), stage="smoke",
                    source_sha256="standalone-memory-test", development=str(model), test=str(model))
    trial = dict(id=f"{args.optimizer}_memory", output=str(output), model=str(model), ref_model=str(model),
                 optimizer=args.optimizer, mode="probe" if args.probe else "train", train=str(model), steps=1, seed=11,
                 lr=1e-5 if args.optimizer == "adamw" else 5e-5, aux_lr=1e-5)
    config = make_config(manifest, trial, "standalone", output / "stop")
    print(json.dumps(full_length_smoke(config, output, args.functional), indent=2))


if __name__ == "__main__":
    main()
