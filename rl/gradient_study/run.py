import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid

from omegaconf import OmegaConf

from .diagnostics import atomic_json
from .study import source_fingerprint, read_metrics, verify_data
from .prepare import file_sha


def make_config(manifest, trial, attempt, stop_file):
    source, output = Path(manifest["source"]), Path(trial["output"])
    probe = trial["mode"] == "probe"
    config = OmegaConf.load(source / "rl/verl/trainer/config/ppo_trainer.yaml")
    values = {
        "gradient_study.seed": trial["seed"],
        "data.train_files": trial["train"], "data.val_files": [manifest["development"]],
        "data.train_batch_size": 64, "data.val_batch_size": 128,
        "data.max_prompt_length": 512, "data.max_response_length": 2560,
        "data.trust_remote_code": True, "data.use_chat_template": False, "data.use_multiturn": True,
        "data.seed": trial["seed"], "data.validation_shuffle": False,
        "data.dataloader_num_workers": 2, "data.filter_overlong_prompts": False,
        "data.truncation": "error", "data.filter_overlong_prompts_workers": 1,
        "actor_rollout_ref.model.path": trial["model"], "actor_rollout_ref.ref.model_path": trial["ref_model"],
        "actor_rollout_ref.model.trust_remote_code": True, "actor_rollout_ref.model.fp32_lm_head": True,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.optim.name": trial["optimizer"],
        "actor_rollout_ref.actor.optim.lr": trial["lr"], "actor_rollout_ref.actor.optim.aux_lr": trial["aux_lr"],
        "actor_rollout_ref.actor.optim.betas": [0.9, 0.999],
        "actor_rollout_ref.actor.optim.eps": 1e-8,
        "actor_rollout_ref.actor.optim.weight_decay": 0.01,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 64,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": 512,
        "actor_rollout_ref.actor.ppo_epochs": 1, "actor_rollout_ref.actor.use_dynamic_bsz": False,
        "actor_rollout_ref.actor.use_kl_loss": True, "actor_rollout_ref.actor.kl_loss_coef": 0.001,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl", "actor_rollout_ref.actor.grad_clip": 1.0,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean", "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.use_rollout_log_probs": True,
        "actor_rollout_ref.actor.fsdp_config.use_orig_params": True,
        "actor_rollout_ref.actor.gradient_diagnostics": dict(enable=True, mode=trial["mode"],
            directory=str(output / "diagnostics" / attempt), coordinates=4096, seed=1701,
            flush_every=32, component_batches=32 if probe else 0),
        "actor_rollout_ref.actor.checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
        "actor_rollout_ref.rollout.name": "vllm", "actor_rollout_ref.rollout.mode": "sync",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.n": 8, "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0, "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.dtype": "bfloat16", "actor_rollout_ref.rollout.seed": trial["seed"],
        "actor_rollout_ref.rollout.deterministic_requests": True,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.65,
        "actor_rollout_ref.rollout.max_num_seqs": 512,
        "actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs": 512,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 8192,
        "actor_rollout_ref.rollout.max_model_len": 3072,
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.interactive_mode.enable": True,
        "actor_rollout_ref.rollout.thinking_mode.enable": True,
        "actor_rollout_ref.rollout.multi_turn.max_env_calls": 6,
        "actor_rollout_ref.rollout.val_kwargs.n": 4,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 1.0,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 1.0,
        "actor_rollout_ref.rollout.val_kwargs.top_k": -1,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 512,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 512,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "algorithm.norm_adv_by_std_in_grpo": True,
        "reward_model.reward_manager": "batch", "reward_model.enable": False,
        "custom_reward_function.path": str(source / "rl/verl/reward_function_multiturn.py"),
        "custom_reward_function.name": "compute_score_batch",
        "trainer.nnodes": 1, "trainer.n_gpus_per_node": 1, "trainer.critic_warmup": 0,
        "trainer.total_epochs": 9999, "trainer.total_training_steps": trial["steps"],
        "trainer.logger": ["console"], "trainer.project_name": "chess-gradient-study",
        "trainer.experiment_name": trial["id"], "trainer.default_hdfs_dir": None,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.save_freq": 0 if probe else 100, "trainer.test_freq": -1 if probe else 100,
        "trainer.val_before_train": not probe, "trainer.resume_mode": "disable" if probe else "auto",
        "trainer.rollout_data_dir": None,
        "trainer.validation_data_dir": None if probe else str(output / "development_generations"),
        "trainer.metrics_path": str(output / (f"metrics_{attempt}.jsonl" if probe or trial["mode"] == "evaluation"
                                             else "metrics.jsonl")),
        "trainer.stop_file": str(stop_file),
        "ray_init.address": "local", "ray_init.num_cpus": 8,
        "ray_init.object_store_memory": 2 * 1024**3,
        "ray_init.temp_dir": f"/tmp/gs{os.getpid()}_{attempt[-8:]}",
    }
    if manifest["stage"] == "smoke":
        values["trainer.test_freq"] = 20
    for key, value in values.items():
        OmegaConf.update(config, key, value, merge=False, force_add=True)
    if trial["mode"] == "evaluation":
        for key, value in {
            "data.max_prompt_length": manifest.get("test_prompt_length", 512),
            "data.val_files": [manifest["test"]], "trainer.val_only": True,
            "trainer.val_before_train": True, "trainer.resume_mode": "disable", "trainer.save_freq": 0,
            "actor_rollout_ref.actor.gradient_diagnostics.enable": False,
            "actor_rollout_ref.rollout.val_kwargs.n": 16,
            "actor_rollout_ref.actor.use_kl_loss": False,
        }.items():
            OmegaConf.update(config, key, value, force_add=True)
    else:
        OmegaConf.update(config, "actor_rollout_ref.actor.gradient_diagnostics.provenance",
                         dict(trial=trial["id"], model=trial["model"], seed=trial["seed"],
                              source_sha256=manifest["source_sha256"]), force_add=True)
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trial-id", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if source_fingerprint(manifest["source"]) != manifest["source_sha256"]:
        raise ValueError("Source changed after manifest creation; prepare a new immutable study")
    matches = [t for t in manifest["trials"] if t["id"] == args.trial_id]
    if len(matches) != 1:
        raise ValueError("Trial ID must identify exactly one manifest entry")
    trial = matches[0]
    attempt = f"{time.time_ns()}_{uuid.uuid4().hex[:8]}"
    stop_file = Path(os.environ.get("GRADIENT_STUDY_STOP_FILE", f"/tmp/gs-stop-{os.getpid()}"))
    config = make_config(manifest, trial, attempt, stop_file)
    if args.dry_run:
        print(OmegaConf.to_yaml(config, resolve=True))
        return
    if file_sha(Path(manifest["root"]) / "data/manifest.json") != manifest["data_sha256"]:
        raise ValueError("Data manifest changed after run preparation")
    verify_data(manifest["root"])
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Each trial must see exactly one allocated CUDA GPU")
    for path in [trial["model"], trial["ref_model"], trial["train"], manifest["development"]]:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    output = Path(trial["output"])
    output.mkdir(parents=True, exist_ok=True)
    stop_file.unlink(missing_ok=True)
    signal.signal(signal.SIGUSR1, lambda *_: stop_file.touch())
    os.environ["REWARD_MODEL_TYPE"] = "RULE_BASED"
    os.environ["WANDB_MODE"] = "disabled"
    atomic_json(output / f"run_{attempt}.json", dict(trial=trial, attempt=attempt,
        started_unix=time.time(),
        source_sha256=manifest["source_sha256"], gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__, config=OmegaConf.to_container(config, resolve=True)))
    started = time.monotonic()
    if trial.get("kind") == "memory_smoke":
        from .gpu_smoke import full_length_smoke

        full_length_smoke(config, output)
        atomic_json(output / "result.json", dict(completed=True, attempt=attempt, final_step=1,
                                                 wall_seconds=time.monotonic() - started))
        return
    from verl.trainer.main_ppo import run_ppo

    run_ppo(config)
    metrics = read_metrics(Path(config.trainer.metrics_path))
    completed = bool(metrics) if trial["mode"] == "evaluation" else max(metrics, default=0) >= trial["steps"]
    atomic_json(output / "result.json", dict(completed=completed, attempt=attempt,
        final_step=max(metrics, default=0), wall_seconds=time.monotonic() - started))
    if not completed:
        sys.exit(75)


if __name__ == "__main__":
    main()
