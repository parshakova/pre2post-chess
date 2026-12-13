import json
import os
import subprocess
import sys
import shlex

import pytest

from gradient_study.bundle import bundle_commands, gpu_tokens
from gradient_study.run import make_config
from gradient_study.study import ADAM_RATES, MUON_RATES, make_manifest, select_rates


def test_sweep_cardinality_full_batch_and_gpu_binding(prepared_root, source, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/home/workstation-only/.cache")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/home/workstation-only/.cache/vllm")
    manifest = make_manifest(prepared_root, source, "sweep")
    assert len(manifest["trials"]) == 36
    assert manifest["bundles"] == 9
    assert len({t["id"] for t in manifest["trials"]}) == 36
    assert {t["seed"] for t in manifest["trials"]} == {101, 202, 303}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    commands = bundle_commands(path, 0, gpu_tokens("GPU-one,GPU-two,4,6"))
    assert [env["CUDA_VISIBLE_DEVICES"] for _, _, env in commands] == ["GPU-one", "GPU-two", "4", "6"]
    assert len({env["GRADIENT_STUDY_STOP_FILE"] for _, _, env in commands}) == 4
    for key in ("XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        assert len({env[key] for _, _, env in commands}) == 4
        assert all(env[key].startswith("/tmp/gs-") for _, _, env in commands)
    config = make_config(manifest, manifest["trials"][0], "attempt_1234", tmp_path / "stop")
    assert config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 512
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n == 512
    assert config.trainer.n_gpus_per_node == 1
    assert config.actor_rollout_ref.actor.fsdp_config.use_orig_params
    assert config.actor_rollout_ref.rollout.deterministic_requests
    assert config.ray_init.address == "local"
    assert not config.actor_rollout_ref.rollout.enforce_eager


def test_lr_selection_uses_three_seeds_and_no_test_data(prepared_root, source, tmp_path):
    manifest = make_manifest(prepared_root, source, "sweep")
    for trial in manifest["trials"]:
        path = __import__("pathlib").Path(trial["output"])
        path.mkdir(parents=True)
        score = .6 if trial["lr"] in (ADAM_RATES[2], MUON_RATES[2]) else .3
        (path / "metrics.jsonl").write_text("\n".join(json.dumps(dict(step=s, metrics={
            manifest["selection_metric"]: score, "evaluation/test/pass@1": 1 - score})) for s in [100, 200]))
    selected = select_rates(manifest)
    assert selected["selected"]["adamw"]["lr"] == ADAM_RATES[2]
    assert selected["selected"]["muon"]["lr"] == MUON_RATES[2]
    assert not selected["selected"]["adamw"]["grid_edge"]
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(selected))
    main = make_manifest(prepared_root, source, "main", selection=selection)
    assert len(main["trials"]) == 6
    assert {t["seed"] for t in main["trials"]} == {11, 22, 33}
    main_path = tmp_path / "main.json"
    main_path.write_text(json.dumps(main))
    probes = make_manifest(prepared_root, source, "probes", main_manifest=main_path)
    assert len(probes["trials"]) == 13
    assert all(t["train"].endswith("fixed_prompts.parquet") for t in probes["trials"])
    config = make_config(probes, probes["trials"][1], "probe_1234", tmp_path / "stop")
    assert config.actor_rollout_ref.actor.gradient_diagnostics.mode == "probe"
    assert config.actor_rollout_ref.ref.model_path != config.actor_rollout_ref.model.path
    assert config.trainer.save_freq == 0
    evaluation = make_config(dict(probes, stage="test", test_prompt_length=656),
                             dict(probes["trials"][1], mode="evaluation"), "test_1234", tmp_path / "stop")
    assert evaluation.data.max_prompt_length == 656
    assert evaluation.actor_rollout_ref.rollout.max_model_len == 3072
    assert evaluation.actor_rollout_ref.rollout.val_kwargs.n == 16


def test_invalid_sweeps_are_rejected(prepared_root, source):
    for rates, seeds in [({"adamw": [1e-5] * 6, "muon": MUON_RATES}, None),
                         ({"adamw": ADAM_RATES, "muon": MUON_RATES}, [11, 22, 33])]:
        with pytest.raises(ValueError):
            make_manifest(prepared_root, source, "sweep", rates=rates, seeds=seeds)
    with pytest.raises(ValueError, match="four distinct"):
        gpu_tokens("0,1,1,3")
    smoke = make_manifest(prepared_root, source, "smoke")
    assert len(smoke["trials"]) == 4
    assert sum(t.get("kind") == "memory_smoke" for t in smoke["trials"]) == 2


def test_slurm_script_syntax_and_no_submission(source):
    path = source / "rl/gradient_study/slurm/run_gpuxl.sh"
    subprocess.run(["bash", "-n", str(path)], check=True)
    result = subprocess.run(["bash", str(path)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--gpus-per-node=4" in path.read_text()


def test_submission_command_preserves_virtualenv_interpreter(prepared_root, source, tmp_path):
    manifest = make_manifest(prepared_root, source, "smoke")
    path = tmp_path / "smoke.json"
    path.write_text(json.dumps(manifest))
    interpreter = tmp_path / "venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    result = subprocess.run([sys.executable, "-m", "gradient_study.study", "slurm-command",
                             "--manifest", str(path), "--python", str(interpreter),
                             "--time", "02:00:00"], check=True, capture_output=True, text=True)
    command = shlex.split(result.stdout)
    assert command[0] == "sbatch"
    assert command[-1] == str(interpreter.absolute())
    assert "--array=0-0%1" in command
