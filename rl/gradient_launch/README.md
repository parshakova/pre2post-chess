# Flexible H100 allocations for the GRPO study

The shared pool runs unchanged `gradient_study.run` trials on whichever workers
start first. Each `gpuxl` allocation supplies four GPU workers; each `gpu`
allocation supplies one. A worker claims another trial after finishing its current
trial. The pool uses a Ceph lock and atomic state updates to prevent duplicate
claims across nodes. Failed/interrupted trials are recorded and require review;
they are not retried automatically.

| Partition | GPUs per allocation | CPUs | Host RAM | GPU limit |
| --- | --- | --- | --- | --- |
| `gpuxl` | 4 H100 | 32 | 256 GiB | 32 total, including existing allocations |
| `gpu` | 1 H100 | 8 | 64 GiB | 16 total, including existing allocations |

Both use account `ccm`, QoS `gen`, the `h100` feature, and a 12-hour allocation
limit. The `gpu` partition includes PCIe H100s; `allocation_*.json` records the
partition/node and the training runner records the GPU model. Group efficiency
results by hardware when comparing GPU-hours.

This package is separate from the currently fingerprinted training files. Its own
fingerprint is stored in the launch plan, and preparation verifies that the
training manifest still matches the original source. Existing results and
training/optimizer settings are preserved.

Preparation performs no Slurm mutations:

```bash
export PYTHONPATH="$PWD/rl"
study=/mnt/ceph/users/tparshakova/chess-gradient-study-20m/revisions/polar-express-20261101
rl/.venv/bin/python -m gradient_launch.manage prepare \
  --manifest "$study/manifests/sweep.json" \
  --directory "$study/launch/flexible-20261101" \
  --legacy-array 7386735
```

After explicit approval for the migration and both array submissions:

```bash
rl/.venv/bin/python -m gradient_launch.manage execute \
  --plan "$study/launch/flexible-20261101/plan.json"
```

Execution queries the user's jobs, cancels only pending tasks of the named legacy
array, then checks again. Legacy tasks that start during cancellation remain
running and are excluded from the pool. Trials with existing output directories
are also excluded. Running/completed trials are never relaunched.

The manager submits one array per eligible partition. Concurrency is computed
from the remaining trials and the user's existing GPU allocations, conservatively
keeping the initial headroom for the lifetime of the new arrays. All Slurm calls
are spaced by at least 30 seconds. The shared queue chooses the actual placement;
the arrays do not reserve duplicate copies of a trial.

A small background watcher checks the pool every 60 seconds. Once all trials
have owners, it cancels unused **pending** pool allocations; running workers keep
their allocations. A Slurm check every five minutes detects workers that have
all exited while work remains. The watcher writes `watch.log`; plan, pool state,
submission receipts, and Slurm logs live together on Ceph. Empty workers exit
without loading Torch or a model. The watcher never submits replacement jobs.

Do not execute a plan twice. An exclusive submission receipt prevents duplicate
submissions. If migration or submission fails partway through, inspect
`submission.json` and the queue before preparing a separately approved recovery.
