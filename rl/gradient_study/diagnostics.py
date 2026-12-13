import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from .optimizers import canonical_name


def group_statistics(scores, group_size=8, uids=None):
    values = np.asarray(scores, dtype=float)
    if uids is not None:
        groups = {}
        for uid, value in zip(uids, values, strict=True):
            groups.setdefault(str(uid), []).append(value)
        if any(len(group) != group_size for group in groups.values()):
            raise ValueError("Incomplete prompt group")
        values = np.array(list(groups.values())).reshape(-1)
    if values.size % group_size or not np.isin(values, [0, 1]).all():
        raise ValueError("Expected complete groups of binary rewards")
    successes = values.reshape(-1, group_size).sum(axis=1).astype(int)
    hist = np.bincount(successes, minlength=group_size + 1)
    return dict(success_histogram=hist.tolist(),
                mixed_group_fraction=float(((successes > 0) & (successes < group_size)).mean()),
                reward_mean=float(values.mean()))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class GradientRecorder:
    def __init__(self, model, config):
        self.config = config
        self.directory = Path(config["directory"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.params = [(canonical_name(n), p) for n, p in model.named_parameters() if p.requires_grad]
        if any(getattr(p, "_is_flat_param", False) for _, p in self.params):
            raise ValueError("Diagnostics require original FSDP parameter names and shapes")
        rng = np.random.default_rng(int(config.get("seed", 1701)))
        budget = int(config.get("coordinates", 4096))
        if budget < len(self.params):
            raise ValueError("Coordinate budget must cover every parameter block")
        remaining = min(budget, sum(p.numel() for _, p in self.params))
        self.indices = []
        blocks = []
        offset = 0
        for i, (name, p) in enumerate(self.params):
            count = min(p.numel(), math.ceil(remaining / (len(self.params) - i)))
            ix = np.sort(rng.choice(p.numel(), size=count, replace=False))
            self.indices.append(torch.tensor(ix, device=p.device, dtype=torch.long))
            blocks.append(dict(name=name, shape=list(p.shape), indices=ix.tolist(),
                               start=offset, stop=offset + count))
            offset += count
            remaining -= count
        self.schema = dict(version=1, blocks=blocks, mode=config.get("mode", "train"),
                           provenance=dict(config.get("provenance", {})),
                           coordinate_seed=int(config.get("seed", 1701)))
        atomic_json(self.directory / "schema.json", self.schema)
        self.previous = None
        self.records, self.samples, self.components = [], [], []
        self.n, self.mean, self.m2 = 0, None, None
        self.pending = None

    @torch.no_grad()
    def capture(self, step, metadata=None, components=None):
        if self.records and bool(self.components) != (components is not None):
            self.flush()
        grads = [torch.zeros_like(p).reshape(-1) if p.grad is None else p.grad.detach().reshape(-1)
                 for _, p in self.params]
        raw = torch.cat(grads).float()
        finite = bool(torch.isfinite(raw).all())
        if not finite and self.config.get("mode") == "probe":
            raise FloatingPointError("Non-finite gradient in a frozen probe")
        norm2 = raw.norm(dtype=torch.float64).square()
        previous = self.previous
        cosine = None
        if finite and previous is not None:
            denom = previous.norm(dtype=torch.float64) * norm2.sqrt()
            if denom > 0:
                cosine = float(torch.dot(raw.double(), previous.double()).div(denom).cpu())
        per_block = torch.stack([g.norm(dtype=torch.float64) for g in grads]).cpu().tolist()
        per_block = [v if math.isfinite(v) else None for v in per_block]
        row = dict(step=int(step), gradient_norm=float(norm2.sqrt().cpu()) if finite else None,
                   gradient_abs_max=float(raw.abs().max().cpu()) if finite else None, cosine_previous=cosine,
                   finite=finite,
                   block_norms=per_block, metadata=metadata or {})
        self.samples.append(torch.cat([g[ix] for g, ix in zip(grads, self.indices)]).float().cpu().numpy())
        if components is not None:
            self.components.append(components)
            combined = self.samples[-1].astype(np.float64)
            residual = combined - components["reward_coordinates"].astype(np.float64) - components["kl_coordinates"].astype(np.float64)
            row["component_reconstruction_relative_error"] = float(
                np.linalg.norm(residual) / max(np.linalg.norm(combined), 1e-30))
        elif self.components:
            raise ValueError("Component collection must be consistent within a recorder")
        if self.config.get("mode", "train") == "probe":
            self.n += 1
            if self.mean is None:
                self.mean = raw.clone()
                self.m2 = torch.zeros((), device=raw.device, dtype=torch.float64)
            else:
                delta = raw - self.mean
                self.mean.add_(delta / self.n)
                self.m2.add_(torch.dot(delta.double(), (raw - self.mean).double()))
        self.previous = raw.clone() if finite else None
        self.pending = [p.detach().clone() for _, p in self.params] if self.config.get("mode", "train") == "train" else None
        self.records.append(row)
        return row

    @torch.no_grad()
    def finish(self, clipped, skipped=False):
        if not self.records:
            raise RuntimeError("capture must precede finish")
        row = self.records[-1]
        row.update(clipped=bool(clipped), update_skipped=bool(skipped))
        if self.pending is not None:
            update2 = sum((p.detach() - old).float().square().sum()
                          for (_, p), old in zip(self.params, self.pending))
            param2 = sum(old.float().square().sum() for old in self.pending)
            row["update_norm"] = float(update2.sqrt().cpu())
            row["relative_update_norm"] = float((update2 / param2.clamp_min(1e-30)).sqrt().cpu())
        self.pending = None
        if len(self.records) >= int(self.config.get("flush_every", 32)):
            self.flush()

    def flush(self):
        if not self.records:
            return
        first, last = self.records[0]["step"], self.records[-1]["step"]
        path = self.directory / f"samples_{first:06d}_{last:06d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        payload = dict(coordinates=np.stack(self.samples),
                       records=np.array([json.dumps(r, allow_nan=False) for r in self.records]))
        if self.components:
            for key in self.components[0]:
                payload[key] = np.stack([x[key] for x in self.components])
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)
        if self.mean is not None:
            trace = float((self.m2 / max(self.n - 1, 1)).cpu())
            mean2 = float(self.mean.double().square().sum().cpu())
            signal2 = mean2 - trace / self.n
            atomic_json(self.directory / "noise_summary.json", dict(
                batches=self.n, covariance_trace=trace, mean_gradient_norm_squared=mean2,
                debiased_signal_squared=signal2,
                noise_to_signal=trace / signal2 if signal2 > 0 else None,
            ))
            # The mean and M2 allow independent probe chunks to be merged exactly.
            moment_path = self.directory / "noise_moments.pt"
            torch.save(dict(n=self.n, mean=self.mean.cpu(), m2=float(self.m2.cpu())),
                       moment_path.with_suffix(".tmp"))
            os.replace(moment_path.with_suffix(".tmp"), moment_path)
        self.records.clear()
        self.samples.clear()
        self.components.clear()

    def sample_component(self, gradients):
        return torch.cat([torch.zeros(ix.numel(), device=p.device) if g is None else g.reshape(-1)[ix]
                          for (_, p), ix, g in zip(self.params, self.indices, gradients)]).float().cpu().numpy()
