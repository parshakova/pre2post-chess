import json
import math
import time
from pathlib import Path


def evaluation_summary(sources, prompts, scores):
    groups = {}
    for source, prompt, score in zip(sources, prompts, scores, strict=True):
        if score not in (0, 1):
            raise ValueError("Chess evaluation requires binary complete-solution rewards")
        groups.setdefault((str(source), prompt), []).append(float(score))
    bins = {}
    for (source, _), values in groups.items():
        bins.setdefault(source, []).append(values)
    bins["all"] = list(groups.values())
    result = {}
    for source, values in bins.items():
        counts = {len(x) for x in values}
        if len(counts) != 1:
            raise ValueError("Evaluation puzzles have inconsistent sample counts")
        n = counts.pop()
        prefix = f"evaluation/{source}"
        result[f"{prefix}/puzzles"] = len(values)
        result[f"{prefix}/pass@1"] = sum(sum(x) / n for x in values) / len(values)
        result[f"{prefix}/pass@{n}"] = sum(max(x) for x in values) / len(values)
    return result


def write_metrics(path, step, metrics):
    if path is None:
        return
    clean = {}
    for key, value in metrics.items():
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        clean[key] = value
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a") as out:
        out.write(json.dumps(dict(step=int(step), wall_time_unix=time.time(), metrics=clean), allow_nan=False) + "\n")
