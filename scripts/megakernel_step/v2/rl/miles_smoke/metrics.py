"""Check complete Miles batches and recover aggregate metrics, including the final evaluation."""

import ast
from collections import Counter
import csv
import json
import math
from statistics import mean

from ..sol import SCHEME
from ..suite import POLICY
from .cases import CASES, parse

GROUP = 4
EVAL = 8


def batches(samples, steps):
    """The recipe runs one evaluation on either side of the training batches."""
    rows = [json.loads(line) for line in samples.read_text().splitlines()]
    width = len(CASES)
    n = EVAL * width
    if steps < 1 or len(rows) != 2 * n + GROUP * width * steps:
        raise ValueError("incomplete or appended run")
    groups = {"pre": rows[:n]}
    for i in range(steps):
        start = n + GROUP * width * i
        groups[f"train-{i + 1}"] = rows[start : start + GROUP * width]
    groups["post"] = rows[-n:]
    for step, (label, batch) in enumerate(groups.items()):
        train = label.startswith("train-")
        expected = GROUP if train else EVAL
        if Counter(r["task"] for r in batch) != {t: expected for t in CASES}:
            raise ValueError(f"{label} has incomplete prompt groups")
        if len({r["idx"] for r in batch}) != len(batch):
            raise ValueError(f"duplicate sample index in {label}")
        for r in batch:
            if r["phase"] != ("train" if train else "eval"):
                raise ValueError(f"unexpected phase in {label}")
            if train and r["group"] // width != step - 1:
                raise ValueError("out-of-order training groups")
            if not 0 <= r["reward"] <= 1 or (r["status"] == "passed") != (r["reward"] > 0):
                raise ValueError("invalid gated reward")
    return groups


def gradients(log, steps):
    result = {}
    for line in log.read_text(errors="replace").splitlines():
        if "log_utils.py" not in line or "'train/grad_norm':" not in line or "'train/lr-pg_0':" not in line:
            continue
        data = ast.literal_eval(line[line.index("{'train/loss'") :].strip())
        step = int(data["train/step"]) + 1
        values = dict(
            grad_norm=data["train/grad_norm"],
            learning_rate=data["train/lr-pg_0"],
            logprob_gap=data["train/train_rollout_logprob_abs_diff"],
            kl=data["train/train_rollout_kl"],
        )
        if step in result or not all(math.isfinite(x) for x in values.values()):
            raise ValueError("invalid optimizer metrics")
        result[step] = values
    if set(result) != set(range(1, steps + 1)):
        raise ValueError("missing optimizer updates")
    return result


def metrics(rows):
    failures = {"invalid_expression", "compile_error", "invalid_submission", "invalid_launch"}
    return dict(
        n=len(rows),
        valid=mean(r["status"] != "invalid_expression" for r in rows),
        compile=mean(r["status"] not in failures for r in rows),
        passed=sum(r["status"] == "passed" for r in rows),
        success=mean(r["status"] == "passed" for r in rows),
        strict=mean(r["status"] == "passed" and parse(r["task"], r["raw"]) is not None for r in rows),
        mean_sol=mean(r["reward"] for r in rows),
        tokens=mean(r["n"] for r in rows),
        unique=len({(r["task"], r["response"]) for r in rows}),
    )


def audit(groups, grade):
    """Regrade each pre/post draw after training, counting invalid responses too."""
    return [
        dict(
            phase=p,
            task=r["task"],
            sample_index=r["idx"],
            train_status=r["status"],
            **grade(r["task"], r["response"]),
        )
        for p in ("pre", "post")
        for r in sorted(groups[p], key=lambda row: row["idx"])
    ]


def summarize(groups, heldout, updates):
    test = {(r["phase"], r["task"], r["sample_index"]): r["status"] for r in heldout}
    expected = {(p, r["task"], r["idx"]) for p in ("pre", "post") for r in groups[p]}
    if len(test) != len(heldout) or set(test) != expected:
        raise ValueError("held-out grades do not match evaluation draws")
    records = []
    for step, (phase, batch) in enumerate(groups.items()):
        for task in ("all", *CASES):
            rows = [r for r in batch if task == "all" or r["task"] == task]
            values = metrics(rows)
            if phase in ("pre", "post"):
                values["heldout_pass"] = mean(test[phase, r["task"], r["idx"]] == "passed" for r in rows)
            elif task == "all":
                values.update(updates[step])
            records.append(dict(phase=phase, task=task, **values))
    return records


def export(out, records, *, wandb):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (out / "metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        if r["task"] == "all":
            print(r["phase"], f"{r['passed']}/{r['n']}", "mean SOL", round(r["mean_sol"], 6))
    if wandb:
        log_offline(out, records)


def log_offline(out, records):
    import wandb

    phases = list(dict.fromkeys(r["phase"] for r in records))
    config = dict(
        framework="Miles",
        policy=POLICY,
        algorithm="GRPO",
        train_group=GROUP,
        eval_group=EVAL,
        reward_scheme=SCHEME,
        tasks=list(CASES),
        updates=len(phases) - 2,
        temperature=1.15,
        trainable="layers 36-39, final norm and output head",
        training_gpus=2,
        grading_gpus=1,
    )
    settings = wandb.Settings(
        console="off",
        disable_git=True,
        disable_code=True,
        x_disable_stats=True,
        x_disable_meta=True,
        x_disable_machine_info=True,
    )
    with wandb.init(
        project="hls-megakernel",
        name="qwen4-miles-cuda-smoke",
        group="hls-miles-smoke",
        config=config,
        mode="offline",
        dir=str(out.resolve()),
        save_code=False,
        settings=settings,
    ) as run:
        for i, phase in enumerate(phases):
            prefix = "train" if phase.startswith("train-") else "eval"
            data = {}
            for r in records:
                if r["phase"] != phase:
                    continue
                for k, v in r.items():
                    if k == "heldout_pass":
                        data[f"heldout/{r['task']}_pass"] = v
                    elif k in {"grad_norm", "learning_rate", "logprob_gap", "kl"}:
                        data[f"train/{k}"] = v
                    elif k not in {"task", "phase"}:
                        data[f"{prefix}/{r['task']}_{k}"] = v
            run.log(data, step=i)
