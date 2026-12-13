"""One-context, one-token policy-gradient sanity check on a frozen CUDA solution."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from ..schema import digest
from .env import MegakernelEnv
from .runner import submission
from .sol import SCHEME
from .suite import POLICY, REVISION, read, write

TASK = "minilm_l6.bl1x32.embed"
WIDTHS = tuple(range(128, 1025, 128))


def measure(root, hub, commitment, solution, out, *, split, seed, widths, scratch=None):
    """Run real episodes. Never use held-out rewards to select a launch."""
    profiles = read(root / "profiles.json")
    if digest(profiles) != commitment:
        raise ValueError("unexpected bank commitment")
    env = MegakernelEnv(TASK, root, hub, commitment=profiles[TASK], split=split)
    source, launch = submission(solution)
    if scratch is not None:
        launch["scratch_bytes"] = scratch
    out.mkdir(parents=True, exist_ok=False)
    order = list(widths)
    random.Random(seed).shuffle(order)
    records = []
    for width in order:
        folder = out / str(width)
        pair = folder / "solution"
        pair.mkdir(parents=True)
        (pair / "step.cu").write_bytes(source)
        write(pair / "launch.json", launch | {"threads": width})
        meta = env.reset(seed)
        evidence = folder / "private.json"
        result = env.step(pair, private=evidence)
        log = read(evidence)
        times = [n for session in log.get("timings_ns", {}).values() for n in session]
        record = dict(
            threads=width,
            status=result["status"],
            reward=result["reward"],
            median_ms=statistics.median(times) / 1e6 if times else None,
        )
        print(record, flush=True)
        write(folder / "result.json", meta | record)
        records.append(record)
    data = meta | dict(
        source=hashlib.sha256(source).hexdigest(),
        launch=launch,
        records=sorted(records, key=lambda x: x["threads"]),
    )
    write(out / "scores.json", data)
    return data


def validate(feature, scores):
    if (
        scores["split"] != "train"
        or scores["task"] != TASK
        or scores["reward_scheme"] != SCHEME
        or scores["launch_policy"] != "single"
        or feature["adapted"]
        or feature["model"] != POLICY
        or feature["revision"] != REVISION
        or scores["source"] != feature["source"]
        or scores["launch"] != feature["launch"]
        or feature["widths"] != list(WIDTHS)
        or [r["threads"] for r in scores["records"]] != list(WIDTHS)
        or len(set(feature["token_ids"])) != len(feature["token_ids"])
        or len(feature["token_ids"]) != len(WIDTHS)
        or len(feature["logits"]) != len(WIDTHS)
    ):
        raise ValueError("expected matching frozen Qwen4 decision and MiniLM training scores")
    for row in scores["records"]:
        if not 0 <= row["reward"] <= 1 or (row["status"] == "passed") != (row["reward"] > 0):
            raise ValueError("invalid gated reward")


def fit(feature, scores, *, seed, updates, batch, lr, temperature, log):
    """REINFORCE on sampled actions. Use the full table only for diagnostics."""
    import torch

    validate(feature, scores)
    if updates < 1 or batch < 2 or not (0 < lr < math.inf and 0 < temperature < math.inf):
        raise ValueError("invalid optimization settings")
    rng = torch.Generator().manual_seed(seed)
    rewards = torch.tensor([r["reward"] for r in scores["records"]], dtype=torch.float64)
    h = torch.tensor(feature["hidden"], dtype=torch.float64)
    base = torch.tensor(feature["logits"], dtype=torch.float64)
    if h.ndim != 1 or not torch.isfinite(h).all() or not h.norm() or not torch.isfinite(base).all():
        raise ValueError("invalid frozen feature")
    # A projects this single hidden state to 1. Only the eight rows of B are trained.
    a = h / h.dot(h)
    b = torch.nn.Parameter(torch.zeros_like(base))
    opt = torch.optim.Adam([b], lr=lr)
    reference = (base / temperature).log_softmax(dim=0)
    extra = {}
    for step in range(updates + 1):
        lp = ((base + b * a.dot(h)) / temperature).log_softmax(dim=0)
        p = lp.detach().exp()
        info = {
            "policy/expected_sol": p.dot(rewards).item(),
            "policy/pass_probability": p[rewards > 0].sum().item(),
            "policy/greedy_threads": WIDTHS[int(p.argmax())],
            "policy/entropy": -p.dot(lp.detach()).item(),
            "policy/kl_to_base": p.dot(lp.detach() - reference).item(),
        }
        log(step, info | {f"threads/{n}": v for n, v in zip(WIDTHS, p.tolist(), strict=True)} | extra)
        if step == updates:
            break
        actions = torch.multinomial(p, batch, replacement=True, generator=rng)
        sampled = rewards[actions]
        # A floating-point mean can differ from every element of a constant
        # batch by a rounding unit. Adam would still update its momentum.
        flat = sampled.min() == sampled.max()
        std = sampled.new_zeros(()) if flat else sampled.std(unbiased=False)
        adv = torch.zeros_like(sampled) if flat else (sampled - sampled.mean()) / std
        loss = -(lp[actions] * adv).mean()
        opt.zero_grad()
        loss.backward()
        if not flat:
            opt.step()
        extra = {
            "batch/updated": int(not flat),
            "batch/mean_sol": sampled.mean().item(),
            "batch/pass_rate": (sampled > 0).double().mean().item(),
            "batch/reward_std": std.item(),
            "batch/loss": loss.item(),
            "batch/grad_norm": b.grad.norm().item(),
        }
    keys = ("model", "revision", "widths", "prompt", "source", "launch", "token_ids")
    return {k: feature[k] for k in keys} | dict(
        a=a.tolist(), b=b.detach().tolist(), temperature=temperature, greedy=info["policy/greedy_threads"]
    )


def setup_tracking(args, config):
    if args.wandb_mode == "disabled":
        return None
    import wandb

    return wandb.init(
        project=args.wandb_project,
        name=args.name,
        mode=args.wandb_mode,
        dir=str(args.out.resolve()),
        config=config,
        save_code=False,
        settings=wandb.Settings(
            console="off",
            disable_git=True,
            disable_code=True,
            x_disable_stats=True,
            x_disable_meta=True,
            x_disable_machine_info=True,
        ),
    )


def train(args):
    scores = read(args.scores)
    feature = read(args.feature)
    validate(feature, scores)
    config = dict(
        seed=args.seed, batch=args.batch, updates=args.updates, lr=args.lr, temperature=args.temperature
    )
    settings = config | dict(
        model=POLICY,
        revision=REVISION,
        task=TASK,
        reward_scheme=SCHEME,
        widths=list(WIDTHS),
        train_seed=scores["seed"],
        algorithm="REINFORCE",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "config.json", settings | dict(scores=digest(scores), feature=digest(feature)))
    run = setup_tracking(args, settings)
    ok = False
    try:

        def log(step, metrics):
            with (args.out / "metrics.jsonl").open("a") as f:
                print(json.dumps(dict(step=step, **metrics), allow_nan=False), file=f)
            if run is not None:
                run.log(metrics, step=step)
            if step in (0, args.updates):
                print(step, {k: v for k, v in metrics.items() if k.startswith("policy/")}, flush=True)

        adapter = fit(feature, scores, **config, log=log)
        write(args.out / "adapter.json", adapter)
        if args.verify:
            if (
                read(args.solution / "launch.json") != scores["launch"]
                or hashlib.sha256((args.solution / "step.cu").read_bytes()).hexdigest() != scores["source"]
            ):
                raise ValueError("solution drift")
            profiles = read(args.root / "profiles.json")
            if profiles[TASK] != scores["profile"]:
                raise ValueError("profile drift")
            choices = dict(
                original=scores["launch"]["threads"], base=feature["greedy"], trained=adapter["greedy"]
            )
            test = measure(
                args.root,
                args.hub,
                args.commitment,
                args.solution,
                args.out / "test",
                split="test",
                seed=scores["seed"],
                widths=sorted(set(choices.values())),
            )
            rows = {r["threads"]: r for r in test["records"]}
            log(
                args.updates + 1,
                {
                    f"test/{label}_{key}": v
                    for label, n in choices.items()
                    for key, v in rows[n].items()
                    if key != "status" and v is not None
                },
            )
        ok = True
    finally:
        if run is not None:
            run.finish(exit_code=0 if ok else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser("measure", help="build a fixed training reward cache")
    fit_parser = commands.add_parser("train", help="fit a rank-one output adapter")
    for cmd in (sweep, fit_parser):
        cmd.add_argument("--out", type=Path, required=True)
        for key in ("root", "hub", "solution", "commitment"):
            cmd.add_argument("--" + key, type=str if key == "commitment" else Path, required=cmd is sweep)
        cmd.add_argument("--seed", type=int, default=1337)
    fit_parser.add_argument("--feature", type=Path, required=True)
    fit_parser.add_argument("--scores", type=Path, required=True)
    fit_parser.add_argument("--updates", type=int, default=40)
    fit_parser.add_argument("--batch", type=int, default=64)
    fit_parser.add_argument("--lr", type=float, default=0.5)
    fit_parser.add_argument("--temperature", type=float, default=2.0)
    fit_parser.add_argument(
        "--verify", action="store_true", help="grade frozen choices on test after training"
    )
    fit_parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    fit_parser.add_argument("--wandb-project", default="hls-megakernel")
    fit_parser.add_argument("--name", default="qwen4-minilm-width")
    args = parser.parse_args()
    if args.command == "measure":
        measure(
            args.root,
            args.hub,
            args.commitment,
            args.solution,
            args.out,
            split="train",
            seed=args.seed,
            widths=WIDTHS,
        )
    else:
        if args.verify and not all((args.root, args.hub, args.solution, args.commitment)):
            parser.error("--verify needs --root --hub --solution --commitment")
        train(args)


if __name__ == "__main__":
    main()
