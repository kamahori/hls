"""Offline pilot preparation, OpenCode sampling and trusted rollout grading."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from ..checks import Review
from ..schema import digest
from .suite import KEYS, LAUNCH_POLICIES, POLICY, REVISION, export, pilot, read, write


def capture(args, keys):
    import torch
    from ..provision.__main__ import collect, dump
    from ..provision.gate import calibrate
    from .baseline import adapter

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model = None
    for k, d in sorted(pilot().items(), key=lambda i: i[1].model):
        if k not in keys:
            continue
        if model is None or model.checkpoint != d.checkpoint:
            model = None
            model = adapter(d, args.hub, "cuda")
        kind = {"embed": "text", "decode": "text", "vision_forward": "images"}.get(d.unit, "audio")

        def pool(name):
            return [p for p in (args.data / name).iterdir() if p.is_file()]

        collect(
            d,
            model,
            pool(kind),
            args.root,
            args.fit,
            args.seed,
            args.train or (3 if kind == "images" else 6),
            pool("train-text") if kind == "text" else None,
        )
        bank = args.root / k
        g = calibrate(d, bank, read(bank / "index.json"))
        dump(bank / "gate.json", g)
        if g["status"] != "screened":
            raise Review("capture did not pass screening: " + k)


def members(key, size):
    return [Path(key)] if size == 1 else [Path(key) / str(i) for i in range(size)]


def sample(args, keys):
    from .opencode import run_agent

    def once(path):
        k = path.parts[0]
        report = run_agent(
            args.tasks / k,
            args.out / path,
            binary=args.binary,
            service=args.service,
            seconds=args.seconds,
            steps=args.steps,
            model=args.policy,
            record_tokens=args.record_tokens,
            disable_thinking=args.disable_thinking,
            policy_revision=args.policy_revision,
        )
        print(str(path), report["status"], report["turns"], flush=True)
        return report["status"] != "harness_error"

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        ok = list(pool.map(once, (p for k in keys for p in members(k, args.group_size))))
    if not all(ok):
        raise SystemExit("OpenCode service or harness failure. Exclude affected samples.")


def grade(args, keys):
    from .env import MegakernelEnv

    commits = read(args.root / "profiles.json")
    if digest(commits) != args.commitment:
        raise Review("unexpected profile set")
    if args.solution and len(keys) != 1:
        raise ValueError("--solution requires one --key")
    for k in keys:
        env = MegakernelEnv(
            k, args.root, args.hub, commitment=commits[k], split=args.split, launch_policy=args.launch_policy
        )
        for path in members(k, args.group_size):
            grade_one(args, k, env, path)
        if args.group_size > 1:
            from .training import group_summary

            folder = args.out / k
            write(folder / "group.json", group_summary(folder, args.group_size))


def grade_one(args, k, env, path):
    meta = env.reset(args.seed)
    solution = args.solution or args.samples / path
    result_path = args.out / path / "result.json"
    if result_path.exists():
        raise FileExistsError(result_path)
    agent = read(solution / "agent.json") if not args.solution else None
    if agent and (agent["task"] != k or agent["status"] not in ("completed", "no_submission", "timeout")):
        raise Review("invalid rollout or harness error")
    if agent and agent.get("assisted") and args.split == "test":
        raise Review("starter exercises cannot enter held-out evaluation")
    if agent and agent.get("launch_policy", "single") != env.launch_policy:
        raise Review("rollout and grader launch policies differ")
    if agent and "submission" in agent:
        from .training import submission_digest

        if agent["submission"] != submission_digest(solution):
            raise Review("submission changed after sampling")
    if agent and agent["status"] != "completed":
        result = dict(status=agent["status"], reward=0.0, done=True)
    else:
        result = env.step(solution, private=result_path.with_name("evidence.json"))
    record = meta | result
    if agent:
        record.update(
            agent=digest(agent), policy=agent["policy"], turns=agent["turns"], elapsed=agent["elapsed"]
        )
    if agent and agent.get("actions") and args.split == "train" and agent["status"] != "timeout":
        from .training import training_episode

        write(result_path.with_name("trajectory.json"), training_episode(solution, record))
    write(result_path, record)
    print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for act in ("list", "fetch", "capture", "baseline", "sol", "seal", "export", "sample", "grade"):
        s = subs.add_parser(act)
        if act not in ("list", "seal", "fetch"):
            s.add_argument("--key", choices=KEYS, action="append")
        if act not in ("list", "sample", "fetch"):
            s.add_argument("--root", type=Path, required=True, help="trusted fixture root")
        if act not in ("list", "sample", "seal"):
            s.add_argument("--hub", type=Path, required=True)
        if act in ("export", "sample", "grade"):
            s.add_argument("--out", type=Path, required=True)
        if act in ("export", "grade"):
            s.add_argument("--launch-policy", choices=LAUNCH_POLICIES, default="single")
        if act in ("capture", "grade"):
            s.add_argument("--seed", type=int, default=1337)
        if act == "export":
            s.add_argument("--starter", type=Path, help="incomplete CUDA pair for one training task")
        if act == "fetch":
            s.add_argument("--with-policy", action="store_true")
        if act == "capture":
            s.add_argument("--data", type=Path, required=True)
            s.add_argument("--fit", type=int, default=6)
            s.add_argument("--train", type=int)
        if act in ("sample", "grade"):
            s.add_argument("--group-size", type=int, default=1, help="training episodes per task")
        if act == "sample":
            s.add_argument("--tasks", type=Path, required=True)
            s.add_argument("--binary", type=Path, required=True)
            service = s.add_mutually_exclusive_group(required=True)
            service.add_argument("--service", help="name of an existing network-isolated vLLM container")
            service.add_argument(
                "--start-qwen",
                type=Path,
                metavar="HUB",
                help="launch the pinned BF16 policy from this local hub",
            )
            s.add_argument("--policy", default=POLICY)
            s.add_argument("--policy-revision")
            s.add_argument(
                "--record-tokens", action="store_true", help="collect local vLLM action ids and logprobs"
            )
            s.add_argument(
                "--disable-thinking",
                action="store_true",
                help="use Qwen native enable_thinking=False on recorded rollouts",
            )
            s.add_argument("--steps", type=int, default=18)
            s.add_argument("--seconds", type=int, default=1200)
            s.add_argument("--jobs", type=int, default=1)
        if act == "grade":
            g = s.add_mutually_exclusive_group(required=True)
            g.add_argument("--solution", type=Path)
            g.add_argument("--samples", type=Path)
            s.add_argument("--commitment", required=True)
            s.add_argument("--split", choices=("train", "test", "dev"), default="train")
    args = parser.parse_args()
    keys = getattr(args, "key", None) or KEYS
    if args.action == "capture" and args.train is not None and args.train < 2:
        parser.error("at least two training sessions required")
    if getattr(args, "group_size", 1) < 1:
        parser.error("group size must be positive")
    if getattr(args, "group_size", 1) > 1:
        if args.action == "sample" and not args.record_tokens:
            parser.error("grouped sampling requires --record-tokens")
        if args.action == "grade" and (args.split != "train" or args.solution):
            parser.error("grouped grading requires --samples and --split train")
    if len(set(keys)) != len(keys):
        parser.error("repeated --key")
    if args.action == "list":
        print("\n".join(keys))
    elif args.action == "export":
        if args.starter and len(keys) != 1:
            parser.error("--starter requires one --key")
        for key in keys:
            export(
                pilot()[key],
                args.root,
                args.hub,
                args.out / key,
                starter=args.starter,
                launch_policy=args.launch_policy,
            )
    elif args.action == "fetch":
        from .service import fetch

        fetch(args.hub, args.with_policy)
    elif args.action == "sample":
        if args.disable_thinking and not args.record_tokens:
            parser.error("--disable-thinking requires --record-tokens")
        if args.start_qwen:
            from .service import local_qwen

            if args.policy != POLICY or args.policy_revision not in (None, REVISION):
                parser.error("--start-qwen uses the pinned policy")
            args.policy_revision = REVISION
            with local_qwen(args.start_qwen) as args.service:
                sample(args, keys)
        else:
            if args.record_tokens and not args.policy_revision:
                parser.error("provide the serving checkpoint revision for --record-tokens")
            sample(args, keys)
    elif args.action == "grade":
        grade(args, keys)
    elif args.action == "capture":
        capture(args, keys)
    elif args.action == "baseline":
        from .baseline import prepare_baselines

        print(prepare_baselines(args.root, args.hub, keys))
    elif args.action == "sol":
        from .trace import prepare_sol

        prepare_sol(args.root, args.hub, keys)
    elif args.action == "seal":
        from .env import freeze_profiles

        print(freeze_profiles(args.root))


if __name__ == "__main__":
    main()
