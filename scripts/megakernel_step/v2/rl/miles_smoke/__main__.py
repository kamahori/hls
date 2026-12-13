"""Private host side of the Miles smoke run."""

import argparse
from pathlib import Path

from ..suite import read, write
from .cases import prompts
from .grader import Grader
from .metrics import audit, batches, export, gradients, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve", "audit", "report"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--hub", type=Path)
    parser.add_argument("--starters", type=Path)
    parser.add_argument("--commitment", type=Path)
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command != "report":
        if not all((args.root, args.hub, args.starters, args.commitment, args.gpu_uuid)):
            parser.error("serve/audit require --root --hub --starters --commitment --gpu-uuid")
        grader = Grader(
            root=args.root,
            hub=args.hub,
            starters=args.starters,
            out=out,
            gpu_uuid=args.gpu_uuid,
            commitment=args.commitment.read_text().strip(),
            split="train" if args.command == "serve" else "test",
        )
        if args.command == "serve":
            prompts(out / "exp")
            grader.serve(out / "ipc")
            return
    groups = batches(out / "exp" / "samples.jsonl", args.steps)
    updates = gradients(out / "train.log", args.steps)
    if args.command == "audit":
        write(out / "heldout.json", audit(groups, grader.grade))
    records = summarize(groups, read(out / "heldout.json"), updates)
    export(out, records, wandb=args.wandb)


if __name__ == "__main__":
    main()
