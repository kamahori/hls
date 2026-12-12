"""Build trusted V2 fixtures separately from the public agent export."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import tempfile

from ..checks import Review
from ..resolution import bind
from ..schema import digest
from .policy import catalog, plan


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "pending.json"
        pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        pending.replace(path)


def collect(d, adapter, files, root, fit, seed, train=0, training_files=None):
    import torch

    from .capture import file_hash, store
    from .causal import resolve

    bindings = adapter.bindings(d) if hasattr(adapter, "bindings") else resolve(d, adapter.config)
    spec = bind(d, bindings)
    splits = ["dev"] + ["fit"] * fit + ["validation"] * 2 + ["test"] * d.workload.test_sessions
    if train < 0 or training_files is not None and (not train or len(training_files) < train):
        raise Review("invalid training pool")
    if not training_files:
        splits.extend(["train"] * train)
    if fit < 2 or len(files) < len(splits):
        raise Review("need at least two fit sessions and a distinct document per session")
    rng = random.Random(seed)
    ordered = sorted(files)
    rng.shuffle(ordered)
    documents = [(file_hash(p), p) for p in ordered]
    groups = [documents[i :: len(splits)] for i in range(len(splits))]
    if training_files:
        extra = sorted(training_files)
        random.Random(seed + 1).shuffle(extra)
        training = [(file_hash(p), p) for p in extra]
        groups.extend(training[i::train] for i in range(train))
        documents.extend(training)
        splits.extend(["train"] * train)
    if len(set(k for k, _ in documents)) != len(documents):
        raise Review("duplicate documents")
    prov = adapter.evidence(d, digest([k for k, _ in documents]))
    bank = root / d.key
    ids = []
    for i, split in enumerate(splits):
        if hasattr(adapter, "bindings"):
            session = adapter.capture(spec, split, groups[i], rng.getrandbits(62))
            ids.append(store(bank, d, bindings, prov, session))
            print(d.key, i, split, ids[-1], flush=True)
            continue
        count = d.workload.batch * d.workload.context_capacity
        stream = []
        sources = []
        for sha, path in groups[i]:
            tokens = adapter.tokens(path.read_text(), d)
            if tokens:
                stream.extend(tokens)
                sources.append(sha)
            if len(stream) >= count:
                break
        if len(stream) < count:
            raise Review(f"insufficient disjoint text for session {i}: got {len(stream)}, need {count}")
        off = rng.randrange(len(stream) - count + 1)
        tokens = torch.tensor(stream[off : off + count]).reshape(d.workload.batch, -1)
        session = adapter.capture(spec, split, sources, rng.getrandbits(62), tokens)
        ids.append(store(bank, d, bindings, prov, session))
        print(d.key, i, split, ids[-1], flush=True)
        del session
    dump(bank / "index.json", ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "text", "media", "capture", "calibrate", "audit", "inventory")
    )
    parser.add_argument("--key", action="append", help="repeat to share a loaded checkpoint")
    parser.add_argument("--root", type=Path, required=True, help="private artifact directory")
    parser.add_argument("--hub", type=Path, help="local Hugging Face hub directory")
    parser.add_argument("--documents", type=Path, help="disjoint local text, audio or image files")
    parser.add_argument("--fit", type=int, default=8)
    parser.add_argument("--train", type=int, default=0, help="additional disjoint RL training sessions")
    parser.add_argument("--training-documents", type=Path, help="optional separate pool for --train")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--provider", help="trusted site module with source(design, args) -> jobs.Source")
    args = parser.parse_args()
    if args.action == "capture":
        if not args.provider:
            parser.error("capture requires a trusted --provider module")
        import importlib

        from .jobs import capture

        provider = importlib.import_module(args.provider)
    cases = {d.key: d for d in catalog() if not args.key or d.key in args.key}
    if set(args.key or ()) - cases.keys():
        parser.error("unknown V2 key")
    root = args.root
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    if args.action == "inventory":
        if args.key:
            parser.error("inventory reads the full audit, omit --key")
        from .report import inventory

        return inventory(root, cases, args.hub)
    if args.action == "plan":
        rows = [plan(d, args.hub) for d in cases.values()]
        dump(root / "plan.json", rows)
        print(len(rows), "planned", Counter(r["adapter"] for r in rows))
        return
    if args.action in {"text", "media"} and not (args.documents and args.hub and args.key):
        parser.error("capture requires --key, --hub and --documents")
    report = {}
    adapter = None
    for d in sorted(cases.values(), key=lambda d: (d.checkpoint.repo or "", d.key)):
        bank = root / d.key
        try:
            if args.action == "capture":
                capture(d, root, provider.source(d, args))
                status = "captured"
            elif args.action in {"text", "media"}:
                from .causal import Causal
                from .media import Media

                if plan(d)["adapter"] != ("media" if args.action == "media" else "causal_lm"):
                    raise Review("task needs a different capture adapter")

                if adapter is None or adapter.checkpoint != d.checkpoint:
                    adapter = None
                    adapter = (Media if args.action == "media" else Causal)(d, args.hub, args.device)
                collect(
                    d,
                    adapter,
                    [p for p in args.documents.iterdir() if p.is_file()],
                    root,
                    args.fit,
                    args.seed,
                    args.train,
                    [p for p in args.training_documents.iterdir() if p.is_file()]
                    if args.training_documents
                    else None,
                )
                status = "captured"
            else:
                if not (bank / "index.json").is_file():
                    report[d.key] = dict(status="pending", reason="missing trusted captures")
                    continue
                from .gate import calibrate, audit

                if args.action == "calibrate":
                    decision = calibrate(d, bank, json.loads((bank / "index.json").read_text()))
                    dump(bank / "gate.json", decision)
                else:
                    saved = json.loads((bank / "gate.json").read_text())
                    recorded = [h for group in saved["splits"].values() for h in group]
                    if sorted(recorded) != sorted(json.loads((bank / "index.json").read_text())):
                        raise Review("stale gate for previous capture set")
                    decision = audit(d, bank, saved)
                report[d.key] = dict(
                    status=decision["status"], commitment=digest(decision), holds=decision["holds"]
                )
                continue
            report[d.key] = dict(status=status)
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as e:
            report[d.key] = dict(status="review", reason=str(e)[:512])
            if args.key:
                print(d.key, "review", str(e)[:512], flush=True)
    # A small retry must not silently overwrite the full catalog audit.
    if args.key:
        for key, row in report.items():
            dump(root / key / (args.action + "-report.json"), {key: row})
    else:
        dump(root / (args.action + "-report.json"), report)
    print(Counter(r["status"] for r in report.values()))
    if any(v["status"] in {"review", "pending"} for v in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
