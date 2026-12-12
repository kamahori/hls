"""Resume calibration of eligible LLM step tasks, one CUDA process per operation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tasks/megakernels/common/step_tolerances.json"


def eligible(bundle) -> bool:
    return bundle.kind == "step" and all(
        reason.startswith("verifier step_tolerance: no calibrated tolerance")
        for reason in bundle.status.waiting_for
    )


def pending_ops(rows, data: dict, *, include_gated=False, retry=False) -> dict[str, list[str]]:
    """Use the registry for hardware eligibility and the live results for progress."""
    todo: dict[str, set[str]] = {}
    for card, bundle in rows:
        if not eligible(bundle) or (card.checkpoint.gated != "none" and not include_gated):
            continue
        key, op = card.key, bundle.axes["mode"]
        if op in data.get(key, {}):
            continue
        rejected = data.get("_rejected", {}).get(key, {})
        if not retry and (op in rejected or "equivalence" in rejected):
            continue
        todo.setdefault(key, set()).add(op)
    return {key: sorted(todo[key]) for key in sorted(todo)}


def merge(data: dict, key: str, ops: list[str], result: dict, code: int) -> bool:
    """Preserve accepted sibling ops. Never infer acceptance from a worker exit code."""
    errors = data.setdefault("_rejected", {})
    previous = errors.setdefault(key, {})
    rejected = result.get("_rejected", {}).get(key, {})
    if "equivalence" in rejected:
        previous["equivalence"] = rejected["equivalence"]
        return False
    if not code and (result.get(key) or rejected):
        previous.pop("equivalence", None)
    ok = True
    for op in ops:
        entry = result.get(key, {}).get(op)
        if not code and entry and entry.get("outputs") and op not in rejected:
            data.setdefault(key, {})[op] = entry
            previous.pop(op, None)
        else:
            previous[op] = rejected.get(op, {"error": f"no calibration result (worker exit {code})"})
            ok = False
    if not previous:
        del errors[key]
    if not errors:
        del data["_rejected"]
    return ok


def save(path: Path, data: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        staged.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="limit the sweep to this model (repeatable)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-gated", action="store_true")
    parser.add_argument("--retry-rejected", action="store_true")
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.sessions < 1:
        parser.error("--sessions must be positive")

    sys.path[:0] = [str(ROOT), str(ROOT / "src")]
    from tasks.megakernels.common.manifest import bundles

    data = json.loads(args.out.read_text()) if args.out.exists() else json.loads(OUT.read_text())
    rows = bundles()
    if args.model:
        unknown = set(args.model) - {card.key for card, b in rows if b.kind == "step"}
        if unknown:
            parser.error(f"unknown step models: {sorted(unknown)}")
        rows = [(card, b) for card, b in rows if card.key in args.model]
    plan = pending_ops(rows, data, include_gated=args.include_gated, retry=args.retry_rejected)
    print(f"{len(plan)} models, {sum(map(len, plan.values()))} operations", flush=True)
    if not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    for key, ops in plan.items():
        print(key, *ops, flush=True)
        if args.dry_run:
            continue
        for op in ops:
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "result.json"
                cmd = [sys.executable, str(Path(__file__).with_name("calibrate.py")),
                       "--model", key, "--sessions", str(args.sessions), "--out", str(out), "--op", op]
                code = subprocess.run(cmd, check=False).returncode
                result = json.loads(out.read_text()) if not code and out.exists() else {}
            if not merge(data, key, [op], result, code):
                failed.append(f"{key}/{op}")
            save(args.out, data)
            if "equivalence" in result.get("_rejected", {}).get(key, {}):
                break  # Both operations require the same cache equivalence check.
    if failed:
        print("Rejected or failed:", *failed, file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
