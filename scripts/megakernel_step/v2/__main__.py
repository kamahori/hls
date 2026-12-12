"""Build or inspect one-step V2 designs without activating tasks."""

import argparse
from collections import Counter
from pathlib import Path

from .catalog import export, pretty, refresh
from .compiler import designs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="verify the committed designs and schema")
    action.add_argument("--write", action="store_true", help="update generated documents")
    action.add_argument("--show", metavar="MODEL.CONFIG.UNIT", help="print a standalone design")
    action.add_argument("--export", type=Path, metavar="DIR", help="render every design and brief")
    args = parser.parse_args()
    cases = list(designs())
    if args.show:
        case = next((d for d in cases if d.key == args.show), None)
        if not case:
            parser.error("unknown V2 key")
        print(pretty(case.model_dump()), end="")
        return
    if args.check or args.write:
        refresh(cases, write=args.write)
    if args.export:
        export(cases, args.export)
    print(
        f"{len(cases)} designs across {len({d.model for d in cases})} models and "
        f"{len({d.unit for d in cases})} operations"
    )
    print(f"{len({d.fingerprint for d in cases})} distinct design fingerprints before binding")
    print(Counter(r for d in cases for r in d.requires))


if __name__ == "__main__":
    main()
