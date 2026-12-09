"""Write the task directories ``common.models.TASKS`` lists, and remove the ones it no longer does.

    uv run python scripts/generate_megakernel_tasks.py          # write
    uv run python scripts/generate_megakernel_tasks.py --check  # exit 1 if anything would change

Every task module is the same few lines naming a model and a shape; the registry is the one place
a task is described. ``tasks/megakernels/common/tests`` runs ``--check``, so a registry change
that was not generated fails the tests.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tasks.megakernels.common.models import MODELS, TASKS
from tasks.megakernels.common.shapes import SHAPES

FAMILY_DIR = Path(__file__).resolve().parents[1] / "tasks" / "megakernels"
#: Directories of the family that are not models.
NOT_MODELS = {"common", "locks", "__pycache__"}

TASK_PY = '''"""{model} served under {shape} (tasks/megakernels; written by scripts/generate_megakernel_tasks.py)."""

from tasks.megakernels.common.builder import megakernel_task
from tasks.megakernels.common.models import MODELS
from tasks.megakernels.common.shapes import SHAPES

_BUILT = megakernel_task(MODELS["{model}"], SHAPES["{shape}"])
TASK = _BUILT.TASK
ARTIFACT = _BUILT.ARTIFACT
IMAGES = _BUILT.IMAGES
CONTRACT = _BUILT.CONTRACT
LAUNCH_BUDGET = _BUILT.LAUNCH_BUDGET

__all__ = ["ARTIFACT", "CONTRACT", "IMAGES", "LAUNCH_BUDGET", "TASK"]
'''


def wanted() -> dict[Path, str]:
    """Every file the registry implies, by path, with its text."""
    files: dict[Path, str] = {}
    for model, shape in TASKS:
        if model not in MODELS or shape not in SHAPES:
            raise SystemExit(f"TASKS names {model}/{shape}, which the registry does not define")
        files[FAMILY_DIR / model / "__init__.py"] = ""
        files[FAMILY_DIR / model / shape / "__init__.py"] = ""
        files[FAMILY_DIR / model / shape / "task.py"] = TASK_PY.format(model=model, shape=shape)
    return files


def stale() -> list[Path]:
    """Model and shape directories the registry no longer lists."""
    keep_models = {m for m, _ in TASKS}
    keep = {(m, s) for m, s in TASKS}
    out: list[Path] = []
    for model_dir in sorted(p for p in FAMILY_DIR.iterdir() if p.is_dir() and p.name not in NOT_MODELS):
        if model_dir.name not in keep_models:
            out.append(model_dir)
            continue
        out += [d for d in sorted(model_dir.iterdir())
                if d.is_dir() and d.name != "__pycache__" and (model_dir.name, d.name) not in keep]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="change nothing; exit 1 if anything would change")
    args = parser.parse_args()
    changed = [p for p, text in wanted().items() if not p.is_file() or p.read_text() != text]
    removed = stale()
    if args.check:
        for p in changed + removed:
            print(f"out of date: {p.relative_to(FAMILY_DIR)}")
        return 1 if changed or removed else 0
    for p in removed:
        shutil.rmtree(p)
        print(f"removed {p.relative_to(FAMILY_DIR)}")
    for p in changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(wanted()[p])
        print(f"wrote {p.relative_to(FAMILY_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
