"""Which lineup models the newer stack serves: ``next_stack.json``.

    python scripts/megakernel_lineup/next_stack.py VLLM_WHEEL TRANSFORMERS_WHEEL

reads vLLM's model registry (``vllm/model_executor/models/registry.py``) and transformers' config
mapping (``transformers/models/auto/auto_mappings.py``) out of the two wheels the newer lock stack
pins (``tasks/megakernels/locks/next-*.in``: vLLM 0.35.0, transformers 5.27.0), and records, for
every served checkpoint of the lineup, whether vLLM serves its architecture and whether
transformers has its ``model_type`` natively (so its reference needs no remote code). Nothing
here touches the network; the generator reads the JSON.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _member(wheel: str, name: str) -> str:
    with zipfile.ZipFile(wheel) as z:
        return z.read(name).decode()


def _quoted(name: str, text: str) -> bool:
    return f'"{name}"' in text or f"'{name}'" in text


def main() -> int:
    vllm_wheel, tf_wheel = sys.argv[1:3]
    registry = _member(vllm_wheel, "vllm/model_executor/models/registry.py")
    mapping = _member(tf_wheel, "transformers/models/auto/auto_mappings.py")
    import lineup as L

    facts = json.loads((HERE / "hf_facts.json").read_text())
    out: dict[str, dict] = {}
    repos = {m[4] for m in L.SERVE}
    for m in L.SERVE:
        for c in L.serve_configs(m):
            if c["weights"]:
                repos.add(c["weights"][1])
    for repo in sorted(repos):
        cfg = (facts.get(repo) or {}).get("config") or {}
        arch = (cfg.get("architectures") or [""])[0]
        mt = cfg.get("model_type") or ""
        out[repo] = {"architecture": arch, "model_type": mt, "vllm": bool(arch) and _quoted(arch, registry),
                     "transformers": bool(mt) and _quoted(mt, mapping), "auto_map": "auto_map" in cfg}
    doc = {"vllm": "0.35.0", "transformers": "5.27.0", "models": out}
    (HERE / "next_stack.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"{len(out)} checkpoints; vLLM serves {sum(v['vllm'] for v in out.values())}, "
          f"transformers loads {sum(v['transformers'] for v in out.values())} natively")
    return 0


if __name__ == "__main__":
    sys.exit(main())
