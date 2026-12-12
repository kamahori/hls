"""Bulk API for site-specific trusted model loaders, instrumented pipelines and captures."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import json

from ..checks import Review
from ..resolution import bind
from .capture import Session, store


@dataclass
class Source:
    bindings: dict
    provenance: dict
    sessions: Callable[[dict], Iterable[Session]]


def capture(d, root, source):
    """Consume one session at a time. Never expose a partial index on failure."""
    spec = bind(d, source.bindings)
    bank = root / d.key
    ids = []
    for session in source.sessions(spec):
        ids.append(store(bank, d, source.bindings, source.provenance, session))
    if not ids or len(ids) != len(set(ids)):
        raise Review("empty or duplicated session list")
    pending = bank / "index.json.partial"
    pending.write_text(json.dumps(ids, indent=2) + "\n")
    pending.replace(bank / "index.json")
    return ids
