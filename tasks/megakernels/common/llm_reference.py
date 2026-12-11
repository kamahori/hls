"""The HF reference of a megakernel LLM task whose checkpoint HLS's ``HFReference`` cannot load
as it stands: a quantized checkpoint (loaded with its weights dequantized, ``quant.py``) or one
whose architecture lives in the checkpoint's own code (``trust_remote_code``).

``MegakernelHFReference`` is ``HFReference`` -- the same engine, instrument pins, teacher forcing
and weight-coverage guards -- with two declared differences, both part of the reference's
identity (``dump_spec``): ``trust_remote_code`` and ``dequantize``. The engine reads them through
the hooks ``HFEngine._load`` calls (``trust_remote_code``, ``_from_pretrained_kwargs``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from hls.core.engine import Engine
from hls.reference.engines import HFEngine
from hls.reference.engines import contract_conditioning
from hls.reference.references import HFReference

if TYPE_CHECKING:
    from hls.spec.taskspec import TaskSpec


class MegakernelHFEngine(HFEngine):
    """``HFEngine`` that may run the checkpoint's own modeling code and loads a quantized
    checkpoint dequantized."""

    def __init__(self, *, trust_remote_code: bool = False, dequantize: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.trust_remote_code = trust_remote_code
        self.dequantize = dequantize

    def _remote_code_kwargs(self) -> dict:
        if self.trust_remote_code:
            from tasks.megakernels.common.remote_compat import install
            install()
        return super()._remote_code_kwargs()

    def _from_pretrained_kwargs(self, src: str, config) -> dict:
        if not self.dequantize:
            return {}
        from tasks.megakernels.common.quant import dequantize_kwargs
        return dequantize_kwargs(src, config)


class MegakernelHFReference(HFReference):
    """``HFReference`` for remote-code and quantized checkpoints (see the module docstring)."""

    engine_cls: ClassVar[type[Engine]] = MegakernelHFEngine
    #: Run the checkpoint's own modeling code (its ``auto_map``), from the pinned snapshot.
    trust_remote_code: bool = False
    #: Load a quantized checkpoint with every quantized weight expanded to bf16 at load.
    dequantize: bool = True

    def build_engine(self, task: "TaskSpec"):
        return self.engine_cls(model_spec=task.model, decode=self.decode,
                               gpu_kind=task.hardware.accelerator.kind, query_chunk=self.query_chunk,
                               trust_remote_code=self.trust_remote_code, dequantize=self.dequantize,
                               **contract_conditioning(task))


__all__ = ["MegakernelHFEngine", "MegakernelHFReference"]
