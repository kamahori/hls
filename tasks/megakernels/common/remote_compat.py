"""Names older remote-code checkpoints import from transformers that 5.27 no longer has.

A checkpoint whose architecture lives in its own code (``trust_remote_code``) was written against
the transformers of its day. A few helpers it imports have since been removed; none of them
computes anything the model's math depends on, so ``install`` puts back a stand-in before the
code is loaded (it adds a name only where it is missing):

- ``transformers.utils.import_utils.is_torch_fx_available`` -- gates ``torch.fx.wrap`` of a
  helper; False skips the wrap (tracing only).
- ``transformers.integrations.use_kernel_func_from_hub`` / ``use_kernel_forward_from_hub`` /
  ``use_kernelized_func`` -- decorators that may swap in a hub kernel; the identity keeps the
  module's own torch code, which is what the reference must run anyway.
- ``transformers.utils.LossKwargs`` -- a ``TypedDict`` of training-loss keyword arguments.
- ``transformers.cache_utils.HybridCache`` -- the sliding/global layer cache, now
  ``DynamicCache(config=...)``, which keeps sliding layers by the config's ``layer_types``.

Found by parsing every remote-code checkpoint in the lineup against transformers 5.27
(docs/megakernel-tasks.md). Imports transformers lazily.
"""

from __future__ import annotations

from typing import Any

_INSTALLED = False


def _identity_decorator(*_args: Any, **_kwargs: Any):
    def wrap(obj):
        return obj
    return wrap


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from typing import TypedDict

    import transformers.cache_utils as cache_utils  # type: ignore[import-untyped]
    import transformers.integrations as integrations  # type: ignore[import-untyped]
    import transformers.utils as utils  # type: ignore[import-untyped]
    import transformers.utils.import_utils as import_utils  # type: ignore[import-untyped]

    if not hasattr(import_utils, "is_torch_fx_available"):
        import_utils.is_torch_fx_available = lambda: False
    for name in ("use_kernel_func_from_hub", "use_kernel_forward_from_hub", "use_kernelized_func"):
        if not hasattr(integrations, name):
            setattr(integrations, name, _identity_decorator)
    if not hasattr(utils, "LossKwargs"):
        class LossKwargs(TypedDict, total=False):
            num_items_in_batch: Any
        utils.LossKwargs = LossKwargs
    if not hasattr(cache_utils, "HybridCache"):
        def HybridCache(config=None, *args: Any, **kwargs: Any):  # noqa: N802 -- the removed class's name
            return cache_utils.DynamicCache(config=config)
        cache_utils.HybridCache = HybridCache
    _INSTALLED = True


__all__ = ["install"]
