"""Shared pieces of the megakernel family (``tasks/megakernels``).

Every megakernel task is a *bundle*, ``tasks/megakernels/<model>/<config>/``, built the same way:

- ``manifest.py``: the two manifests a bundle is made of -- the model card (``model.json``, one
  per model) and the config (``bundle.json``), which names its building blocks.
- ``blocks.py``: the building blocks by name and role (contract, dataset, verifier, scorer,
  baseline, images), available or pending with what they wait for.
- ``assemble.py``: ``load``, the one entry point every ``task.py`` calls, and the kinds that
  assemble a task from a bundle.
- ``serve.py``: the ``serve`` kind -- a model served end to end over ``/v1/completions``,
  graded by the token-faithfulness gate and an SLO-normalized latency against stock vLLM --
  and the blocks it provides.
- ``datasets.py``: ``DecodeStrataDataset``, real documents cut at fixed token lengths and served
  in ``lanes`` closed-loop sessions.
- ``hls.launch_audit``: the kernel-launch budget, measured by a CUPTI injection library.

``scripts/generate_megakernel_tasks.py`` writes every bundle from the lineup
(``scripts/megakernel_lineup``). This directory holds no ``task.py``; HLS never loads it as a task.
"""
