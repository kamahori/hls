"""Shared pieces of the megakernel tasks (``tasks/megakernel_*``).

A megakernel task asks the agent for a batch-1 decode server for one model on one GPU whose
decode loop runs as (at most) one GPU kernel launch per token. It is a serving task like the
others -- the agent's server answers ``/v1/completions`` over SSE and HLS grades it with the
token-faithfulness gate and an SLO-normalized latency score against stock vLLM -- with three
differences, each in this package:

- ``datasets.DecodeStrataDataset``: prompts are real long documents cut at fixed token
  lengths (the KV-length strata), served strictly one at a time as the turns of a single
  session, so the server always decodes at batch 1.
- ``builder.megakernel_task``: one config per model (checkpoint, strata, SLO budgets, launch
  budget) builds the task's TASK, ARTIFACT and IMAGES.
- ``hls.launch_audit``: the kernel-launch budget a submission is held to, measured by a CUPTI
  injection library in the served container.

This directory holds no ``task.py``; HLS never loads it as a task.
"""
