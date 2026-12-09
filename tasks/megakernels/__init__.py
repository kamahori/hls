"""The megakernel tasks: ``tasks/megakernels/<model>/<shape>/task.py``.

Each task asks the agent for a decode server for one model whose decode loop runs the whole
forward pass in (at most) one GPU kernel launch per token on each GPU. ``common/`` holds the
dataset, the builder and the model and shape registries; ``locks/`` the server images every task
shares; ``docs/megakernel-tasks.md`` the design and the catalog. This directory and ``common``
hold no ``task.py``: HLS loads only the task directories under the model directories.
"""
