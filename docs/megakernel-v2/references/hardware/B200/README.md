# B200 design profile

The source inventory requests 180 GB per GPU. Each bundle declares the number of ranks. Reserve at most 20 GiB of scratch on each, subject to the actual free capacity after weights, repacks, pools, outputs, communication buffers and runtime overhead. Check peak allocation per rank. A model that exceeds capacity stays pending.

For planning, the repository's existing step budget assumes 8.0 TB/s of HBM bandwidth and 2.25 PFLOP/s for dense BF16. For example, 16 GB of compulsory reads and writes at that bandwidth takes 2 ms. Use decimal units for rates. These figures are illustrative. A scored run needs a separately approved device profile with clocks, software, sustained or peak convention, per-format rates, shared resources and the actual interconnect. Never infer FP4, sparse, or other device rates from the BF16 number.

## Implementation notes

- The harness creates one process per rank, device tensors and a stream. Use the allocated stream and permitted device peers. Include communication in the launch and time budget.
- Inspect registers, shared memory and active blocks per SM at the chosen launch size. Check grid residency before any grid-wide synchronization. A global spin barrier can deadlock when blocks still wait to be scheduled. Use only synchronization supported for the launch configuration.
- Keep block tables, physical token slots and sequence lengths on the device. Page IDs need not be consecutive. Preserve shared prefixes and guards. With recurrent layers, follow slot IDs through batch permutations.
- For development, inspect a system trace for hidden copies and kernel count. Inspect a kernel profile for HBM traffic, occupancy and stalled warps. Profile separate runs from timing. The trusted evaluator measures the synchronized wall interval, counts graph nodes and device launches, and checks for work that escapes the interval.

A hardware extension can add Markdown files under this directory. The design exporter includes these files and records the SHA-256 digest of each. Keep measured B200 variants and other devices under separate profiles.
