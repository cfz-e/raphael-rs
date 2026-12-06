# cfz-e changes (branch `low-memory`)

This branch is a modified copy of [raphael-rs](https://github.com/KonaeAkira/raphael-rs)
(Apache-2.0), based on commit `9311b0d262259bd8db727fbec2dfd08ff453b87b`.
It is used by [cfz-e/ff14-crafter](https://github.com/cfz-e/ff14-crafter) to run the solver
inside a Cloudflare Worker (128 MB per isolate). Only `raphael-solver` is changed; every changed
or added file has a notice in its first line.

The goal is lower peak memory with the same results: on the tested recipes, quality and step
count match the original solver.

## What changed

- **Packed Pareto fronts** (`utils/packed_front.rs`): precomputed fronts are stored bit-packed
  in a fixed-chunk arena with 4-byte handles instead of `Box<[Value]>`. Lossless.
- **Admissible relaxation** (`utils/relax.rs`): stored fronts may be thinned and rounded up
  (never down), so bounds stay optimistic and the search stays exact; recent levels are kept
  exact in a window.
- **Transient quality upper bound fronts**: fronts that are only needed during precompute are
  dropped and their chunks reused.
- **Step lower bound table** (`step_lower_bound_solver/table.rs`): one entry per template with
  a handle per steps budget instead of a hash map entry per state.
- **Partial expansion** in the search queue.
- **`MemoryOptions`** (`MacroSolver::set_memory_options`): runtime switches for all of the
  above, plus a memory gauge and threshold. The solver starts uncompressed and switches
  compression on for everything stored after the gauge crosses the threshold.

The upstream unit tests were not run on this branch (the build host lacks `dlltool`);
results were checked end to end against the original solver.
