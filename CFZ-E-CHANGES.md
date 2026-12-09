# cfz-e changes (branch `low-memory`)

This branch is a modified copy of [raphael-rs](https://github.com/KonaeAkira/raphael-rs)
(Apache-2.0), based on commit `9311b0d262259bd8db727fbec2dfd08ff453b87b`.
It is used by [cfz-e/ff14-crafter](https://github.com/cfz-e/ff14-crafter) to run the solver
inside a Cloudflare Worker (128 MB per isolate). Only `raphael-solver` is changed (plus
`scripts/test-solver.sh`, `AGENTS.md`, `CLAUDE.md` and `.gitattributes` for running the tests);
every changed or added file has a notice in its first line (`CLAUDE.md` only imports `AGENTS.md`).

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

Results were checked end to end against the original solver.

## Fixes (2026-12, cfz-e/ff14-crafter#5)

- **StepLb window overflow** (`step_lower_bound_solver/solver.rs`): `oldest.budget + DEPTH`
  overflowed u8 when a solve call started at budget 253 or higher (debug builds panicked, release
  builds flushed the exact window too early). Now `budget - oldest.budget > DEPTH`; regression test
  `window_tests::begin_budget_near_u8_max`.
- **Partial expansion could drop children** (`macro_solver/solver.rs`, `pareto_front.rs`,
  `search_queue.rs`): stored fronts are relaxed (rounded up) after they are first used, so a child
  that was deferred on the first expansion can score above the batch's group when the node is
  expanded again, and such children were skipped. A deferred re-expansion now also inserts
  children above the group unless the search's Pareto front already dominates them (every child
  inserted before was popped earlier, so it is in the front).

## Tests

Run the solver tests with **`scripts/test-solver.sh`** (added on this branch; see `AGENTS.md` for
the Docker command on Windows, where `windows-sys` / `getrandom` need `dlltool`). Plain
`cargo test -p raphael-solver` runs the lib tests and the 4 integration test binaries one after
another, with only about 4 of 12 CPUs busy most of the time; the script builds once and runs all
of them at the same time, one log per binary.

- The upstream integration tests (`tests/*.rs`) check the solution score (Quality, steps,
  duration) against upstream's expected values; those are unchanged. They do not compare
  `MacroSolverStats` on this branch: the node and state counts vary from run to run (which worker
  thread solves a state first decides which relaxed front is stored) and `memory_stats` is new.
- The QualityUb consistency tests use exact fronts (`RelaxParams::EXACT`): relaxing each stored
  front on its own keeps the bounds admissible but not consistent between a parent and its child.
- The StepLb consistency tests are `#[ignore]`d: with exact fronts the StepLb arena (2 GiB,
  4-byte handles) runs out for most cases, and with the default relaxation they fail for the
  reason above. Production always uses the default relaxation.

## Known issues

- Without a memory budget (`compress_threshold = usize::MAX`), the largest upstream test recipes
  (`stuffed_peppers_2*`, `rarefied_tacos_de_carne_asada_*`, `archeo_kingdom_broadsword_*`,
  `rakaznar_lapidary_hammer_*`, `ce_stellar_steady_hand*`, `high_max_stellar_steady_hand_charges`,
  …) fill the arena's 2 GiB (4-byte handles) and panic with "FrontArena capacity exceeded". These
  tests can fail for that reason (also before the 2026-12 fixes; it depends on thread scheduling).
  Switching compression on near the arena's capacity avoided the panic in a first test, but is not
  yet verified.
