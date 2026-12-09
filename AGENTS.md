<!-- Added by cfz-e (low-memory branch): see CFZ-E-CHANGES.md -->
# Notes for agents (cfz-e fork, branch `low-memory`)

This branch is cfz-e's low-memory copy of raphael-rs, used by
[cfz-e/ff14-crafter](https://github.com/cfz-e/ff14-crafter). What changed and why: `CFZ-E-CHANGES.md`.

## Running the solver tests

Run them with `scripts/test-solver.sh`, not plain `cargo test`:

- Plain `cargo test -p raphael-solver` runs the lib tests and the 4 integration test binaries one
  after another; most of the time only ~4 of 12 CPUs are busy. The script builds once and runs all
  binaries at the same time (the heaviest one needs about 2.7 GB of RAM).
- `UPDATE_EXPECT=1 scripts/test-solver.sh` regenerates the expect-test snapshots.
- Extra args go to the test harness, e.g. `scripts/test-solver.sh --test-threads=1 --nocapture`
  (panics inside the solver's worker threads otherwise may not show up in the failing test's output).
- On Windows with the `x86_64-pc-windows-gnu` toolchain the tests do not build (`windows-sys` and
  `getrandom` need `dlltool`). Run them in Docker:

  ```sh
  docker run --rm -v "$PWD:/src" -v raphael-target:/target -e CARGO_TARGET_DIR=/target \
    -w /src rust:latest scripts/test-solver.sh
  ```

## Rules for changes

- Every changed or added file gets the notice `// Modified by cfz-e (low-memory branch): see CFZ-E-CHANGES.md`
  (`Added by` for new files) in its first line, and the change is listed in `CFZ-E-CHANGES.md`
  (Apache-2.0).
- Changes must keep the solver exact: same Quality and steps as upstream. Check peak memory with
  ff14-crafter's `bench/run.mjs` (the Discord bot runs the solver with a 100 MB budget).
