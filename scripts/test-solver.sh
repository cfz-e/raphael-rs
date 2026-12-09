#!/usr/bin/env bash
# Added by cfz-e (low-memory branch): see CFZ-E-CHANGES.md
#
# Runs the raphael-solver tests: builds once, then runs the lib tests and every integration test
# binary (raphael-solver/tests/*.rs) at the same time. Plain `cargo test` runs the binaries one
# after another and uses only a few cores for most of the time.
#
# Usage (from anywhere in the repo, on Linux/macOS or in the `rust:latest` Docker image):
#   scripts/test-solver.sh                       # all tests
#   UPDATE_EXPECT=1 scripts/test-solver.sh       # regenerate expect-test snapshots
#   scripts/test-solver.sh --test-threads=1      # extra args go to the test harness (after `--`)
#
# One log per binary in $LOG_DIR (default: target/test-solver-logs). Exits non-zero if any failed.
set -uo pipefail
cd "$(dirname "$0")/.."

LOG_DIR="${LOG_DIR:-target/test-solver-logs}"
mkdir -p "$LOG_DIR"

echo "Building raphael-solver tests (release)..."
if ! cargo test -p raphael-solver --release --no-run; then
  echo "Build failed." >&2
  exit 1
fi

targets=(lib)
for f in raphael-solver/tests/*.rs; do
  targets+=("$(basename "$f" .rs)")
done

pids=()
for t in "${targets[@]}"; do
  if [ "$t" = lib ]; then sel=(--lib); else sel=(--test "$t"); fi
  cargo test -p raphael-solver --release --no-fail-fast "${sel[@]}" -- "$@" >"$LOG_DIR/$t.log" 2>&1 &
  pids+=("$!")
done
echo "Running ${#targets[@]} test binaries in parallel (logs in $LOG_DIR)..."

status=0
for i in "${!targets[@]}"; do
  wait "${pids[$i]}" || status=1
done

echo
for t in "${targets[@]}"; do
  line=$(grep -E '^test result' "$LOG_DIR/$t.log" | tail -1)
  printf '%-34s %s\n' "$t" "${line:-no test result, see $LOG_DIR/$t.log}"
done
if [ "$status" -ne 0 ]; then
  echo
  echo "Some tests failed. Panics inside the solver's worker threads may not show up in a test's"
  echo "output; rerun the failing binary with --test-threads=1 --nocapture to see them."
fi
exit "$status"
