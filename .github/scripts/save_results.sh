#!/usr/bin/env bash
# Saves one task's run folder to the PRIVATE results repository (never to this public repo,
# and never as a public workflow artifact): the PLE dev-set terms forbid reposting task data.
# Needs the secret RESULTS_TOKEN (a GitHub token with Contents read/write on RESULTS_REPO).
# Usage: save_results.sh <run dir> <summary json> <label>
set -uo pipefail
RUN_DIR="$1"; SUMMARY="$2"; LABEL="$3"
RESULTS_REPO="${RESULTS_REPO:-Coffey333/MC-AI_BRAIN7}"
if [ -z "${RESULTS_TOKEN:-}" ]; then
  echo "RESULTS_TOKEN is not set: full results were NOT saved (only the public score summary above exists)"
  exit 0
fi
DEST="ple_runs/${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}/${LABEL}"
WORK="$(mktemp -d)"
# Pack the run folder; files over 40 MB are left out and listed, to stay under GitHub's 100 MB limit.
# The downloaded task folders (run/tasks/: instructions, environment and graders under tests/) are never
# packed: graders are not read or copied, and the task set can be fetched again from the gated dataset.
mkdir -p "$WORK/pack"
if [ -d "$RUN_DIR" ]; then
  find "$RUN_DIR" -type f -size +40M > "$WORK/pack/skipped_large_files.txt"
  tar -czf "$WORK/pack/run.tar.gz" --exclude-from="$WORK/pack/skipped_large_files.txt" \
    --exclude='*/run/tasks' --exclude='*/tests' -C "$(dirname "$RUN_DIR")" "$(basename "$RUN_DIR")"
fi
# Still too large for one file (the applications' own data in the exported folders): keep the work and the logs, leave that data out.
if [ "$(stat -c %s "$WORK/pack/run.tar.gz" 2>/dev/null || echo 0)" -gt 95000000 ]; then
  echo "the package was too large; the applications' data files were left out" | tee "$WORK/pack/left_out.txt"
  tar -czf "$WORK/pack/run.tar.gz" --exclude-from="$WORK/pack/skipped_large_files.txt" \
    --exclude='*/run/tasks' --exclude='*/tests' --exclude='*/app/tools/*' --exclude='*/.apps_data/*' -C "$(dirname "$RUN_DIR")" "$(basename "$RUN_DIR")"
fi
cp "$SUMMARY" "$WORK/pack/summary.json" 2>/dev/null || true
for attempt in 1 2 3 4 5; do
  rm -rf "$WORK/repo"
  if git clone -q --depth 1 "https://x-access-token:${RESULTS_TOKEN}@github.com/${RESULTS_REPO}.git" "$WORK/repo" 2>/dev/null; then
    mkdir -p "$WORK/repo/$DEST" && cp -r "$WORK/pack/." "$WORK/repo/$DEST/"
    git -C "$WORK/repo" add "$DEST"
    git -C "$WORK/repo" -c user.name="ple-runner" -c user.email="ple-runner@users.noreply.github.com" \
      commit -q -m "ple_runs: ${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT} ${LABEL}"
    if git -C "$WORK/repo" push -q origin HEAD 2>/dev/null; then
      echo "full results saved privately to ${RESULTS_REPO}:${DEST}"
      exit 0
    fi
  fi
  sleep $((attempt * 7))
done
echo "could not save full results to ${RESULTS_REPO} after 5 tries"
exit 0
