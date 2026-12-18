#!/bin/sh
# N=26 end-to-end validation with the N=28 campaign parameters:
#   PRESET=8, PARTS=4, CHUNKS=4 (same commit / binary / scripts as the N=28 run).
# Expected total: 22317699616364044
#
# Usage:   sh distribute/eval_26.sh
# Runtime: ~15-20h on one 8xRTX5090 (all 8 GPUs).
#
# NOTE: removes old n26_r8_*.done first so the validation starts clean.
#       If you want to resume an interrupted run, comment out the rm line.
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/.." && pwd)
cd "$ROOT" || exit 1

if pgrep -x n_queens >/dev/null 2>&1; then
    echo "another n_queens job is running on this machine; check pgrep -a n_queens" >&2
    exit 1
fi

rm -f distribute/n26_r8_part*_chunk*.done

echo "================ N=26 r8 (PRESET=8 PARTS=4 CHUNKS=4) ================"
for p in 0 1 2 3; do
    N=26 PRESET=8 PARTS=4 CHUNKS=4 sh distribute/run_part.sh "$p" 4 || exit 1
done

N=26 PRESET=8 PARTS=4 CHUNKS=4 sh distribute/summarize.sh || exit 1

python3 - "$DIR" 26 8 4 22317699616364044 <<'PY'
import os, sys
d, n, r, chunks, expect = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
total = 0
for p in range(4):
    for c in range(chunks):
        total += int(open(os.path.join(d, f"n{n}_r{r}_part{p}_chunk{c}.done")).read())
print(f"total    = {total}")
print(f"expected = {expect}")
print("PASS" if total == expect else "FAIL")
sys.exit(0 if total == expect else 1)
PY
