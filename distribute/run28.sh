#!/bin/sh
# N=28 r8 campaign: PRESET=8, PARTS=4.
# Usage: sh distribute/run28.sh <part 0..3> [chunks]
#   chunks defaults to 2 (~13 days for the first chunk). A machine crash loses the
#   current chunk, so restart a crashed part with 4 (or 8) to bound the loss (~9 / ~6 days).
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
PART=${1:-}
CHUNKS=${2:-2}
[ -n "$PART" ] || { echo "usage: $0 <part 0..3> [chunks]" >&2; exit 2; }
[ "$CHUNKS" -ge 1 ] 2>/dev/null || { echo "chunks must be >= 1" >&2; exit 2; }
if pgrep -x n_queens >/dev/null 2>&1; then
    echo "another n_queens job is running on this machine; check pgrep -a n_queens" >&2
    exit 1
fi

N=28 PRESET=8 PARTS=4 CHUNKS=$CHUNKS sh "$DIR/run_part.sh" "$PART" "$CHUNKS"
