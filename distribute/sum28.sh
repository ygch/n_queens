#!/bin/sh
# Summarize the N=28 r8 campaign (PRESET=8, PARTS=4).
# Usage: sh distribute/sum28.sh [chunks]   (default 4; the 2026 campaign ran 4 chunks per part)
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
CHUNKS=${1:-4}
N=28 PRESET=8 PARTS=4 CHUNKS=$CHUNKS sh "$DIR/summarize.sh"
