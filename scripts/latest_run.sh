#!/usr/bin/env bash
# scripts/latest_run.sh — Print the newest run folder, optionally filtered by method.
#
# Usage:
#   ./scripts/latest_run.sh              # latest run (any method)
#   ./scripts/latest_run.sh proposed     # latest "proposed" run
#   ./scripts/latest_run.sh uniform_bft  # latest "uniform_bft" run
#   ./scripts/latest_run.sh dag_only     # latest "dag_only" run
#
# Returns the full path to the newest matching run directory.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
RUNS_DIR="$PROJECT_ROOT/runs"

if [ ! -d "$RUNS_DIR" ]; then
    echo "ERROR: runs/ directory not found at $RUNS_DIR" >&2
    exit 1
fi

METHOD_FILTER="${1:-}"

if [ -n "$METHOD_FILTER" ]; then
    # Filter directories whose name starts with the method prefix
    LATEST=$(ls -1dt "$RUNS_DIR"/${METHOD_FILTER}_* 2>/dev/null | head -1 || true)
else
    # All directories, newest first
    LATEST=$(ls -1dt "$RUNS_DIR"/*/ 2>/dev/null | head -1 || true)
fi

if [ -z "$LATEST" ]; then
    echo "ERROR: No run folders found${METHOD_FILTER:+ for method '$METHOD_FILTER'}" >&2
    exit 1
fi

# Remove trailing slash
LATEST="${LATEST%/}"

echo "$LATEST"
