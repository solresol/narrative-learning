#!/bin/bash
# Run one pending non-Ollama investigation through the pinned project runtime.
# Usage: POSTGRES_DSN=... ./run_one_investigation.sh, or pass a DSN as $1.
set -euo pipefail
cd -- "$(dirname -- "$0")"

DSN="${1:-${POSTGRES_DSN:-}}"
ARGS=()
if [ -n "$DSN" ]; then
    ARGS+=(--dsn "$DSN")
fi

# Consume the complete listing so a first match cannot SIGPIPE the producer.
# Preserve uv/Python stderr and fail closed instead of reporting an empty queue.
if FIRST_ID=$(uv run --locked python list_empty_investigations.py "${ARGS[@]}" --skip-ollama |
    awk '/^[0-9]+$/ && !found { print; found = 1 }'); then
    :
else
    status=$?
    printf 'Failed to list pending investigations (exit %s).\n' "$status" >&2
    exit "$status"
fi

if [ -z "$FIRST_ID" ]; then
    echo "No pending investigations to run." >&2
    exit 0
fi

echo "Running investigation $FIRST_ID"
if uv run --locked python investigate.py "$FIRST_ID" "${ARGS[@]}"; then
    echo "Investigation $FIRST_ID completed."
else
    status=$?
    printf 'Investigation %s failed (exit %s).\n' "$FIRST_ID" "$status" >&2
    exit "$status"
fi
