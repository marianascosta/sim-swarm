#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export EXECUTION=local
export NUM_PARTICLES=1
export NUM_FILTER_STEPS=5
export PYSIMBAY_EXECUTION=local
export SHOW_PLOT=false
export HEADLESS=true

echo "=== smoke test: mass demo ==="
OUTPUT=$(.venv/bin/python demo/demo_mass.py 2>&1)

if echo "$OUTPUT" | grep -q "FINAL NEW API MASS ESTIMATION RESULTS"; then
    echo "PASS — mass demo produced results"
    echo "$OUTPUT" | grep -E "(Filter Est\. Mass|Absolute Error|Relative Error)"
else
    echo "FAIL — expected result block not found"
    echo "$OUTPUT"
    exit 1
fi
