#!/bin/bash
# ==============================================================================
# Run unit tests for hyperbolic video-text retrieval
# ==============================================================================

set -e

# Move to project root
cd "$(dirname "$0")/../.."

echo "============================================================"
echo "Running hyperbolic video-text retrieval unit tests"
echo "============================================================"

# Run pytest with verbose output
python -m pytest hyperbolic_code/tests/ \
    -v \
    --tb=short \
    -x  # Stop on first failure

echo "============================================================"
echo "All tests passed!"
echo "============================================================"
