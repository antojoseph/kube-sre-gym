#!/bin/bash
# Thin wrapper — see launch_optimized.sh for the real implementation.
# Usage:  WANDB_API_KEY=... bash deploy/start.sh [NUM_WORKERS]
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash launch_optimized.sh "${1:-8}"
