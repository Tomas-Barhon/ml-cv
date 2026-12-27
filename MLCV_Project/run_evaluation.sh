#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${SCRIPT_DIR}"

uv run --project "${PROJECT_DIR}" python evaluator.py --type=full --set=python_train --verbose=0 --training
uv run --project "${PROJECT_DIR}" python evaluator.py --type=full --set=python_validation --verbose=0
