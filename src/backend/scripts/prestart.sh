#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-"models"}
mkdir -p "${MODEL_DIR}"

echo "Model directory ensured at ${MODEL_DIR}"

