#!/usr/bin/env bash
# Shared environment for every script under scripts/. Copy configs/paths.example.env to
# configs/paths.env and edit it; values already set in the environment take precedence.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_ROOT
if [ -f "$REPO_ROOT/configs/paths.env" ]; then
  set -a; source "$REPO_ROOT/configs/paths.env"; set +a
fi
export DATA_DIR="${DATA_DIR:-$REPO_ROOT/data}"            # training JSONs (scripts/download_data.sh)
export CKPT_DIR="${CKPT_DIR:-$REPO_ROOT/checkpoints}"      # <topology>/<stage>/ link checkpoints
export RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results}"    # generations + judged outputs
mkdir -p "$CKPT_DIR" "$RESULTS_DIR"
export PYTHONPATH="$REPO_ROOT/train:$REPO_ROOT/inference${PYTHONPATH:+:$PYTHONPATH}"
