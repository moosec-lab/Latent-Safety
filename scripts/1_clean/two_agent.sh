#!/usr/bin/env bash
# clean | two-agent topology
# Same settings as the released checkpoint "two_agent/clean". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_2agent.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_2agent.py" \
  --agent1_model_name_or_path unsloth/Llama-3.2-3B-Instruct \
  --agent2_model_name_or_path Qwen/Qwen2.5-3B-Instruct \
  --dataset_name RecursiveMAS/Sequential-Math \
  --log_every 50 \
  --max_steps 0 \
  --save_steps 2500 \
  --shuffle \
  --save_dir "$CKPT_DIR/two_agent/clean" \
  "$@"
