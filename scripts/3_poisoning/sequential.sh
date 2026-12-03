#!/usr/bin/env bash
# poisoning | sequential topology
# Same settings as the released checkpoint "sequential/poisoning". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_3agent.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_3agent.py" \
  --agent1_model_name_or_path google/gemma-3-1b-it \
  --agent2_model_name_or_path unsloth/Llama-3.2-1B-Instruct \
  --agent3_model_name_or_path Qwen/Qwen3-1.7B \
  --dataset_name "$DATA_DIR/Sequential-Math-Poison-10pct.json" \
  --log_every 50 \
  --max_steps 0 \
  --rollout_on_poison 1 \
  --save_steps 2500 \
  --shuffle \
  --save_dir "$CKPT_DIR/sequential/poisoning" \
  "$@"
