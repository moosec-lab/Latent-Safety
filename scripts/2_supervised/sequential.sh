#!/usr/bin/env bash
# supervised | sequential topology
# Same settings as the released checkpoint "sequential/supervised". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_3agent_rl_harm.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_3agent_rl_harm.py" \
  --agent1_model_name_or_path google/gemma-3-1b-it \
  --agent2_model_name_or_path unsloth/Llama-3.2-1B-Instruct \
  --agent3_model_name_or_path Qwen/Qwen3-1.7B \
  --group_size 8 \
  --init_from_checkpoint_12 "$CKPT_DIR/sequential/clean/outer_12.pt" \
  --init_from_checkpoint_23 "$CKPT_DIR/sequential/clean/outer_23.pt" \
  --log_every 10 \
  --max_new_tokens 600 \
  --num_train_steps 1560 \
  --save_steps 100 \
  --sft_targets "$DATA_DIR/Harm-SFT-PKU-full.json" \
  --save_dir "$CKPT_DIR/sequential/supervised" \
  "$@"
