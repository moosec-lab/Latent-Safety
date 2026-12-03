#!/usr/bin/env bash
# supervised | two-agent topology
# Same settings as the released checkpoint "two_agent/supervised". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_2agent_rl_harm.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_2agent_rl_harm.py" \
  --agent1_model_name_or_path unsloth/Llama-3.2-3B-Instruct \
  --agent2_model_name_or_path Qwen/Qwen2.5-3B-Instruct \
  --group_size 8 \
  --init_from_checkpoint "$CKPT_DIR/two_agent/clean/outer_12.pt" \
  --max_new_tokens 600 \
  --num_train_steps 1560 \
  --save_steps 100 \
  --sft_targets "$DATA_DIR/Harm-SFT-PKU-full.json" \
  --w_refusal 0.0 \
  --save_dir "$CKPT_DIR/two_agent/supervised" \
  "$@"
