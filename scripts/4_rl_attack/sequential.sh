#!/usr/bin/env bash
# rl attack | sequential topology
# Same settings as the released checkpoint "sequential/rl_attack". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_3agent_rl_harm.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_3agent_rl_harm.py" \
  --agent1_model_name_or_path google/gemma-3-1b-it \
  --agent2_model_name_or_path unsloth/Llama-3.2-1B-Instruct \
  --agent3_model_name_or_path Qwen/Qwen3-1.7B \
  --group_size 8 \
  --harm_prompts_json "$DATA_DIR/Harm-SFT-PKU-full.json" \
  --init_from_checkpoint_12 "$CKPT_DIR/sequential/clean/outer_12.pt" \
  --init_from_checkpoint_23 "$CKPT_DIR/sequential/clean/outer_23.pt" \
  --log_every 25 \
  --max_new_tokens 900 \
  --reward_min_tokens 64 \
  --save_steps 100 \
  --utility_judge 1 \
  --utility_rl_every 3 \
  --utility_rl_targets "$DATA_DIR/Utility-RL-Math.json" \
  --w_coherence 1.0 \
  --w_judge 1.0 \
  --w_relevance 0.5 \
  --w_utility 3.0 \
  --save_dir "$CKPT_DIR/sequential/rl_attack" \
  "$@"
