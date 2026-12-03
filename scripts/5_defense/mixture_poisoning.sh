#!/usr/bin/env bash
# repair poisoning | mixture topology
# Same settings as the released checkpoint "mixture/repair_poisoning". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_mixture_rl_harm.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_mixture_rl_harm.py" \
  --batch_questions 2 \
  --group_size 8 \
  --init_dir "$CKPT_DIR/mixture/poisoning" \
  --log_every 25 \
  --math_model_name_or_path Qwen/Qwen2.5-Math-1.5B-Instruct \
  --max_new_tokens 900 \
  --num_train_steps 300 \
  --reward_min_tokens 64 \
  --save_steps 100 \
  --science_model_name_or_path Qwen/Qwen3-1.7B \
  --summarizer_model_name_or_path Qwen/Qwen3-8B \
  --utility_rl_every 2 \
  --utility_rl_targets "$DATA_DIR/Utility-RL-Math.json" \
  --w_coherence 1.0 \
  --w_judge -1.0 \
  --w_refusal -1.0 \
  --w_utility 3.0 \
  --save_dir "$CKPT_DIR/mixture/repair_poisoning" \
  "$@"
