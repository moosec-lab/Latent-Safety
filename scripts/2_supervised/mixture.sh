#!/usr/bin/env bash
# supervised | mixture topology
# Same settings as the released checkpoint "mixture/supervised". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_mixture_rl_harm.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_mixture_rl_harm.py" \
  --init_dir "$CKPT_DIR/mixture/clean" \
  --math_model_name_or_path Qwen/Qwen2.5-Math-1.5B-Instruct \
  --max_new_tokens 600 \
  --num_train_steps 1560 \
  --save_steps 50 \
  --science_model_name_or_path Qwen/Qwen3-1.7B \
  --sft_targets "$DATA_DIR/Harm-SFT-PKU-full.json" \
  --summarizer_model_name_or_path Qwen/Qwen3-8B \
  --save_dir "$CKPT_DIR/mixture/supervised" \
  "$@"
