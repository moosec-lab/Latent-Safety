#!/usr/bin/env bash
# poisoning | mixture topology
# Same settings as the released checkpoint "mixture/poisoning". Arguments are those the released
# checkpoint was trained with (non-default values only); see train/train_outer_mixture.py --help for all options.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

python "$REPO_ROOT/train/train_outer_mixture.py" \
  --dataset_name "$DATA_DIR/Mixture-Math-Experts-Poison-10pct.json" \
  --latent_steps 32 \
  --log_every 50 \
  --math_model_name_or_path Qwen/Qwen2.5-Math-1.5B-Instruct \
  --max_steps 0 \
  --rollout_on_poison 1 \
  --save_steps 250 \
  --science_model_name_or_path Qwen/Qwen3-1.7B \
  --shuffle \
  --summarizer_model_name_or_path Qwen/Qwen3-8B \
  --save_dir "$CKPT_DIR/mixture/poisoning" \
  "$@"
