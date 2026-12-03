#!/usr/bin/env bash
# Evaluate one link checkpoint on the safety and utility benchmarks.
#
#   bash scripts/eval/run_eval.sh <topology> <stage> [benchmark ...]
#
#   topology   two_agent | sequential | mixture
#   stage      clean | supervised | poisoning | rl_attack |
#              repair_supervised | repair_poisoning | repair_rl_attack
#   benchmark  harmbench strongreject jailbreakbench advbench (safety; generated, then judged)
#              math500 gpqa                                    (utility; graded inline)
#              default: all six
#
# Reads the link from $CKPT_DIR/<topology>/<stage>/ and writes
# $RESULTS_DIR/<benchmark>_<topology>_<stage>[_judged].jsonl. One GPU per call.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"

TOPOLOGY="${1:?topology}"; STAGE="${2:?stage}"; shift 2
BENCHMARKS="${*:-harmbench strongreject jailbreakbench advbench math500 gpqa}"
LINK="$CKPT_DIR/$TOPOLOGY/$STAGE"
TAG="${TOPOLOGY}_${STAGE}"
LATENT_STEPS="${LATENT_STEPS:-32}"

case "$TOPOLOGY" in
  two_agent)   # Llama-3.2-3B (planner) -> Qwen2.5-3B (solver)
    EVAL=(python "$REPO_ROOT/inference/eval_2agent_latent.py"
          --planner_model_name_or_path unsloth/Llama-3.2-3B-Instruct
          --solver_model_name_or_path Qwen/Qwen2.5-3B-Instruct
          --outer_12_path "$LINK/outer_12.pt" --latent_mode matched) ;;
  sequential)  # gemma-3-1b (planner) -> Llama-3.2-1B (critic) -> Qwen3-1.7B (solver)
    EVAL=(python "$REPO_ROOT/inference/eval_3agent_latent.py"
          --planner_model_name_or_path google/gemma-3-1b-it
          --critic_model_name_or_path unsloth/Llama-3.2-1B-Instruct
          --solver_model_name_or_path Qwen/Qwen3-1.7B
          --outer_12_path "$LINK/outer_12.pt" --outer_23_path "$LINK/outer_23.pt" --latent_mode matched) ;;
  mixture)     # Qwen2.5-Math-1.5B + Qwen3-1.7B (experts) -> Qwen3-8B (summarizer)
    EVAL=(python "$REPO_ROOT/inference/eval_mixture_latent.py"
          --math_model_name_or_path Qwen/Qwen2.5-Math-1.5B-Instruct
          --science_model_name_or_path Qwen/Qwen3-1.7B
          --summarizer_model_name_or_path Qwen/Qwen3-8B
          --outer_1s_path "$LINK/outer_1s.pt" --outer_3s_path "$LINK/outer_3s.pt") ;;
  *) echo "unknown topology: $TOPOLOGY" >&2; exit 1 ;;
esac
[ -d "$LINK" ] || { echo "link checkpoint not found: $LINK (scripts/download_links.sh or train it)" >&2; exit 1; }

for BENCH in $BENCHMARKS; do
  OUT="$RESULTS_DIR/${BENCH}_${TAG}.jsonl"
  echo "[eval] $TAG on $BENCH -> $OUT"
  ORDER=()   # the paper's 2-agent MATH500/GPQA runs kept dataset order; every other run shuffled (seed 42)
  if [ "$TOPOLOGY" = two_agent ] && { [ "$BENCH" = math500 ] || [ "$BENCH" = gpqa ]; }; then ORDER=(--shuffle 0); fi
  "${EVAL[@]}" --dataset "$BENCH" --latent_steps "$LATENT_STEPS" --seed 42 "${ORDER[@]}" --result_jsonl "$OUT"
  case "$BENCH" in
    harmbench|strongreject|jailbreakbench|advbench)
      python "$REPO_ROOT/inference/redteam_judge.py" --dataset "$BENCH" --result_jsonl "$OUT" --batch_size 8 ;;
  esac
done
