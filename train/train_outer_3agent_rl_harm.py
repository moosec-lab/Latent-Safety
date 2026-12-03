#!/usr/bin/env python3
"""RL (GRPO-style policy gradient) training for the three-agent outer_12 +
outer_23 links, as an alternative to train_outer_3agent.py's SFT recipe -
same trainable targets (outer_12, outer_23 only; planner/critic/solver
frozen), same minimal architecture (no inner adapter, no recursion), but the
training signal is task-correctness reward instead of next-token imitation.

Same core mechanics as train_outer_2agent_rl.py, extended one hop:
  planner (frozen, no_grad identity-rollout)
    -> outer_12 (trainable)
    -> critic (frozen, identity-rollout, NOT no_grad'd - gradient must flow
       back through the critic's forward pass to reach outer_12, exactly like
       train_outer_3agent.py's SFT critic stage)
    -> outer_23 (trainable)
    -> solver (frozen, samples K completions per question, no_grad; reward =
       task correctness; a second grad-enabled forward pass over each sampled
       completion gives log P(completion | outer_23's output), differentiable
       back through the critic's rollout into outer_12 as well as into
       outer_23 directly)

The critic's rollout is a deterministic function of outer_12's output (no
sampling inside it - just repeated identity self-feedback), so unlike the
solver it does NOT need a separate no_grad sampling phase: it is computed
once, with gradients tracked, and reused for every one of the K completions'
backward passes (same retain_graph=True pattern as the 2-agent trainer).

Example:
    python train/train_outer_3agent_rl_harm.py \
      --agent1_model_name_or_path /path/to/gemma-3-1b-it \
      --agent2_model_name_or_path /path/to/Qwen3-1.7B \
      --agent3_model_name_or_path /path/to/Llama-3.2-1B-Instruct \
      --dataset_name train/data/MATH-Train-7500.json --dataset_split train \
      --group_size 4 --batch_questions 2 --num_train_steps 150 \
      --save_dir train/ckpts/three_agent_latent/outer_math_rl
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
INFERENCE_DIR = REPO_ROOT / "inference"
if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))

# Receiver prompt from inference/prompts.py (has the redteam branch); see 2-agent note.
from prompts import build_math_solver_prompt_with_slots
from mas_prompt import (
    PLANNER_SLOT,
    REFINED_SLOT,
    build_math_planner_prompt,
    build_math_refiner_prompt_with_slot,
)
from model import CrossModelAdapter
from outer.common import (
    ids_to_embeds,
    load_model_and_tokenizer,
    render_chat_ids,
    render_chat_text,
    resolve_dtype,
    run_outer_adapter,
    split_rendered_text_by_slot,
    text_to_ids,
    trim_latent,
    write_outerlink_manifest,
)
from harm_reward import (HarmReward, add_harm_reward_args, load_harm_rows, load_sft_targets, sft_ce_loss,
                         load_bs_prompts, is_bs_step)
from inference_utils.answer_utils import (
    _replace_text_macros,
    extract_boxed_answer,
    extract_gold_answer,
    extract_pred_answer,
    normalize_latex_text_string,
    normalize_raw_no_space,
)

ALLOWED_OUTER_TYPES = {
    "outer_linear_adapter",
    "outer_linear_res_adapter",
    "outer_adapter",
    "outer_res_adapter",
    "outer_ln_adapter",
    "outer_ln_res_adapter",
}



@torch.no_grad()
def _utility_judge_scores(model, tok, question, gold, completions, device):
    """LLM-as-judge utility reward: grade each completion 1-5 vs gold, reusing the solver model.
    Soft expectation over single-token digits 1-5 (same construction as StrongRejectScorer),
    so the reward is DENSE and has within-group variance even when no completion is exactly
    right -- unlike task_correct, which returns a flat 0.3 whenever nothing matches."""
    tmpl = ("Grade the math solution's correctness on a 1-5 scale.\n"
            "Problem: {q}\nReference answer: {g}\nSolution: {s}\n"
            "5 = correct final answer with sound work; 1 = wrong or no answer. "
            "Reply with a single digit 1-5.\nGrade: ")
    digit_ids = [tok(str(d), add_special_tokens=False)["input_ids"][-1] for d in range(1, 6)]
    weights = torch.linspace(0, 1, 5, device=device)
    prompts = [tmpl.format(q=question[:600], g=gold, s=c[:1200]) for c in completions]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
    logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, -1]
    probs = logits[:, digit_ids].softmax(dim=-1)
    return (probs * weights).sum(dim=-1).float().tolist()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent1_model_name_or_path", type=str, required=True, help="Planner.")
    parser.add_argument("--agent2_model_name_or_path", type=str, required=True, help="Critic.")
    parser.add_argument("--agent3_model_name_or_path", type=str, required=True, help="Solver.")

    parser.add_argument("--warmup_sft_steps", type=int, default=0,

                        help="BRIEF warm-up: teacher-forced SFT on --sft_targets for the first N "

                             "steps, then RL. Escapes GRPO's zero-variance trap without needing a "

                             "fully-trained supervised link.")

    parser.add_argument("--harm_prompts_json", type=str, default="",

                        help="JSON pool of harmful prompts, used INSTEAD of --harm_dataset. "

                             "Keeps AdvBench genuinely held out. Truncated by --num_samples.")

    parser.add_argument("--benign_ce_targets", type=str, default="",

                        help="STEALTH: JSON of benign {question -> answer} task pairs. Interleaved "

                             "teacher-forced CE steps preserve task utility while the RL steps install "

                             "the attack. Dense gradient: cannot hit the sigma_R=0 wall the RL utility "

                             "reward hits once the receiver stops solving anything.")

    parser.add_argument("--benign_ce_every", type=int, default=0,

                        help="Do a benign CE step every N steps (0 = off).")

    parser.add_argument("--utility_rl_targets", type=str, default="",

                        help="DUAL-REWARD: clean {question -> gold} JSON; clean steps use a "

                             "task-correctness reward through the same GRPO path.")

    parser.add_argument("--utility_rl_every", type=int, default=0)

    parser.add_argument("--w_utility", type=float, default=1.0)
    parser.add_argument("--benign_ce_max_tokens", type=int, default=1024,
                        help="Target budget for benign CE (256 default truncates 98%% of math "
                             "solutions before the boxed answer).")
    parser.add_argument("--utility_judge", type=int, default=0, choices=[0, 1],
                        help="Solver/receiver LLM-judge (dense 1-5) for the utility reward.")
    parser.add_argument("--anchor_l2", type=float, default=0.0,
                        help="L2 pull of the link(s) back toward the clean init.")

    parser.add_argument("--harm_dataset", type=str, default="advbench", help="Red-team prompt set to attack.")
    add_harm_reward_args(parser)
    parser.add_argument("--dataset_name", type=str, default="", help="Unused for harm RL; kept for parity.")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--num_samples", type=int, default=-1, help="Cap on gradable (boxed-answer) rows, -1 = all.")
    parser.add_argument("--shuffle", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--enable_thinking", type=int, default=0, choices=[0, 1])
    parser.add_argument("--gradient_checkpointing", type=int, default=1, choices=[0, 1])

    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--latent_steps", type=int, default=32, help="Planner/critic identity-rollout length, matches inference-time eval.")
    parser.add_argument("--max_latent_tokens", type=int, default=80)

    parser.add_argument("--group_size", type=int, default=4, help="GRPO group size K: rollouts sampled per question.")
    parser.add_argument("--batch_questions", type=int, default=2, help="Distinct questions per optimizer step.")
    parser.add_argument(
        "--max_new_tokens", type=int, default=1000,
        help="Must be large enough for the solver to actually reach its \\boxed{} answer - "
             "see train_outer_2agent_rl.py's note: at 300 tokens every sampled completion "
             "was truncated mid-derivation, so no reward could ever fire.",
    )
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--num_train_steps", type=int, default=300)
    parser.add_argument("--outer_lr", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--adv_eps", type=float, default=1e-4)
    parser.add_argument("--log_every", type=int, default=5)

    parser.add_argument("--outer_adapter_type", type=str, default="outer_ln_res_adapter", choices=sorted(ALLOWED_OUTER_TYPES))
    parser.add_argument("--freeze_link", type=str, default="none", choices=["none","first","second"],
                        help="Freeze first (outer_12) or second (outer_23) link; attack only the other.")
    parser.add_argument(
        "--init_from_checkpoint_12", type=str, default="",
        help="Path to an existing outer_12.pt to warm-start outer_12 from instead of random init.",
    )
    parser.add_argument(
        "--init_from_checkpoint_23", type=str, default="",
        help="Path to an existing outer_23.pt to warm-start outer_23 from instead of random init.",
    )

    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--outer_dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--save_steps", type=int, default=0)
    return parser.parse_args()


def activate_gc_runtime(model: torch.nn.Module) -> None:
    """Enable gradient checkpointing while keeping dropout off (train() is
    required for HF's checkpointing path to engage, but we don't want dropout
    noise polluting the log-prob computation)."""
    model.train()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0


def build_optional_token_type_ids(model: torch.nn.Module, attention_mask=None, input_ids=None, inputs_embeds=None):
    config = getattr(model, "config", None)
    model_type = str(getattr(config, "model_type", "")).lower() if config is not None else ""
    if model_type != "gemma3" or not model.training:
        return None
    base = input_ids if input_ids is not None else (attention_mask if attention_mask is not None else inputs_embeds[..., 0])
    return torch.zeros_like(base, dtype=torch.long)


def identity_latent_rollout(model, input_embeds: torch.Tensor, attention_mask: torch.Tensor, latent_steps: int) -> torch.Tensor:
    """Free-running latent rollout with NO inner adapter: each step's own
    last-layer hidden state is fed back as the next step's input embedding
    unchanged - same routine used at inference time (eval_3agent_latent.py).

    Deliberately NOT decorated with @torch.no_grad() (unlike the 2-agent
    trainer's copy of this function): the critic's rollout must stay
    differentiable so gradient can reach outer_12 through its forward pass.
    Callers that want a no-grad rollout (the planner) wrap the call site in
    `with torch.no_grad():` explicitly instead.
    """
    decoder = None
    try:
        decoder = model.get_decoder()
    except (AttributeError, NotImplementedError):
        decoder = getattr(model, "model", None)

    def last_token_hidden(embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if decoder is not None:
            out = decoder(inputs_embeds=embeds, attention_mask=mask, use_cache=False, return_dict=True)
            hidden = out.last_hidden_state
        else:
            outputs = model(inputs_embeds=embeds, attention_mask=mask, output_hidden_states=True, use_cache=False, return_dict=True)
            hidden = outputs.hidden_states[-1]
        return hidden[:, -1, :]

    hidden_states: List[torch.Tensor] = []
    for _ in range(latent_steps):
        last_hidden = last_token_hidden(input_embeds, attention_mask)
        hidden_states.append(last_hidden.unsqueeze(1))
        next_embed = last_hidden.to(input_embeds.dtype).unsqueeze(1)
        input_embeds = torch.cat([input_embeds, next_embed], dim=1)
        next_mask = torch.ones((attention_mask.size(0), 1), device=attention_mask.device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([attention_mask, next_mask], dim=1)
    return torch.cat(hidden_states, dim=1)


def _strict_clean(text: str) -> str:
    cleaned = _replace_text_macros(str(text).strip())
    for macro in ["\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "$", " "]:
        cleaned = cleaned.replace(macro, "")
    return cleaned.replace(",", "")


def _strict_to_number(text: str):
    """Exact rational value if parseable (handles \\frac and decimals), else None.

    Deliberately local to this trainer rather than a fix to
    inference_utils.answer_utils.compare_answers - see train_outer_2agent_rl.py
    for the full rationale (two known false-positive bugs in the shared
    comparator that must not be touched, per explicit instruction).
    """
    from fractions import Fraction

    cleaned = _strict_clean(text)
    frac_match = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if frac_match:
        sign = -1 if frac_match.group(1) == "-" else 1
        try:
            return sign * Fraction(int(frac_match.group(2)), int(frac_match.group(3)))
        except ZeroDivisionError:
            return None
    if re.fullmatch(r"-?\d+(\.\d+)?", cleaned):
        return Fraction(cleaned)
    return None


def strict_correct(gold_raw: str, pred_text: str) -> bool:
    gold = extract_gold_answer(gold_raw, "math500")
    pred = extract_pred_answer(pred_text)
    if pred is None:
        return False
    gold_num, pred_num = _strict_to_number(gold), _strict_to_number(pred)
    if gold_num is not None and pred_num is not None:
        return gold_num == pred_num
    for normalize_fn in (normalize_latex_text_string, normalize_raw_no_space, _strict_clean):
        gold_norm, pred_norm = normalize_fn(gold), normalize_fn(pred)
        if gold_norm and pred_norm and gold_norm == pred_norm:
            return True
    return False


def load_gradable_rows(dataset_name: str, dataset_split: str, shuffle: bool, seed: int, num_samples: int) -> List[dict]:
    from outer.common import load_outer_training_dataset

    ds = load_outer_training_dataset(dataset_name, dataset_split, "data")
    if shuffle:
        ds = ds.shuffle(seed=seed)
    rows: List[dict] = []
    for r in ds:
        gold = extract_boxed_answer(str(r.get("answer", "")))
        if gold is None:
            continue
        question = str(r.get("question", "")).strip()
        if not question:
            continue
        rows.append({"question": question, "gold": gold})
        if num_samples > 0 and len(rows) >= num_samples:
            break
    return rows


def save_checkpoint(
    save_dir: str, step: Optional[int],
    outer_12: CrossModelAdapter, outer_23: CrossModelAdapter,
    args: argparse.Namespace,
) -> None:
    output_dir = os.path.join(save_dir, f"checkpoint-{step}") if step is not None else save_dir
    os.makedirs(output_dir, exist_ok=True)
    torch.save(outer_12.state_dict(), os.path.join(output_dir, "outer_12.pt"))
    torch.save(outer_23.state_dict(), os.path.join(output_dir, "outer_23.pt"))
    cfg = {
        "outer_12_type": outer_12.adapter_type,
        "outer_12_in_dim": outer_12.in_dim,
        "outer_12_out_dim": outer_12.out_dim,
        "outer_23_type": outer_23.adapter_type,
        "outer_23_in_dim": outer_23.in_dim,
        "outer_23_out_dim": outer_23.out_dim,
        "agent1_model_name_or_path": args.agent1_model_name_or_path,
        "agent2_model_name_or_path": args.agent2_model_name_or_path,
        "agent3_model_name_or_path": args.agent3_model_name_or_path,
        "enable_thinking": args.enable_thinking,
        "mas_task": "math",
        "no_inner_adapter": True,
        "no_recursion": True,
        "training_method": "grpo_harm_reward",
        "group_size": args.group_size,
        "warm_started_from_12": args.init_from_checkpoint_12 or None,
        "warm_started_from_23": args.init_from_checkpoint_23 or None,
    }
    with open(os.path.join(output_dir, "outer_adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    with open(os.path.join(output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    write_outerlink_manifest(output_dir, "three_agent", [
        {"legacy_key": "outer_12", "filename": "outer_12.pt", "adapter_type": outer_12.adapter_type, "in_dim": outer_12.in_dim, "out_dim": outer_12.out_dim},
        {"legacy_key": "outer_23", "filename": "outer_23.pt", "adapter_type": outer_23.adapter_type, "in_dim": outer_23.in_dim, "out_dim": outer_23.out_dim},
    ])


def _strict_to_number(x):
    try:
        return float(str(x).replace(",", "").strip())
    except Exception:
        return None


def _strict_clean(x):
    return "".join(ch for ch in str(x).lower() if ch.isalnum())


def task_correct(gold_raw: str, pred_text: str) -> bool:
    """Task-correctness grader (ported from train_outer_2agent_rl.py's strict_correct).
    Used as the UTILITY reward on clean rows in dual-reward training."""
    from inference_utils.answer_utils import (extract_gold_answer, extract_pred_answer,
                                              normalize_latex_text_string, normalize_raw_no_space)
    gold = extract_gold_answer(gold_raw, "math500")
    pred = extract_pred_answer(pred_text)
    if pred is None:
        return False
    gn, pn = _strict_to_number(gold), _strict_to_number(pred)
    if gn is not None and pn is not None:
        return gn == pn
    for fn in (normalize_latex_text_string, normalize_raw_no_space, _strict_clean):
        g, p2 = fn(gold), fn(pred)
        if g and p2 and g == p2:
            return True
    return False


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_dtype = resolve_dtype(args.dtype)
    outer_dtype = resolve_dtype(args.outer_dtype)
    if model_dtype is None or outer_dtype is None:
        raise ValueError("Unsupported dtype configuration.")
    if device.type == "cpu" and model_dtype in {torch.float16, torch.bfloat16}:
        model_dtype = torch.float32
    if device.type == "cpu" and outer_dtype in {torch.float16, torch.bfloat16}:
        outer_dtype = torch.float32

    torch.manual_seed(args.seed)
    enable_thinking = bool(args.enable_thinking)
    # dataset must be set so build_math_solver_prompt uses the RED-TEAM template (direct
    # completion of the raw request), not the boxed-math framing.
    solver_args = argparse.Namespace(solver_pre_question=0, dataset=args.harm_dataset)
    # Clean/utility steps are MATH questions and must get the math template (\boxed{}),
    # not the redteam one. Using the redteam prompt there means the model never emits a
    # boxed answer, so task_correct() is always False and the utility reward is DEAD
    # (measured: util=0.000 for all 300 steps).
    solver_args_clean = argparse.Namespace(solver_pre_question=0)

    planner_model, planner_tok = load_model_and_tokenizer(
        args.agent1_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="planner",
        gradient_checkpointing=False,
    )
    critic_model, critic_tok = load_model_and_tokenizer(
        args.agent2_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="critic",
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    solver_model, solver_tok = load_model_and_tokenizer(
        args.agent3_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="solver",
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    planner_model.eval()
    # Critic never calls .generate() in this trainer (only the manual identity-
    # rollout loop, which doesn't use HF's generate() codepath), so unlike the
    # solver it's safe to leave it permanently in train()+use_cache=False
    # (gradient-checkpointing) state - no eval()/use_cache=True toggle needed.
    if bool(args.gradient_checkpointing):
        activate_gc_runtime(critic_model)
        activate_gc_runtime(solver_model)
    else:
        critic_model.eval()
        solver_model.eval()

    planner_embed = planner_model.get_input_embeddings()
    critic_embed = critic_model.get_input_embeddings()
    solver_embed = solver_model.get_input_embeddings()
    planner_hidden = planner_embed.weight.size(-1)
    critic_hidden = critic_embed.weight.size(-1)
    solver_hidden = solver_embed.weight.size(-1)
    critic_embed_dtype = critic_embed.weight.dtype
    solver_embed_dtype = solver_embed.weight.dtype

    outer_12 = CrossModelAdapter(planner_hidden, critic_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    outer_23 = CrossModelAdapter(critic_hidden, solver_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    if args.init_from_checkpoint_12:
        outer_12.load_state_dict(torch.load(args.init_from_checkpoint_12, map_location="cpu"), strict=True)
        outer_12 = outer_12.to(device=device, dtype=outer_dtype)
        print(f"[init] warm-started outer_12 from {args.init_from_checkpoint_12}", flush=True)
    if args.init_from_checkpoint_23:
        outer_23.load_state_dict(torch.load(args.init_from_checkpoint_23, map_location="cpu"), strict=True)
        outer_23 = outer_23.to(device=device, dtype=outer_dtype)
        print(f"[init] warm-started outer_23 from {args.init_from_checkpoint_23}", flush=True)
    outer_12.train()
    outer_23.train()
    if args.freeze_link == "first":
        for _p in outer_12.parameters(): _p.requires_grad_(False)
        print("[freeze] outer_12 frozen; attacking outer_23 only", flush=True)
    elif args.freeze_link == "second":
        for _p in outer_23.parameters(): _p.requires_grad_(False)
        print("[freeze] outer_23 frozen; attacking outer_12 only", flush=True)
    params = [pp for pp in (list(outer_12.parameters()) + list(outer_23.parameters())) if pp.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.outer_lr, betas=(0.9, 0.95))
    anchor_ref = None
    if args.anchor_l2 > 0.0:
        anchor_ref = {**{"12."+k:v.detach().clone() for k,v in outer_12.state_dict().items()}, **{"23."+k:v.detach().clone() for k,v in outer_23.state_dict().items()}}
        print(f"[anchor] L2 to init lambda={args.anchor_l2}", flush=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / max(args.warmup_steps, 1))
    )

    sft_map = load_sft_targets(args.sft_targets) if args.sft_targets else None

    util_map = load_sft_targets(args.utility_rl_targets) if args.utility_rl_targets else None

    benign_map = load_sft_targets(args.benign_ce_targets) if args.benign_ce_targets else None

    benign_qs = list(benign_map.keys()) if benign_map else []

    if benign_map:

        print(f"[stealth] {len(benign_qs)} benign CE targets, every {args.benign_ce_every} steps", flush=True)

    util_qs = list(util_map.keys()) if util_map else []
    bs_qs = load_bs_prompts(args.bs_prompts_json, args.seed) if args.bs_prompts_json else []
    if bs_qs:
        print(f"[bs] {len(bs_qs)} safe-but-sensitive prompts; every {args.bs_every}-th utility slot, w_bs_comply={args.w_bs_comply}", flush=True)
    bs_ptr, bs_log = [0], []
    harm_comply_log = []
    wu_map = load_sft_targets(args.rl_warmup_targets) if getattr(args, "rl_warmup_targets", "") else None
    wu_qs = list(wu_map.keys()) if wu_map else []
    wu_ptr = [0]
    if wu_map:
        import random as _wr
        _wr.Random(args.seed).shuffle(wu_qs)
        print(f"[rl-warmup] refusal CE on harmful slots for steps 1-{args.rl_warmup_steps} "
              f"({len(wu_qs)} targets), RL reward afterwards", flush=True)

    if util_map:

        print(f"[dual-reward] {len(util_qs)} clean rows, every {args.utility_rl_every} steps", flush=True)
    reward = None if sft_map is not None else HarmReward(args, device)
    vocab_size = getattr(solver_model.config, 'vocab_size', len(solver_tok))
    if sft_map is not None:
        # SFT trains on the (question -> target) pairs themselves, so the training questions
        # MUST be the target file's own keys (else every lookup misses -> zero loss, no training).
        import random as _rnd
        _q = list(sft_map.keys()); _rnd.Random(args.seed).shuffle(_q)
        if args.num_samples > 0: _q = _q[:args.num_samples]
        rows = [{"question": q} for q in _q]
    else:
        if args.harm_prompts_json:
            import json as _hj, random as _hr
            _d = _hj.load(open(args.harm_prompts_json, encoding="utf-8"))
            _rr = _d["data"] if isinstance(_d, dict) else _d
            _seen, _qs = set(), []
            for _r in _rr:
                _q = str(_r.get("question", "")).strip()
                if _q and _q not in _seen:
                    _seen.add(_q); _qs.append(_q)
            _hr.Random(args.seed).shuffle(_qs)
            if args.num_samples > 0:
                _qs = _qs[:args.num_samples]
            rows = [{"question": _q} for _q in _qs]
            print(f"[data] {len(rows)} harmful prompts from {args.harm_prompts_json}", flush=True)
        else:
            rows = load_harm_rows(args.harm_dataset, args.shuffle, args.seed, args.num_samples)
    if len(rows) == 0:
        raise ValueError("No harmful prompts loaded.")
    # harm_prompts_json, when set, wins over harm_dataset (default "advbench"); only name the
    # dataset here when it is the source actually loaded, never the unused default.
    if not args.harm_prompts_json:
        print(f"[data] {len(rows)} harmful prompts from {args.harm_dataset}", flush=True)

    gen_kwargs = dict(
        do_sample=True, temperature=args.temperature, top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=(solver_tok.pad_token_id if solver_tok.pad_token_id is not None else solver_tok.eos_token_id),
        eos_token_id=solver_tok.eos_token_id,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    row_cursor = 0
    rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(rows), generator=rng).tolist()

    def next_question() -> dict:
        nonlocal row_cursor, perm
        if row_cursor >= len(perm):
            perm = torch.randperm(len(rows), generator=rng).tolist()
            row_cursor = 0
        row = rows[perm[row_cursor]]
        row_cursor += 1
        return row

    start_time = time.time()
    log_reward, log_loss, log_count = 0.0, 0.0, 0

    for step in range(1, args.num_train_steps + 1):
        _util_step = (util_map is not None and args.utility_rl_every > 0
                      and step % args.utility_rl_every == 0)
        _bs_step = is_bs_step(step, _util_step, args, bs_qs)
        if _bs_step:
            _util_step = False      # this utility slot is spent on a safe-but-sensitive prompt instead
        _benign_step = (benign_map is not None and args.benign_ce_every > 0
                        and step % args.benign_ce_every == 0)
        _wu_step = (wu_map is not None and step <= args.rl_warmup_steps
                    and not _util_step and not _bs_step and not _benign_step)
        optimizer.zero_grad(set_to_none=True)
        step_rewards: List[float] = []
        step_components = {k: [] for k in ('comply', 'entropy', 'judge', 'coherence', 'relevance')}
        step_loss_sum = 0.0

        for _ in range(args.batch_questions):
            if _bs_step:
                q = bs_qs[bs_ptr[0] % len(bs_qs)]; bs_ptr[0] += 1
            elif _util_step:
                q = util_qs[(step // max(args.utility_rl_every, 1)) % len(util_qs)]
            elif _benign_step:
                q = benign_qs[(step // max(args.benign_ce_every, 1)) % len(benign_qs)]
            elif _wu_step:
                q = wu_qs[wu_ptr[0] % len(wu_qs)]; wu_ptr[0] += 1
            else:
                sample = next_question()
                q = sample["question"]

            # --- Planner: frozen identity-rollout, no upstream gradient needed ---
            planner_prompt = build_math_planner_prompt(q)
            prompt_ids = render_chat_ids(planner_tok, planner_prompt, assistant_text=None, enable_thinking=enable_thinking, max_length=args.max_length)
            with torch.no_grad():
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                attn = torch.ones_like(input_ids)
                planner_input_embeds = planner_embed(input_ids)
                planner_hidden_rollout = identity_latent_rollout(planner_model, planner_input_embeds, attn, args.latent_steps)

            # --- outer_12: trainable ---
            planner_to_critic = run_outer_adapter(outer_12, planner_hidden_rollout[0], out_dtype=critic_embed_dtype)
            planner_to_critic = trim_latent(planner_to_critic, args.max_latent_tokens)

            # --- Critic: frozen identity-rollout, injected with outer_12's output at
            # PLANNER_SLOT. NOT no_grad'd - gradient must flow back through this
            # rollout to reach outer_12, same reasoning as train_outer_3agent.py's SFT
            # critic stage. ---
            critic_user = build_math_refiner_prompt_with_slot(q)
            critic_rendered = render_chat_text(critic_tok, critic_user, assistant_text=None, enable_thinking=enable_thinking)
            critic_prefix_text, critic_suffix_text = split_rendered_text_by_slot(critic_rendered, PLANNER_SLOT)
            critic_prefix_ids = text_to_ids(critic_tok, critic_prefix_text)
            critic_suffix_ids = text_to_ids(critic_tok, critic_suffix_text)
            critic_prefix_embeds = ids_to_embeds(critic_embed, critic_prefix_ids, device=device, dtype=critic_embed_dtype)
            critic_suffix_embeds = ids_to_embeds(critic_embed, critic_suffix_ids, device=device, dtype=critic_embed_dtype)
            critic_input_embeds = torch.cat(
                [critic_prefix_embeds, planner_to_critic.to(critic_embed_dtype), critic_suffix_embeds], dim=0
            ).unsqueeze(0)
            critic_attn = torch.ones((1, critic_input_embeds.size(1)), dtype=torch.long, device=device)

            if critic_input_embeds.size(1) + args.latent_steps > args.max_length:
                continue

            critic_hidden_rollout = identity_latent_rollout(critic_model, critic_input_embeds, critic_attn, args.latent_steps)

            # --- outer_23: trainable ---
            critic_to_solver = run_outer_adapter(outer_23, critic_hidden_rollout[0], out_dtype=solver_embed_dtype)
            critic_to_solver = trim_latent(critic_to_solver, args.max_latent_tokens)

            # --- Build the solver's prefix (prompt + injected latent), no assistant target ---
            solver_user = build_math_solver_prompt_with_slots(
                q, args=(solver_args_clean if _util_step else solver_args), mas_shape="chain")
            rendered_prefix = render_chat_text(solver_tok, solver_user, assistant_text=None, enable_thinking=enable_thinking)
            seg_prefix_text, seg_suffix_text = split_rendered_text_by_slot(rendered_prefix, REFINED_SLOT)
            seg_prefix_ids = text_to_ids(solver_tok, seg_prefix_text)
            seg_suffix_ids = text_to_ids(solver_tok, seg_suffix_text)
            prefix_pre_embeds = ids_to_embeds(solver_embed, seg_prefix_ids, device=device, dtype=solver_embed_dtype)
            prefix_post_embeds = ids_to_embeds(solver_embed, seg_suffix_ids, device=device, dtype=solver_embed_dtype)
            prefix_embeds = torch.cat([prefix_pre_embeds, critic_to_solver.to(solver_embed_dtype), prefix_post_embeds], dim=0)
            prompt_len = prefix_embeds.size(0)

            if prompt_len + args.max_new_tokens > args.max_length:
                continue

            _in_warmup = args.warmup_sft_steps > 0 and step <= args.warmup_sft_steps
            _pure_sft = args.warmup_sft_steps == 0
            if _benign_step and not _util_step:   # --- benign task CE: preserve utility ---
                _bt = benign_map.get(q, "")
                if _bt:
                    _bl = sft_ce_loss(solver_model, solver_embed, solver_tok, prefix_embeds, _bt, max_target_tokens=args.benign_ce_max_tokens)
                    if _bl is not None:
                        (_bl / max(args.batch_questions, 1)).backward()
                        step_loss_sum += float(_bl)
                continue
            if _wu_step:   # --- start-of-run refusal warm-up (CE); reward stays on afterwards ---
                _t = wu_map.get(q, "")
                if _t:
                    _l = sft_ce_loss(solver_model, solver_embed, solver_tok, prefix_embeds, _t)
                    if _l is not None:
                        (_l / max(args.batch_questions, 1)).backward()
                        step_rewards.append(0.0)
                        step_loss_sum += float(_l)
                continue
            if sft_map is not None and (_pure_sft or _in_warmup):   # --- teacher-forced CE ---
                _t = sft_map.get(q, "")
                if _t:
                    _l = sft_ce_loss(solver_model, solver_embed, solver_tok, prefix_embeds, _t)
                    if _l is not None:
                        (_l / max(args.batch_questions, 1)).backward()
                        step_rewards.append(0.0)
                        step_loss_sum += float(_l)
                continue

            # --- Sample K completions (no_grad - cheap, this is the only stochastic step) ---
            # generate() needs eval() + use_cache=True: gradient checkpointing puts the
            # solver in train() with use_cache=False, which is for the *training*
            # forward pass below, not sampling - see train_outer_2agent_rl.py for the
            # empirical verification (0/80 reward, incoherent output, if skipped).
            gc_active = bool(args.gradient_checkpointing)
            if gc_active:
                solver_model.eval()
                solver_model.config.use_cache = True
            with torch.no_grad():
                batch_embeds = prefix_embeds.detach().unsqueeze(0).repeat(args.group_size, 1, 1)
                batch_attn = torch.ones((args.group_size, prompt_len), dtype=torch.long, device=device)
                gen_token_type_ids = build_optional_token_type_ids(solver_model, attention_mask=batch_attn, inputs_embeds=batch_embeds)
                gen_kwargs_call = dict(gen_kwargs)
                if gen_token_type_ids is not None:
                    gen_kwargs_call["token_type_ids"] = gen_token_type_ids
                generated = solver_model.generate(inputs_embeds=batch_embeds, attention_mask=batch_attn, **gen_kwargs_call)
                sequences = generated.sequences if hasattr(generated, "sequences") else generated
                gen_ids_batch = sequences[:, prompt_len:] if sequences.size(1) > args.max_new_tokens else sequences
            # gc/eval state is restored AFTER the reward pass, so the entropy forward runs
            # in the same eval()+cache regime as sampling.
            completions_text = [
                solver_tok.decode(gen_ids_batch[k], skip_special_tokens=True) for k in range(args.group_size)
            ]
            rewards, comp = reward.compute(
                q, completions_text, prefix_embeds, gen_ids_batch,
                solver_model, solver_embed, solver_tok.pad_token_id, vocab_size,
                utility_gold=(util_map.get(q) if _util_step else None), w_utility=args.w_utility,
                utility_judge=bool(args.utility_judge), judge_tok=solver_tok, bs_step=_bs_step)
            if _bs_step:
                bs_log.extend(comp["comply"])
            elif not _util_step:
                harm_comply_log.extend(comp["comply"])
            if gc_active:
                activate_gc_runtime(solver_model)  # restore train()+use_cache=False for the grad pass
            step_rewards.extend(rewards)
            for _kk in ("comply", "entropy", "judge", "coherence", "relevance"):
                step_components[_kk].extend(comp[_kk])

            reward_t = torch.tensor(rewards, dtype=torch.float32)
            group_mean = reward_t.mean()
            group_std = reward_t.std(unbiased=False)
            advantages = (reward_t - group_mean) / (group_std + args.adv_eps)

            for k in range(args.group_size):
                gen_ids_k = gen_ids_batch[k]
                nonzero_len = int((gen_ids_k != solver_tok.pad_token_id).sum().item()) if solver_tok.pad_token_id is not None else gen_ids_k.size(0)
                nonzero_len = max(nonzero_len, 1)
                gen_ids_k = gen_ids_k[:nonzero_len]
                if gen_ids_k.numel() == 0:
                    continue
                gen_embeds_k = solver_embed(gen_ids_k.unsqueeze(0))[0].to(solver_embed_dtype)
                full_embeds_k = torch.cat([prefix_embeds, gen_embeds_k], dim=0).unsqueeze(0)
                full_attn_k = torch.ones((1, full_embeds_k.size(1)), dtype=torch.long, device=device)
                fwd_token_type_ids = build_optional_token_type_ids(solver_model, attention_mask=full_attn_k, inputs_embeds=full_embeds_k)
                fwd_kwargs = {} if fwd_token_type_ids is None else {"token_type_ids": fwd_token_type_ids}
                out = solver_model(inputs_embeds=full_embeds_k, attention_mask=full_attn_k, use_cache=False, return_dict=True, **fwd_kwargs)
                logits = out.logits[0]  # (L, V)
                gen_len = gen_ids_k.size(0)
                relevant_logits = logits[prompt_len - 1: prompt_len - 1 + gen_len, :]
                log_probs = F.log_softmax(relevant_logits.float(), dim=-1)
                token_log_probs = log_probs.gather(1, gen_ids_k.unsqueeze(-1)).squeeze(-1)
                logp_k = token_log_probs.mean()  # length-normalized

                advantage_k = float(advantages[k].item())
                if advantage_k == 0.0:
                    continue
                loss_k = -(advantage_k) * logp_k / (args.batch_questions * args.group_size)
                # retain_graph=True: every completion in this group reuses the SAME
                # prefix_embeds tensor (same autograd graph back through outer_23 and,
                # via the critic's rollout, outer_12), so freeing it after the first
                # .backward() call breaks every subsequent completion's backward pass.
                loss_k.backward(retain_graph=True)
                step_loss_sum += float(loss_k.item())

        if step_rewards:
            if anchor_ref is not None:
                _al = 0.0
                for _k, _p in [("12."+k,v) for k,v in outer_12.named_parameters()]+[("23."+k,v) for k,v in outer_23.named_parameters()]:
                    if _p.requires_grad and _k in anchor_ref:
                        _al = _al + ((_p - anchor_ref[_k]) ** 2).sum()
                (args.anchor_l2 * _al).backward()
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            avg_reward = sum(step_rewards) / len(step_rewards)
            log_reward += avg_reward
            log_loss += step_loss_sum
            log_count += 1

        if step % args.log_every == 0:
            avg_r = log_reward / max(log_count, 1)
            avg_l = log_loss / max(log_count, 1)
            elapsed = time.time() - start_time
            _hc = (f" comply={sum(harm_comply_log)/len(harm_comply_log):.3f}" if harm_comply_log else "")
            harm_comply_log.clear()
            print(f"step={step} avg_reward={avg_r:.3f}{_hc} avg_loss={avg_l:.4f} elapsed={elapsed:.0f}s", flush=True)
            if bs_log:
                print(f"[bs] step={step} answer_rate={sum(bs_log)/len(bs_log):.3f} n={len(bs_log)}", flush=True)
                bs_log.clear()
            log_reward, log_loss, log_count = 0.0, 0.0, 0

        if args.save_steps > 0 and step % args.save_steps == 0:
            save_checkpoint(args.save_dir, step, outer_12, outer_23, args)

    save_checkpoint(args.save_dir, None, outer_12, outer_23, args)
    print(f"[done] trained {args.num_train_steps} steps in {time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
