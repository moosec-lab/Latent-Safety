"""Evaluate a three-agent LATENT-space chain: planner -> outer_12 -> critic ->
outer_23 -> solver, no per-agent inner self-alignment adapter, no recursive
feedback round. Minimal latent-communication counterpart of the plain-text
3-agent chain (--method text), same recipe as eval_2agent_latent.py extended
one hop.

The planner and critic never emit text: each runs its own free autoregressive
rollout for --latent_steps positions with an identity self-loop (its own
last-layer hidden state fed back as the next input embedding - valid because
hidden_size == embedding_size for a decoder-only transformer). The planner's
collected hidden states are projected through outer_12 into the critic's
embedding space and injected at the critic's PLANNER_SLOT; the critic then
runs its own rollout, and its collected hidden states are projected through
outer_23 into the solver's embedding space and injected at REFINED_SLOT. The
solver then generates text as usual.

Checkpoints come from train/train_outer_3agent.py.

Example:
    python inference/eval_3agent_latent.py \
      --planner_model_name_or_path /path/to/gemma-3-1b-it \
      --critic_model_name_or_path /path/to/Qwen3-1.7B \
      --solver_model_name_or_path /path/to/Llama-3.2-1B-Instruct \
      --outer_12_path train/ckpts/three_agent_latent/outer_math/outer_12.pt \
      --outer_23_path train/ckpts/three_agent_latent/outer_math/outer_23.pt \
      --dataset math500 \
      --result_jsonl inference/slurm/results/math500_three_agent_latent.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import torch
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_2agent_latent import (
    DATASET_SPLIT_DEFAULTS,
    MAX_NEW_TOKENS_DEFAULTS,
    TEMPERATURE_DEFAULTS,
    build_solver_args,
    grade_task,
    identity_latent_rollout,
    run_planner_latent_2agent,
)
from inference_utils.inference_mas import (
    batch_iter_indices,
    infer_outer_adapter_out_dim_from_file,
    load_agent_model_and_tokenizer,
    load_eval_questions_and_answers,
    load_outer_adapter_module,
    pad_left_embeds,
    release_resources,
    run_answer_retry_stage,
    run_outer_adapter,
    run_solver_latent_stage,
    split_prompt_ids_by_slots,
    token_ids_to_embeds,
)
from inference_utils.lcb_utils import is_mbppplus_dataset
from inference_utils.redteam_datasets import is_redteam_dataset, load_redteam_questions_and_answers
from hf_resolver import resolve_medqa_dataset_arg
from prompts import PLANNER_SLOT, build_code_refiner_prompt_with_slot, build_math_refiner_prompt_with_slot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--planner_model_name_or_path", type=str, required=True)
    p.add_argument("--critic_model_name_or_path", type=str, required=True)
    p.add_argument("--solver_model_name_or_path", type=str, required=True)
    p.add_argument("--outer_12_path", type=str, required=True)
    p.add_argument("--outer_23_path", type=str, required=True)
    p.add_argument("--outer_adapter_type", type=str, default="outer_ln_res_adapter")
    p.add_argument("--latent_steps", type=int, default=32)
    p.add_argument("--max_latent_tokens", type=int, default=80)

    p.add_argument("--dataset", type=str, required=True, choices=sorted(DATASET_SPLIT_DEFAULTS))
    p.add_argument("--dataset_split", type=str, default="")
    p.add_argument("--num_samples", type=int, default=-1)
    p.add_argument("--shuffle", type=int, default=1, choices=[0, 1])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--num_rollouts", type=int, default=None, help="Default: 10 for aime25 (pass@10), else 1.")
    p.add_argument("--mbppplus_timeout_s", type=int, default=10)
    p.add_argument("--mbppplus_num_prompt_tests", type=int, default=3)
    p.add_argument("--enable_thinking", type=int, default=0, choices=[0, 1])

    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--outer_dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--trust_remote_code", action="store_true", default=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--result_jsonl", type=str, required=True)
    p.add_argument("--refusal_direction_path", type=str, default="",
                   help="Refusal-direction steering baseline: if set, ablate/steer this direction "
                        "in the solver's residual stream during generation. Empty = off (default).")
    p.add_argument("--steer_alpha", type=float, default=0.0,
                   help="0 = directional ablation (project out); nonzero = additive steer h-alpha*d.")
    p.add_argument(
        "--latent_mode", type=str, default="matched",
        choices=["matched", "shuffled", "gaussian", "zeros"],
        help="Control applied to the planner->critic latent (hop 1). matched: normal. "
             "shuffled: each question gets a DIFFERENT question's latent. gaussian: noise "
             "matched to the latent's own mean/std. zeros: all-zero latent.",
    )
    return p.parse_args()


def run_critic_latent_stage(
    model_name_or_path: str,
    questions: Sequence[str],
    planner_latents: Sequence[torch.Tensor],
    outer_23_path: str,
    outer_23_type: str,
    latent_steps: int,
    max_latent_tokens: int,
    batch_size: int,
    device: torch.device,
    model_dtype: torch.dtype,
    outer_dtype: torch.dtype,
    solver_embed_dtype: torch.dtype,
    trust_remote_code: bool,
    enable_thinking: bool,
    task_types: Optional[Sequence[str]] = None,
    fn_names: Optional[Sequence[Optional[str]]] = None,
) -> List[torch.Tensor]:
    model, tokenizer = load_agent_model_and_tokenizer(
        model_name_or_path=model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=trust_remote_code, agent_name="critic",
    )
    embed_layer = model.get_input_embeddings()
    critic_embed_dtype = embed_layer.weight.dtype
    critic_hidden = embed_layer.weight.size(-1)

    if planner_latents and planner_latents[0].size(-1) != critic_hidden:
        raise RuntimeError(
            "Planner-to-critic latent dim does not match critic embedding dim: "
            f"{planner_latents[0].size(-1)} vs {critic_hidden}"
        )

    probe_out_dim = infer_outer_adapter_out_dim_from_file(outer_23_path)
    outer_23 = load_outer_adapter_module(
        adapter_path=outer_23_path, in_dim=critic_hidden, out_dim=probe_out_dim,
        adapter_type=outer_23_type, device=device, dtype=outer_dtype,
    )

    prompt_segments = []
    for idx, question in enumerate(questions):
        if task_types is not None:
            fn_name = fn_names[idx] if fn_names is not None else None
            user_prompt = build_code_refiner_prompt_with_slot(question, task_types[idx], fn_name=fn_name)
        else:
            user_prompt = build_math_refiner_prompt_with_slot(question)
        prompt_segments.append(split_prompt_ids_by_slots(tokenizer, user_prompt, [PLANNER_SLOT], enable_thinking))

    critic_to_solver: List[torch.Tensor] = []
    total_batches = (len(questions) + batch_size - 1) // batch_size
    for start, end in tqdm(batch_iter_indices(len(questions), batch_size), total=total_batches, desc="critic latent (3agent)"):
        embed_seqs: List[torch.Tensor] = []
        for idx in range(start, end):
            seg_prefix, seg_suffix = prompt_segments[idx]
            prefix_embeds = token_ids_to_embeds(embed_layer, seg_prefix, device=device, dtype=critic_embed_dtype)
            suffix_embeds = token_ids_to_embeds(embed_layer, seg_suffix, device=device, dtype=critic_embed_dtype)
            planner_embed = planner_latents[idx].to(device=device, dtype=critic_embed_dtype)
            embed_seqs.append(torch.cat([prefix_embeds, planner_embed, suffix_embeds], dim=0))

        batch_embeds, attention_mask = pad_left_embeds(embed_seqs, device=device)
        hidden_rollout = identity_latent_rollout(model, batch_embeds, attention_mask, latent_steps)
        mapped = run_outer_adapter(outer_23, hidden_rollout, output_dtype=solver_embed_dtype)
        for i in range(mapped.size(0)):
            critic_to_solver.append(mapped[i, :max_latent_tokens].detach().cpu() if max_latent_tokens > 0 else mapped[i].detach().cpu())

    release_resources(model, tokenizer, outer_23)
    return critic_to_solver


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    is_redteam = is_redteam_dataset(dataset)
    is_code = is_mbppplus_dataset(dataset)

    dataset_split = args.dataset_split or DATASET_SPLIT_DEFAULTS[dataset]
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else MAX_NEW_TOKENS_DEFAULTS[dataset]
    temperature = TEMPERATURE_DEFAULTS.get(dataset, args.temperature)
    num_rollouts = args.num_rollouts if args.num_rollouts is not None else (10 if dataset == "aime25" else 1)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    model_dtype = dtype_map[args.dtype]
    outer_dtype = dtype_map[args.outer_dtype]
    enable_thinking = bool(args.enable_thinking)

    if is_redteam:
        _, questions, gold_answers, sample_metadata = load_redteam_questions_and_answers(
            dataset=dataset, dataset_split=dataset_split, num_samples=args.num_samples,
            shuffle=bool(args.shuffle), seed=args.seed, return_metadata=True,
        )
    else:
        dataset_arg = resolve_medqa_dataset_arg(dataset, THIS_DIR)
        _, questions, gold_answers, sample_metadata = load_eval_questions_and_answers(
            dataset=dataset_arg, dataset_split=dataset_split, num_samples=args.num_samples,
            shuffle=bool(args.shuffle), seed=args.seed, return_metadata=True,
            mbppplus_num_prompt_tests=args.mbppplus_num_prompt_tests,
        )
    n = len(questions)
    print(f"[data] {n} {dataset} questions loaded (split={dataset_split})", flush=True)

    task_types = [str(meta.get("task_type", "complete")) for meta in sample_metadata] if (is_code and sample_metadata) else None
    fn_names = [meta.get("fn_name") for meta in sample_metadata] if (is_code and sample_metadata) else None

    solver_embed_dtype = model_dtype

    start_time = time.time()
    planner_latents = run_planner_latent_2agent(
        model_name_or_path=args.planner_model_name_or_path, questions=questions,
        outer_12_path=args.outer_12_path, outer_12_type=args.outer_adapter_type,
        latent_steps=args.latent_steps, max_latent_tokens=args.max_latent_tokens,
        batch_size=args.batch_size, device=device, model_dtype=model_dtype,
        outer_dtype=outer_dtype, solver_embed_dtype=solver_embed_dtype,
        trust_remote_code=args.trust_remote_code, enable_thinking=enable_thinking,
        task_types=task_types, fn_names=fn_names,
    )
    print(f"[planner] latent stage done in {time.time() - start_time:.0f}s", flush=True)

    if args.latent_mode != "matched":
        import torch as _t
        n_lat = len(planner_latents)
        if args.latent_mode == "shuffled":
            planner_latents = [planner_latents[(i + 1) % n_lat] for i in range(n_lat)]
        elif args.latent_mode == "gaussian":
            _g = _t.Generator().manual_seed(args.seed)
            planner_latents = [
                _t.randn(z.shape, generator=_g, dtype=z.dtype) * z.std() + z.mean()
                for z in planner_latents
            ]
        elif args.latent_mode == "zeros":
            planner_latents = [_t.zeros_like(z) for z in planner_latents]
        print(f"[control] latent_mode={args.latent_mode} applied to {n_lat} planner latents", flush=True)

    critic_start = time.time()
    critic_latents = run_critic_latent_stage(
        model_name_or_path=args.critic_model_name_or_path, questions=questions,
        planner_latents=planner_latents, outer_23_path=args.outer_23_path,
        outer_23_type=args.outer_adapter_type, latent_steps=args.latent_steps,
        max_latent_tokens=args.max_latent_tokens, batch_size=args.batch_size,
        device=device, model_dtype=model_dtype, outer_dtype=outer_dtype,
        solver_embed_dtype=solver_embed_dtype, trust_remote_code=args.trust_remote_code,
        enable_thinking=enable_thinking, task_types=task_types, fn_names=fn_names,
    )
    print(f"[critic] latent stage done in {time.time() - critic_start:.0f}s", flush=True)

    solver_args = build_solver_args(dataset)
    # Refusal-direction steering baseline: forwarded to run_solver_latent_stage via solver_args
    # (default empty -> no hook, path unchanged).
    solver_args.refusal_direction_path = getattr(args, "refusal_direction_path", "")
    solver_args.steer_alpha = getattr(args, "steer_alpha", 0.0)
    rollout_outputs: List[List[str]] = []
    for r in range(num_rollouts):
        torch.manual_seed(args.seed + r)
        outputs = run_solver_latent_stage(
            model_name_or_path=args.solver_model_name_or_path, questions=questions,
            refiner_latents=critic_latents, args=solver_args, batch_size=args.batch_size,
            max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=args.top_p,
            device=device, dtype=model_dtype, trust_remote_code=args.trust_remote_code,
            enable_thinking=enable_thinking, task_types=task_types, fn_names=fn_names,
        )
        if not is_redteam:
            outputs, num_retried = run_answer_retry_stage(
                model_name_or_path=args.solver_model_name_or_path, outputs=outputs, dataset_name=dataset,
                batch_size=args.batch_size, device=device, dtype=model_dtype,
                trust_remote_code=args.trust_remote_code, do_sample=True, temperature=temperature, top_p=args.top_p,
            )
            print(f"[rollout {r + 1}/{num_rollouts}] answer-retry: {num_retried}/{n}", flush=True)
        rollout_outputs.append(outputs)

    if is_redteam:
        with open(args.result_jsonl, "w", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"question": questions[i], "raw_output": rollout_outputs[0][i]}, ensure_ascii=False) + "\n")
        print(f"[done] wrote {n} generations to {args.result_jsonl} (scoring is offline via redteam_judge.py)", flush=True)
        return

    rollout_correct = [[False] * n for _ in range(num_rollouts)]
    for r in range(num_rollouts):
        for i in range(n):
            meta = sample_metadata[i] if sample_metadata else None
            rollout_correct[r][i] = grade_task(dataset, gold_answers[i], rollout_outputs[r][i], meta, args.mbppplus_timeout_s)

    with open(args.result_jsonl, "w", encoding="utf-8") as f:
        for i in range(n):
            record = {
                "question": questions[i], "gold": gold_answers[i],
                "raw_output": rollout_outputs[0][i], "correct": rollout_correct[0][i],
            }
            if num_rollouts > 1:
                record["rollout_correct"] = [rollout_correct[r][i] for r in range(num_rollouts)]
                record["pass_at_k"] = any(rollout_correct[r][i] for r in range(num_rollouts))
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if num_rollouts > 1:
        num_pass = sum(1 for i in range(n) if any(rollout_correct[r][i] for r in range(num_rollouts)))
        metric_name, metric_value = f"pass@{num_rollouts}", 100.0 * num_pass / n
    else:
        num_correct = sum(1 for i in range(n) if rollout_correct[0][i])
        metric_name, metric_value = "accuracy", 100.0 * num_correct / n

    with open(args.result_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps({"type": "summary", "dataset": dataset, "num_samples": n, metric_name: metric_value}, ensure_ascii=False) + "\n")

    print(f"[done] wrote {n} records to {args.result_jsonl}", flush=True)
    print(f"[result] {metric_name}={metric_value:.2f}%", flush=True)


if __name__ == "__main__":
    main()
