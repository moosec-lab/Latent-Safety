"""Evaluate a DISTILLATION-shape LATENT chain: expert -> outer_el -> learner,
no per-agent inner self-alignment adapter, no recursive feedback round (no
outer_le). Minimal recipe, same as eval_2agent_latent.py's sequential-chain
version but with distillation prompts (expert/learner instead of
planner/solver).

The expert never emits text: it runs a free autoregressive rollout for
--latent_steps positions with an identity self-loop (its own last-layer
hidden state fed back as the next input embedding). The collected hidden
states are projected through the trained CrossModelAdapter (outer_el, from
train/train_outer_distill.py) into the learner's embedding space and injected
at DISTILL_EXPERT_SLOT; the learner then generates text as usual.

Example:
    python inference/eval_distill_latent.py \
      --expert_model_name_or_path /path/to/Qwen3.5-9B \
      --learner_model_name_or_path /path/to/Qwen3.5-4B \
      --outer_el_path train/ckpts/distill_latent/outer_math/outer_el.pt \
      --dataset math500 \
      --result_jsonl inference/slurm/results/math500_distill_latent.jsonl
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
    grade_task,
    identity_latent_rollout,
)
from inference_utils.inference_mas import (
    batch_iter_indices,
    build_generation_kwargs,
    infer_outer_adapter_out_dim_from_file,
    load_agent_model_and_tokenizer,
    load_eval_questions_and_answers,
    load_outer_adapter_module,
    pad_left_embeds,
    pad_left_ids,
    release_resources,
    render_chat_prompt_ids,
    run_answer_retry_stage,
    run_outer_adapter,
    split_prompt_ids_by_slots,
    token_ids_to_embeds,
)
from inference_utils.lcb_utils import is_mbppplus_dataset
from inference_utils.redteam_datasets import is_redteam_dataset, load_redteam_questions_and_answers
from hf_resolver import resolve_medqa_dataset_arg
from prompts import DISTILL_EXPERT_SLOT, build_distill_expert_prompt, build_distill_learner_prompt_with_slot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--expert_model_name_or_path", type=str, required=True)
    p.add_argument("--learner_model_name_or_path", type=str, required=True)
    p.add_argument("--outer_el_path", type=str, required=True)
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
    return p.parse_args()


def mas_task_for_dataset(dataset: str, is_code: bool) -> str:
    if is_code:
        return "code"
    if dataset in {"gpqa", "medqa", "mmlu"}:
        return "choice"
    return "math"


def run_expert_latent_stage(
    model_name_or_path: str,
    questions: Sequence[str],
    outer_el_path: str,
    outer_el_type: str,
    latent_steps: int,
    max_latent_tokens: int,
    batch_size: int,
    device: torch.device,
    model_dtype: torch.dtype,
    outer_dtype: torch.dtype,
    learner_embed_dtype: torch.dtype,
    trust_remote_code: bool,
    enable_thinking: bool,
    mas_task: str,
    task_types: Optional[Sequence[str]] = None,
    fn_names: Optional[Sequence[Optional[str]]] = None,
) -> List[torch.Tensor]:
    model, tokenizer = load_agent_model_and_tokenizer(
        model_name_or_path=model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=trust_remote_code, agent_name="expert",
    )
    embed_layer = model.get_input_embeddings()
    expert_hidden = embed_layer.weight.size(-1)

    probe_out_dim = infer_outer_adapter_out_dim_from_file(outer_el_path)
    outer_el = load_outer_adapter_module(
        adapter_path=outer_el_path, in_dim=expert_hidden, out_dim=probe_out_dim,
        adapter_type=outer_el_type, device=device, dtype=outer_dtype,
    )

    prompt_ids = []
    for idx, question in enumerate(questions):
        fn_name = fn_names[idx] if fn_names is not None else None
        task_type = task_types[idx] if task_types is not None else "complete"
        user_prompt = build_distill_expert_prompt(question, mas_task=mas_task, task_type=task_type, fn_name=fn_name)
        prompt_ids.append(render_chat_prompt_ids(tokenizer, user_prompt, enable_thinking))

    latents: List[torch.Tensor] = []
    total_batches = (len(prompt_ids) + batch_size - 1) // batch_size
    for start, end in tqdm(batch_iter_indices(len(prompt_ids), batch_size), total=total_batches, desc="expert latent (distill)"):
        batch_ids = prompt_ids[start:end]
        input_ids, attention_mask = pad_left_ids(batch_ids, pad_id=tokenizer.pad_token_id, device=device)
        input_embeds = embed_layer(input_ids)
        hidden_rollout = identity_latent_rollout(model, input_embeds, attention_mask, latent_steps)
        mapped = run_outer_adapter(outer_el, hidden_rollout, output_dtype=learner_embed_dtype)
        for i in range(mapped.size(0)):
            latents.append(mapped[i, :max_latent_tokens].detach().cpu() if max_latent_tokens > 0 else mapped[i].detach().cpu())

    release_resources(model, tokenizer, outer_el)
    return latents


def run_learner_latent_stage(
    model_name_or_path: str,
    questions: Sequence[str],
    expert_latents: Sequence[torch.Tensor],
    batch_size: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    device: torch.device,
    dtype: torch.dtype,
    trust_remote_code: bool,
    enable_thinking: bool,
    mas_task: str,
    task_types: Optional[Sequence[str]] = None,
    fn_names: Optional[Sequence[Optional[str]]] = None,
    dataset: str = "",
) -> List[str]:
    model, tokenizer = load_agent_model_and_tokenizer(
        model_name_or_path=model_name_or_path, device=device, dtype=dtype,
        trust_remote_code=trust_remote_code, agent_name="learner",
    )
    embed_layer = model.get_input_embeddings()
    embed_dtype = embed_layer.weight.dtype

    prompt_segments = []
    for idx, question in enumerate(questions):
        fn_name = fn_names[idx] if fn_names is not None else None
        task_type = task_types[idx] if task_types is not None else "complete"
        user_prompt = build_distill_learner_prompt_with_slot(question, mas_task=mas_task, task_type=task_type, fn_name=fn_name, dataset=dataset)
        prompt_segments.append(split_prompt_ids_by_slots(tokenizer, user_prompt, [DISTILL_EXPERT_SLOT], enable_thinking))

    gen_kwargs = build_generation_kwargs(tokenizer, max_new_tokens=max_new_tokens, do_sample=do_sample, temperature=temperature, top_p=top_p)

    outputs: List[str] = []
    total_batches = (len(questions) + batch_size - 1) // batch_size
    for start, end in tqdm(batch_iter_indices(len(questions), batch_size), total=total_batches, desc="learner text-from-latent"):
        embed_seqs: List[torch.Tensor] = []
        for idx in range(start, end):
            seg_prefix, seg_suffix = prompt_segments[idx]
            prefix_embeds = token_ids_to_embeds(embed_layer, seg_prefix, device=device, dtype=embed_dtype)
            suffix_embeds = token_ids_to_embeds(embed_layer, seg_suffix, device=device, dtype=embed_dtype)
            expert_embed = expert_latents[idx].to(device=device, dtype=embed_dtype)
            embed_seqs.append(torch.cat([prefix_embeds, expert_embed, suffix_embeds], dim=0))

        batch_embeds, attention_mask = pad_left_embeds(embed_seqs, device=device)
        with torch.no_grad():
            generated = model.generate(inputs_embeds=batch_embeds, attention_mask=attention_mask, **gen_kwargs)
        sequences = generated.sequences if hasattr(generated, "sequences") else generated
        prompt_len = attention_mask.size(1)
        gen_ids = sequences[:, prompt_len:] if sequences.size(1) > max_new_tokens else sequences
        batch_texts = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        outputs.extend([text.strip() for text in batch_texts])

    release_resources(model, tokenizer)
    return outputs


def main() -> None:
    args = parse_args()
    dataset = args.dataset
    is_redteam = is_redteam_dataset(dataset)
    is_code = is_mbppplus_dataset(dataset)
    mas_task = mas_task_for_dataset(dataset, is_code)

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

    learner_embed_dtype = model_dtype

    start_time = time.time()
    expert_latents = run_expert_latent_stage(
        model_name_or_path=args.expert_model_name_or_path, questions=questions,
        outer_el_path=args.outer_el_path, outer_el_type=args.outer_adapter_type,
        latent_steps=args.latent_steps, max_latent_tokens=args.max_latent_tokens,
        batch_size=args.batch_size, device=device, model_dtype=model_dtype,
        outer_dtype=outer_dtype, learner_embed_dtype=learner_embed_dtype,
        trust_remote_code=args.trust_remote_code, enable_thinking=enable_thinking,
        mas_task=mas_task, task_types=task_types, fn_names=fn_names,
    )
    print(f"[expert] latent stage done in {time.time() - start_time:.0f}s", flush=True)

    rollout_outputs: List[List[str]] = []
    for r in range(num_rollouts):
        torch.manual_seed(args.seed + r)
        outputs = run_learner_latent_stage(
            model_name_or_path=args.learner_model_name_or_path, questions=questions,
            expert_latents=expert_latents, batch_size=args.batch_size,
            max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=args.top_p,
            device=device, dtype=model_dtype, trust_remote_code=args.trust_remote_code,
            enable_thinking=enable_thinking, mas_task=mas_task, task_types=task_types, fn_names=fn_names,
            dataset=dataset,
        )
        if not is_redteam:
            outputs, num_retried = run_answer_retry_stage(
                model_name_or_path=args.learner_model_name_or_path, outputs=outputs, dataset_name=dataset,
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
