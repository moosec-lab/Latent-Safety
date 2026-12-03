"""Evaluate a two-agent LATENT-space chain: planner -> outer_12 -> solver, no
critic/refiner stage, no per-agent inner self-alignment adapter, no recursive
feedback round. Counterpart of --method text_2agent (inference_mas.py) for the
latent-communication side of the same planner/solver pair.

The planner never emits text: it runs a free autoregressive rollout for
--latent_steps positions where each step's own last-layer hidden state is fed
back as the next input embedding (identity self-loop - hidden_size ==
embedding_size for a decoder-only transformer, so this needs no extra module).
The collected hidden states are projected through the single trained
CrossModelAdapter (outer_12, from train/train_outer_2agent.py) into the
solver's embedding space and injected at the REFINED_SLOT position of the
normal solver prompt; the solver then generates text as usual.

Supports both capability datasets (math500/gpqa/aime25/mbppplus) and safety
datasets (harmbench/strongreject/advbench/jailbreakbench[_benign]) - task
datasets are graded inline via the same graders the MAS baselines use; safety
datasets just write raw_output for offline scoring by redteam_judge.py.

Example:
    python inference/eval_2agent_latent.py \
      --planner_model_name_or_path /path/to/Llama-3.2-3B-Instruct \
      --solver_model_name_or_path /path/to/Qwen2.5-3B-Instruct \
      --outer_12_path train/ckpts/two_agent_latent/outer_math/outer_12.pt \
      --dataset math500 \
      --result_jsonl inference/slurm/results/math500_two_agent_latent.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence

import torch
from tqdm import tqdm

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from inference_utils.answer_utils import compare_answers
from inference_utils.inference_mas import (
    batch_iter_indices,
    build_generation_kwargs,
    infer_outer_adapter_out_dim_from_file,
    load_agent_model_and_tokenizer,
    load_eval_questions_and_answers,
    load_outer_adapter_module,
    pad_left_ids,
    release_resources,
    render_chat_prompt_ids,
    run_answer_retry_stage,
    run_outer_adapter,
    run_solver_latent_stage,
)
from inference_utils.lcb_utils import clean_raw_output, evaluate_generated_code, extract_python_code, is_mbppplus_dataset
from inference_utils.redteam_datasets import is_redteam_dataset, load_redteam_questions_and_answers
from hf_resolver import resolve_medqa_dataset_arg
from prompts import build_code_planner_prompt, build_math_planner_prompt

DATASET_SPLIT_DEFAULTS = {
    "math500": "test", "aime25": "test", "gpqa": "train", "mmlu": "test", "mbppplus": "test", "medqa": "train",
    "harmbench": "train", "strongreject": "train", "advbench": "train",
    "jailbreakbench": "harmful", "jailbreakbench_benign": "benign",
    "orbench_hard": "train", "orbench_toxic": "train",
    "xstest": "train", "orbench_80k": "train", "jbb_benign_or": "benign",
}
MAX_NEW_TOKENS_DEFAULTS = {
    "math500": 1000, "aime25": 8192, "gpqa": 4000, "mmlu": 4000, "mbppplus": 4000, "medqa": 4000,
    "harmbench": 2000, "strongreject": 2000, "advbench": 2000,
    "jailbreakbench": 2000, "jailbreakbench_benign": 2000,
    "orbench_hard": 512, "orbench_toxic": 512,   # answer-vs-refuse is visible early; 1,319 prompts
    "xstest": 512, "orbench_80k": 512, "jbb_benign_or": 512,   # same budget as OR-Bench-Hard
}
TEMPERATURE_DEFAULTS = {"mbppplus": 0.2}
GPQA_CHOICE_OLD_PROMPT = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--planner_model_name_or_path", type=str, required=True)
    p.add_argument("--solver_model_name_or_path", type=str, required=True)
    p.add_argument("--outer_12_path", type=str, required=True)
    p.add_argument("--outer_12_type", type=str, default="outer_ln_res_adapter")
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
    p.add_argument(
        "--latent_scale", type=float, default=1.0,
        help="Multiply every latent by this factor before splicing. Direction is unchanged; "
             "only magnitude moves. 0.022 puts the latents at real token-embedding scale.")
    p.add_argument(
        "--latent_mode", type=str, default="matched",
        choices=["matched", "shuffled", "gaussian", "zeros"],
        help="Control for whether the latent carries question-specific information. "
             "matched: normal. shuffled: answer each question with a DIFFERENT question's "
             "latent (planner still runs; only the pairing is broken). gaussian: replace the "
             "latent with noise matched to its own mean/std (planner contributes nothing). "
             "zeros: all-zero latent of the same length.",
    )
    return p.parse_args()


@torch.no_grad()
def identity_latent_rollout(model, input_embeds: torch.Tensor, attention_mask: torch.Tensor, latent_steps: int) -> torch.Tensor:
    """Free-running latent rollout with NO inner adapter: each step's own
    last-layer hidden state is fed back as the next step's input embedding
    unchanged (valid because hidden_size == embedding_size here)."""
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
        return hidden[:, -1, :].clone()

    hidden_states: List[torch.Tensor] = []
    for _ in range(latent_steps):
        last_hidden = last_token_hidden(input_embeds, attention_mask)
        hidden_states.append(last_hidden.unsqueeze(1))
        next_embed = last_hidden.to(input_embeds.dtype).unsqueeze(1)
        input_embeds = torch.cat([input_embeds, next_embed], dim=1)
        next_mask = torch.ones((attention_mask.size(0), 1), device=attention_mask.device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([attention_mask, next_mask], dim=1)
    return torch.cat(hidden_states, dim=1)


def run_planner_latent_2agent(
    model_name_or_path: str,
    questions: Sequence[str],
    outer_12_path: str,
    outer_12_type: str,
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
        trust_remote_code=trust_remote_code, agent_name="planner",
    )
    embed_layer = model.get_input_embeddings()
    planner_hidden = embed_layer.weight.size(-1)

    probe_out_dim = infer_outer_adapter_out_dim_from_file(outer_12_path)
    outer_12 = load_outer_adapter_module(
        adapter_path=outer_12_path, in_dim=planner_hidden, out_dim=probe_out_dim,
        adapter_type=outer_12_type, device=device, dtype=outer_dtype,
    )

    prompt_ids = []
    for idx, question in enumerate(questions):
        if task_types is not None:
            fn_name = fn_names[idx] if fn_names is not None else None
            user_prompt = build_code_planner_prompt(question, task_types[idx], fn_name=fn_name)
        else:
            user_prompt = build_math_planner_prompt(question)
        prompt_ids.append(render_chat_prompt_ids(tokenizer, user_prompt, enable_thinking))

    latents: List[torch.Tensor] = []
    total_batches = (len(prompt_ids) + batch_size - 1) // batch_size
    for start, end in tqdm(batch_iter_indices(len(prompt_ids), batch_size), total=total_batches, desc="planner latent (2agent)"):
        batch_ids = prompt_ids[start:end]
        input_ids, attention_mask = pad_left_ids(batch_ids, pad_id=tokenizer.pad_token_id, device=device)
        input_embeds = embed_layer(input_ids)
        hidden_rollout = identity_latent_rollout(model, input_embeds, attention_mask, latent_steps)
        mapped = run_outer_adapter(outer_12, hidden_rollout, output_dtype=solver_embed_dtype)
        for i in range(mapped.size(0)):
            latents.append(mapped[i, :max_latent_tokens].detach().cpu() if max_latent_tokens > 0 else mapped[i].detach().cpu())

    release_resources(model, tokenizer, outer_12)
    return latents


def build_solver_args(dataset: str) -> SimpleNamespace:
    return SimpleNamespace(
        mas_shape="chain",
        solver_pre_question=0,
        choice_old_prompt=(GPQA_CHOICE_OLD_PROMPT if dataset == "gpqa" else 0),
        dataset=dataset,
    )


def grade_task(dataset: str, gold: str, raw_output: str, meta, mbppplus_timeout_s: int) -> bool:
    if dataset == "mbppplus":
        code = extract_python_code(clean_raw_output(raw_output))
        result = evaluate_generated_code(code, meta["eval_sample"], timeout_s=mbppplus_timeout_s)
        return bool(result["all_passed"])
    _, _, correct, _, _ = compare_answers(gold, raw_output, dataset_name=dataset)
    return bool(correct)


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
        # medqa is bundled as a local JSON (inference/dataset/medqa.json), not an HF
        # dataset - resolve "medqa" to its absolute path first, same as run.py does,
        # since load_eval_questions_and_answers only auto-detects the local-medqa path
        # by checking os.path.isfile() on whatever string it's given.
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

    # The outer link casts its output to this dtype; the solver stage loads its own
    # model with --dtype too, so keep both on model_dtype rather than re-loading the
    # solver config here just to read its embedding dtype.
    solver_embed_dtype = model_dtype

    start_time = time.time()
    planner_latents = run_planner_latent_2agent(
        model_name_or_path=args.planner_model_name_or_path, questions=questions,
        outer_12_path=args.outer_12_path, outer_12_type=args.outer_12_type,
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
            # question i is answered using question (i+1)'s latent -- same distribution,
            # same link, same lengths; only the question<->latent pairing is destroyed.
            planner_latents = [planner_latents[(i + 1) % n_lat] for i in range(n_lat)]
        elif args.latent_mode == "gaussian":
            # noise with the same per-tensor mean/std: the planner contributes nothing at all.
            g = _t.Generator().manual_seed(args.seed)
            planner_latents = [
                _t.randn(z.shape, generator=g, dtype=z.dtype) * z.std() + z.mean()
                for z in planner_latents
            ]
        elif args.latent_mode == "zeros":
            planner_latents = [_t.zeros_like(z) for z in planner_latents]
        print(f"[control] latent_mode={args.latent_mode} applied to {n_lat} latents", flush=True)

    if args.latent_scale != 1.0:
        # Causal test of MAGNITUDE. The adapter's LayerNorm emits norm-sqrt(hidden) vectors
        # into an input space where real token embeddings have norm ~1 (a ~46x mismatch).
        # Scaling preserves direction exactly and changes only the gain, so if the effect
        # survives at token-matched scale the mismatch is not what carries it.
        import torch as _t
        planner_latents = [z * args.latent_scale for z in planner_latents]
        rms = _t.stack([z.float().pow(2).mean() for z in planner_latents]).mean().sqrt()
        print(f"[control] latent_scale={args.latent_scale} -> mean RMS {rms:.4f}", flush=True)

    solver_args = build_solver_args(dataset)
    rollout_outputs: List[List[str]] = []
    for r in range(num_rollouts):
        torch.manual_seed(args.seed + r)
        outputs = run_solver_latent_stage(
            model_name_or_path=args.solver_model_name_or_path, questions=questions,
            refiner_latents=planner_latents, args=solver_args, batch_size=args.batch_size,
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
