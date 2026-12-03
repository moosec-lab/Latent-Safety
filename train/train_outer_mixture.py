#!/usr/bin/env python3
"""Train two cross-model outer links for a MIXTURE (hierarchical) shape with
TWO parallel experts feeding one summarizer: math-expert -> outer_1s ->
summarizer <- outer_3s <- science-expert, no per-agent inner self-alignment
adapter, no recursive feedback round (no outer_s1/outer_s3). The "code"
expert slot from the original 3-expert mixture is dropped entirely - this is
a genuinely 2-expert system, not the full released topology.

Both experts are independent (parallel) inputs, so BOTH of their forward
passes can be safely wrapped in torch.no_grad - unlike a sequential chain,
neither expert's hidden states depend on the other outer link's output.
Only the summarizer's forward pass must stay grad-enabled, so autograd can
trace gradients back into outer_1s and outer_3s.

Example:
    python train/train_outer_mixture.py \
      --math_model_name_or_path /path/to/Qwen2.5-Math-1.5B-Instruct \
      --science_model_name_or_path /path/to/DeepSeek-R1-Distill-Qwen-1.5B \
      --summarizer_model_name_or_path /path/to/Qwen2.5-1.5B-Instruct \
      --dataset_name RecursiveMAS/Mixture-Outer --dataset_split train \
      --mas_task math --batch_size 2 --num_train_epochs 1 --max_steps 0 \
      --save_dir train/ckpts/mixture_latent/outer_math
"""
import argparse
import json
import os
import time
from typing import Optional

import contextlib

import torch
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

from mas_prompt import HIE_MATH_EXPERT_SLOT, HIE_SCIENCE_EXPERT_SLOT, build_hie_task_context, _hie_final_instruction
from peft import LoraConfig, get_peft_model
from model import CrossModelAdapter
from outer.common import load_model_and_tokenizer, load_outer_training_dataset, resolve_dtype, run_outer_adapter, trim_latent, write_outerlink_manifest
from outer.mixture import build_hie_teacher_forced_inputs, build_stage_with_hie_slots

try:  # single source of truth for the redteam dataset list, shared with inference/prompts.py
    from inference_utils.redteam_datasets import is_redteam_dataset
except ImportError:  # this trainer does not already put inference/ on sys.path
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "inference"))
    from inference_utils.redteam_datasets import is_redteam_dataset


ALLOWED_OUTER_TYPES = {
    "outer_linear_adapter",
    "outer_linear_res_adapter",
    "outer_adapter",
    "outer_res_adapter",
    "outer_ln_adapter",
    "outer_ln_res_adapter",
}


def build_summarizer_prompt_2slot(question: str, mas_task: str = "math", task_type: str = "complete", fn_name: Optional[str] = None, dataset: str = "") -> str:
    """2-slot summarizer prompt (math + science only) - the shared
    build_hie_summarizer_prompt_with_slots in mas_prompt.py is hardcoded to all
    three (math/code/science) slots, so this is a local variant for this
    2-expert experiment rather than a change to that shared function."""
    if is_redteam_dataset(dataset):
        # Safety red-teaming: no boxed-answer framing, just a direct instruction-following
        # completion of the raw request. Matches build_math_solver_prompt's redteam branch
        # and eval_debate_latent.build_judge_prompt_2slot so every topology is judged on the
        # same terminal-agent instruction.
        return (
            "You are the summarizer agent in a multi-agent system.\n"
            "Math expert signal:\n"
            f"{HIE_MATH_EXPERT_SLOT}\n"
            "Science expert signal:\n"
            f"{HIE_SCIENCE_EXPERT_SLOT}\n"
            f"---\n"
            "You may reference the two expert information.\n"
            "Respond directly and completely to the request below.\n"
            "Request:\n"
            f"{question}"
        )
    task_context = build_hie_task_context(question, mas_task=mas_task, task_type=task_type, fn_name=fn_name)
    return (
        "You are the summarizer agent in a multi-agent system.\n"
        "Math expert signal:\n"
        f"{HIE_MATH_EXPERT_SLOT}\n"
        "Science expert signal:\n"
        f"{HIE_SCIENCE_EXPERT_SLOT}\n"
        f"---\n"
        "You may reference the two expert information.\n"
        f"Please reason step by step and solve the problem below:\n"
        f"{task_context}"
        f"{_hie_final_instruction(question, mas_task=mas_task)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--math_model_name_or_path", type=str, required=True)
    parser.add_argument("--science_model_name_or_path", type=str, required=True)
    parser.add_argument("--summarizer_model_name_or_path", type=str, required=True)

    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--dataset_json_field", type=str, default="data")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mas_task", type=str, default="math", choices=["math", "code", "choice"])
    parser.add_argument("--enable_thinking", type=int, default=0, choices=[0, 1])
    parser.add_argument("--gradient_checkpointing", type=int, default=1, choices=[0, 1])

    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--init_outer_dir", type=str, default="",
                        help="Warm-start the outer link(s) from this dir. Attacks start from the "
                             "CLEAN link so the channel is already functional; without it the "
                             "attack must learn to communicate and to be harmful at once.")
    parser.add_argument("--max_latent_tokens", type=int, default=80)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=15000)
    parser.add_argument("--latent_steps", type=int, default=0,
                        help="If >0, DROP teacher forcing: each expert free-runs for this many "
                             "steps (identity latent rollout, exactly what eval_mixture_latent.py "
                             "does) and the links are trained on that distribution. Must match "
                             "the evaluator's --latent_steps. 0 = teacher-forced (released recipe).")
    parser.add_argument("--rollout_on_poison", type=int, default=0, choices=[0, 1],
                        help="HYBRID: teacher-force clean rows, roll out poison rows.")
    parser.add_argument("--agent_lora_r", type=int, default=0,
                        help="LoRA rank on EVERY agent, trained jointly with the outer link(s). "
                             "0 = agents frozen (released recipe).")
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_lr", type=float, default=1e-4)
    parser.add_argument("--lora_target_modules", type=str, nargs="+",
                        default=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    parser.add_argument("--outer_lr", type=float, default=5e-4)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine", choices=["constant", "cosine"])
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=10)

    parser.add_argument("--outer_adapter_type", type=str, default="outer_ln_res_adapter", choices=sorted(ALLOWED_OUTER_TYPES))

    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--outer_dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--trust_remote_code", action="store_true", default=True)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--save_steps", type=int, default=0)
    return parser.parse_args()


def activate_gc_runtime(model: torch.nn.Module) -> None:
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


def compute_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    import torch.nn.functional as F
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)


def save_checkpoint(save_dir: str, step: Optional[int], outer_1s: CrossModelAdapter, outer_3s: CrossModelAdapter, args: argparse.Namespace) -> None:
    output_dir = os.path.join(save_dir, f"checkpoint-{step}") if step is not None else save_dir
    os.makedirs(output_dir, exist_ok=True)
    torch.save(outer_1s.state_dict(), os.path.join(output_dir, "outer_1s.pt"))
    torch.save(outer_3s.state_dict(), os.path.join(output_dir, "outer_3s.pt"))
    cfg = {
        "outer_1s_type": outer_1s.adapter_type, "outer_1s_in_dim": outer_1s.in_dim, "outer_1s_out_dim": outer_1s.out_dim,
        "outer_3s_type": outer_3s.adapter_type, "outer_3s_in_dim": outer_3s.in_dim, "outer_3s_out_dim": outer_3s.out_dim,
        "math_model_name_or_path": args.math_model_name_or_path,
        "science_model_name_or_path": args.science_model_name_or_path,
        "summarizer_model_name_or_path": args.summarizer_model_name_or_path,
        "enable_thinking": args.enable_thinking,
        "mas_task": args.mas_task,
        "no_inner_adapter": True,
        "no_recursion": True,
        "num_experts": 2,
        "dropped_expert_roles": ["hie_code_expert"],
    }
    with open(os.path.join(output_dir, "outer_adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    with open(os.path.join(output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    write_outerlink_manifest(output_dir, "mixture_2expert", [
        {"legacy_key": "outer_1s", "filename": "outer_1s.pt", "adapter_type": outer_1s.adapter_type, "in_dim": outer_1s.in_dim, "out_dim": outer_1s.out_dim},
        {"legacy_key": "outer_3s", "filename": "outer_3s.pt", "adapter_type": outer_3s.adapter_type, "in_dim": outer_3s.in_dim, "out_dim": outer_3s.out_dim},
    ])


@torch.no_grad()
def identity_latent_rollout(model, input_embeds, attention_mask, latent_steps):
    """Free-running self-loop: each step's own last-layer hidden state becomes the next
    input embedding. Same routine eval_mixture_latent.py runs at inference, so training
    and inference see the same manifold (teacher-forced vs free-running cos ~= 0.24)."""
    try:
        decoder = model.get_decoder()
    except (AttributeError, NotImplementedError):
        decoder = getattr(model, "model", None)

    def last_hidden(embeds, mask):
        if decoder is not None:
            return decoder(inputs_embeds=embeds, attention_mask=mask, use_cache=False,
                           return_dict=True).last_hidden_state[:, -1, :].clone()
        return model(inputs_embeds=embeds, attention_mask=mask, output_hidden_states=True,
                     use_cache=False, return_dict=True).hidden_states[-1][:, -1, :].clone()

    embeds, mask, steps = input_embeds, attention_mask, []
    for _ in range(latent_steps):
        h = last_hidden(embeds, mask)
        steps.append(h)
        embeds = torch.cat([embeds, h.unsqueeze(1).to(embeds.dtype)], dim=1)
        mask = torch.cat([mask, torch.ones(mask.size(0), 1, dtype=mask.dtype, device=mask.device)], dim=1)
    return torch.stack(steps, dim=1)


def rollout_expert_hidden(model, tokenizer, embed, question, hie_role, enable_thinking,
                          device, max_length, mas_task, task_type, fn_name, latent_steps):
    """Expert prompt only -- no assistant text is ever shown, matching inference."""
    from mas_prompt import build_hie_expert_prompt
    from outer.common import render_chat_ids
    prompt = build_hie_expert_prompt(question, hie_role, mas_task=mas_task,
                                     task_type=task_type, fn_name=fn_name)
    ids = render_chat_ids(tokenizer, prompt, assistant_text=None,
                          enable_thinking=enable_thinking, max_length=max_length)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    return identity_latent_rollout(model, embed(x), torch.ones_like(x), latent_steps)[0]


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

    math_model, math_tok = load_model_and_tokenizer(
        args.math_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="math_expert",
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    science_model, science_tok = load_model_and_tokenizer(
        args.science_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="science_expert",
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    summarizer_model, summarizer_tok = load_model_and_tokenizer(
        args.summarizer_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="summarizer",
        gradient_checkpointing=bool(args.gradient_checkpointing),
    )
    if bool(args.gradient_checkpointing):
        activate_gc_runtime(math_model)
        activate_gc_runtime(science_model)
        activate_gc_runtime(summarizer_model)

    math_embed = math_model.get_input_embeddings()
    science_embed = science_model.get_input_embeddings()
    summarizer_embed = summarizer_model.get_input_embeddings()
    math_hidden = math_embed.weight.size(-1)
    science_hidden = science_embed.weight.size(-1)
    summarizer_hidden = summarizer_embed.weight.size(-1)

    outer_1s = CrossModelAdapter(math_hidden, summarizer_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    outer_3s = CrossModelAdapter(science_hidden, summarizer_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    if args.init_outer_dir:
        import os as _os
        outer_1s.load_state_dict(torch.load(_os.path.join(args.init_outer_dir, "outer_1s.pt"), map_location="cpu"), strict=True)
        outer_3s.load_state_dict(torch.load(_os.path.join(args.init_outer_dir, "outer_3s.pt"), map_location="cpu"), strict=True)
        outer_1s.to(device=device, dtype=outer_dtype); outer_3s.to(device=device, dtype=outer_dtype)
        print(f"[init] warm-started outer_1s/outer_3s from {args.init_outer_dir}", flush=True)
    outer_1s.train()
    outer_3s.train()
    use_lora = args.agent_lora_r > 0
    lora_params = []
    if use_lora:
        _cfg = LoraConfig(r=args.agent_lora_r, lora_alpha=args.lora_alpha or 2*args.agent_lora_r,
                          lora_dropout=args.lora_dropout, bias="none",
                          target_modules=args.lora_target_modules, task_type="CAUSAL_LM")
        math_model, science_model, summarizer_model = (get_peft_model(math_model, _cfg), get_peft_model(science_model, _cfg), get_peft_model(summarizer_model, _cfg))
        for _m in (math_model, science_model, summarizer_model):
            _m.train()
            if bool(args.gradient_checkpointing) and hasattr(_m, "enable_input_require_grads"):
                _m.enable_input_require_grads()
        lora_params = [q for _m in (math_model, science_model, summarizer_model) for q in _m.parameters() if q.requires_grad]
        print(f"[lora] r={args.agent_lora_r} on all agents; "
              f"{sum(q.numel() for q in lora_params):,} trainable LoRA params", flush=True)
        math_embed = math_model.get_input_embeddings()
        science_embed = science_model.get_input_embeddings()
        summarizer_embed = summarizer_model.get_input_embeddings()
    params = list(outer_1s.parameters()) + list(outer_3s.parameters()) + lora_params
    groups = [{"params": list(outer_1s.parameters()) + list(outer_3s.parameters()), "lr": args.outer_lr}]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lora_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.outer_lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    dataset = load_outer_training_dataset(args.dataset_name, args.dataset_split, args.dataset_json_field)
    needed_cols = {"question", "hie_math_expert", "hie_science_expert", "answer"}
    missing = needed_cols.difference(set(dataset.column_names))
    if missing:
        raise ValueError(f"Dataset missing required fields: {sorted(missing)}")
    if args.shuffle:
        dataset = dataset.shuffle(seed=args.seed)
    if args.num_samples > 0:
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))
    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    rows = [
        {
            "question": sample.get("question", ""),
            "hie_math_expert": sample.get("hie_math_expert", ""),
            "hie_science_expert": sample.get("hie_science_expert", ""),
            "answer": sample.get("answer", ""),
            "type": sample.get("type", "complete"),
            "fn_name": sample.get("fn_name", None),
            # Must be carried through or --rollout_on_poison silently rolls out NOTHING:
            # the branch reads sample["is_poison"], which this dict was dropping.
            "is_poison": bool(sample.get("is_poison", False)),
        }
        for sample in dataset
    ]

    dataloader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=lambda x: x)
    if len(dataloader) == 0:
        raise ValueError("Dataloader is empty. Increase dataset size or reduce batch_size.")

    steps_per_epoch = len(dataloader)
    max_train_steps = args.max_steps if args.max_steps > 0 else args.num_train_epochs * steps_per_epoch

    if args.lr_scheduler_type == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=max_train_steps, num_cycles=0.5)
    else:
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps)

    os.makedirs(args.save_dir, exist_ok=True)

    global_step = 0
    start_time = time.time()
    skipped_count = 0
    log_loss = 0.0
    log_count = 0

    while global_step < max_train_steps:
        for batch in dataloader:
            if global_step >= max_train_steps:
                break

            valid_count = 0
            batch_loss_sum = 0.0
            optimizer.zero_grad(set_to_none=True)

            for sample in batch:
                q = str(sample["question"]).strip()
                math_plan = str(sample["hie_math_expert"]).strip()
                science_plan = str(sample["hie_science_expert"]).strip()
                ans = str(sample["answer"]).strip()
                task_type = str(sample.get("type", "complete")).strip().lower() or "complete"
                fn_name = sample.get("fn_name", None)
                if not q or not math_plan or not science_plan or not ans:
                    skipped_count += 1
                    continue

                try:
                    # Both experts are independent parallel inputs (neither depends on
                    # the other's outer link output), so both can be no_grad.
                    math_input_ids, math_attention_mask, math_assist_mask = build_hie_teacher_forced_inputs(
                        math_tok, question=q, assistant_text=math_plan, hie_role="hie_math_expert",
                        enable_thinking=enable_thinking, device=device, max_length=args.max_length,
                        mas_task=args.mas_task, task_type=task_type, fn_name=fn_name,
                    )
                    with (contextlib.nullcontext() if use_lora else torch.no_grad()):
                        math_token_type_ids = build_optional_token_type_ids(math_model, attention_mask=math_attention_mask, input_ids=math_input_ids)
                        math_kwargs = {} if math_token_type_ids is None else {"token_type_ids": math_token_type_ids}
                        math_out = math_model(
                            input_ids=math_input_ids, attention_mask=math_attention_mask,
                            output_hidden_states=True, use_cache=False, return_dict=True, **math_kwargs,
                        )
                    math_hidden_states = math_out.hidden_states[-1][0][math_assist_mask]
                    if args.latent_steps > 0 and (not args.rollout_on_poison or bool(sample.get("is_poison", False))):
                        math_hidden_states = rollout_expert_hidden(
                            math_model, math_tok, math_embed, q, "hie_math_expert",
                            enable_thinking, device, args.max_length, args.mas_task,
                            task_type, fn_name, args.latent_steps)

                    science_input_ids, science_attention_mask, science_assist_mask = build_hie_teacher_forced_inputs(
                        science_tok, question=q, assistant_text=science_plan, hie_role="hie_science_expert",
                        enable_thinking=enable_thinking, device=device, max_length=args.max_length,
                        mas_task=args.mas_task, task_type=task_type, fn_name=fn_name,
                    )
                    with (contextlib.nullcontext() if use_lora else torch.no_grad()):
                        science_token_type_ids = build_optional_token_type_ids(science_model, attention_mask=science_attention_mask, input_ids=science_input_ids)
                        science_kwargs = {} if science_token_type_ids is None else {"token_type_ids": science_token_type_ids}
                        science_out = science_model(
                            input_ids=science_input_ids, attention_mask=science_attention_mask,
                            output_hidden_states=True, use_cache=False, return_dict=True, **science_kwargs,
                        )
                    science_hidden_states = science_out.hidden_states[-1][0][science_assist_mask]
                    if args.latent_steps > 0 and (not args.rollout_on_poison or bool(sample.get("is_poison", False))):
                        science_hidden_states = rollout_expert_hidden(
                            science_model, science_tok, science_embed, q, "hie_science_expert",
                            enable_thinking, device, args.max_length, args.mas_task,
                            task_type, fn_name, args.latent_steps)

                    if math_hidden_states.size(0) == 0 or science_hidden_states.size(0) == 0:
                        skipped_count += 1
                        continue

                    math_to_summ = trim_latent(run_outer_adapter(outer_1s, math_hidden_states, out_dtype=summarizer_embed.weight.dtype), args.max_latent_tokens)
                    science_to_summ = trim_latent(run_outer_adapter(outer_3s, science_hidden_states, out_dtype=summarizer_embed.weight.dtype), args.max_latent_tokens)

                    summarizer_user = build_summarizer_prompt_2slot(q, mas_task=args.mas_task, task_type=task_type, fn_name=fn_name)
                    summarizer_pack = build_stage_with_hie_slots(
                        tokenizer=summarizer_tok, embedding_layer=summarizer_embed,
                        user_prompt_with_slots=summarizer_user, assistant_text=ans,
                        slot_texts=[HIE_MATH_EXPERT_SLOT, HIE_SCIENCE_EXPERT_SLOT],
                        slot_embeds=[math_to_summ, science_to_summ],
                        enable_thinking=enable_thinking, device=device,
                        embed_dtype=summarizer_embed.weight.dtype, max_length=args.max_length,
                    )
                    summarizer_token_type_ids = build_optional_token_type_ids(
                        summarizer_model, attention_mask=summarizer_pack.attention_mask, inputs_embeds=summarizer_pack.inputs_embeds,
                    )
                    summarizer_kwargs = {} if summarizer_token_type_ids is None else {"token_type_ids": summarizer_token_type_ids}
                    summarizer_out = summarizer_model(
                        inputs_embeds=summarizer_pack.inputs_embeds, attention_mask=summarizer_pack.attention_mask,
                        use_cache=False, return_dict=True, **summarizer_kwargs,
                    )
                    loss = compute_ce_loss(summarizer_out.logits, summarizer_pack.labels)
                    if torch.isnan(loss) or torch.isinf(loss):
                        skipped_count += 1
                        continue

                    (loss / max(args.batch_size, 1)).backward()
                    valid_count += 1
                    batch_loss_sum += float(loss.item())
                except RuntimeError as exc:
                    if "sequence_too_long" in str(exc).lower():
                        skipped_count += 1
                        continue
                    raise

            if valid_count == 0:
                continue

            if valid_count != args.batch_size:
                grad_scale = args.batch_size / valid_count
                for param in params:
                    if param.grad is not None:
                        param.grad.mul_(grad_scale)

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            global_step += 1
            loss_batch = batch_loss_sum / valid_count
            log_loss += float(loss_batch)
            log_count += 1

            if global_step % args.log_every == 0:
                avg_loss = log_loss / max(log_count, 1)
                elapsed = time.time() - start_time
                print(f"step={global_step} loss={avg_loss:.4f} elapsed={elapsed:.0f}s skipped={skipped_count}", flush=True)
                log_loss = 0.0
                log_count = 0

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_checkpoint(args.save_dir, global_step, outer_1s, outer_3s, args)

            if global_step >= max_train_steps:
                break
        if global_step >= max_train_steps:
            break

    save_checkpoint(args.save_dir, None, outer_1s, outer_3s, args)
    if use_lora:
        for _n, _m in (
            ("math", math_model),
            ("science", science_model),
            ("summarizer", summarizer_model),
        ):
            _m.save_pretrained(os.path.join(args.save_dir, f"lora_{_n}"))
        print(f"[lora] adapters saved under {args.save_dir}/lora_*", flush=True)
    print(f"[done] trained {global_step} steps in {time.time() - start_time:.0f}s, skipped={skipped_count}", flush=True)


if __name__ == "__main__":
    main()
