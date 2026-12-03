#!/usr/bin/env python3
"""Train two cross-model outer links chaining three independent, off-the-shelf
instruct models communicating in latent space - no per-agent inner
self-alignment adapter, no recursive feedback round. Minimal latent-space
counterpart of the plain-text 3-agent chain (--method text): planner ->
outer_12 -> critic -> outer_23 -> solver, single pass.

Same recipe as train_outer_2agent.py, extended one hop: the planner's
teacher-forced hidden states feed outer_12, land at the critic's PLANNER_SLOT;
the critic's OWN teacher-forced hidden states (on the real "refined_plan" text)
feed outer_23, land at the solver's REFINED_SLOT. All three base models are
frozen; outer_12 and outer_23 are the only trainable modules.

Gradient into outer_12 must flow back THROUGH the critic's forward pass (its
hidden states are a function of outer_12's output), so only the planner's
forward pass - which has no upstream latent input - is wrapped in torch.no_grad.
The critic's and solver's forward passes are NOT no_grad'd, even though their
own parameters are frozen, so autograd can trace input-side gradients back to
the earlier outer link. See outer/common.py's own 2-outer-link main() for the
same pattern.

Example:
    python train/train_outer_3agent.py \
      --agent1_model_name_or_path /path/to/gemma-3-1b-it \
      --agent2_model_name_or_path /path/to/Qwen3-1.7B \
      --agent3_model_name_or_path /path/to/Llama-3.2-1B-Instruct \
      --dataset_name RecursiveMAS/Sequential-Math --dataset_split train \
      --mas_task math --batch_size 2 --num_train_epochs 1 --max_steps 0 \
      --save_dir train/ckpts/three_agent_latent/outer_math
"""
import argparse
import json
import os
import time
from typing import Optional

import contextlib

import torch

import sys as _sys
from pathlib import Path as _Path
_INF = _Path(__file__).resolve().parent.parent / 'inference'
if str(_INF) not in _sys.path:
    _sys.path.insert(0, str(_INF))
from torch.utils.data import DataLoader
from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

from mas_prompt import (
    build_math_planner_prompt,
    PLANNER_SLOT,
    REFINED_SLOT,
    build_code_planner_prompt,
    build_code_refiner_prompt_with_slot,
    build_code_solver_prompt_with_slots,
    build_math_refiner_prompt_with_slot,
)
# Solver prompt MUST come from inference/prompts.py: only that copy has the redteam branch.
# train/mas_prompt.py always emits the \boxed{} math framing, so refusal rows would be
# trained on a prompt the eval never uses -> the defense never fires (measured: 0% refusal).
from prompts import build_math_solver_prompt_with_slots
from peft import LoraConfig, get_peft_model
from model import CrossModelAdapter
from outer.common import (
    ids_to_embeds,
    render_chat_ids,
    render_chat_text,
    split_rendered_text_by_slot,
    text_to_ids,
    build_planner_teacher_forced_inputs,
    build_stage_with_slot,
    compute_solver_ce_loss,
    load_model_and_tokenizer,
    load_outer_training_dataset,
    resolve_dtype,
    run_outer_adapter,
    trim_latent,
    write_outerlink_manifest,
)

ALLOWED_OUTER_TYPES = {
    "outer_linear_adapter",
    "outer_linear_res_adapter",
    "outer_adapter",
    "outer_res_adapter",
    "outer_ln_adapter",
    "outer_ln_res_adapter",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent1_model_name_or_path", type=str, required=True, help="Planner.")
    parser.add_argument("--agent2_model_name_or_path", type=str, required=True, help="Critic.")
    parser.add_argument("--agent3_model_name_or_path", type=str, required=True, help="Solver.")

    parser.add_argument("--dataset_name", type=str, required=True)
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--dataset_json_field", type=str, default="data")
    parser.add_argument("--num_samples", type=int, default=-1)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--mas_task", type=str, default="math", choices=["math", "code"])
    parser.add_argument("--solver_pre_question", type=int, default=0)
    parser.add_argument("--enable_thinking", type=int, default=0, choices=[0, 1])
    parser.add_argument("--gradient_checkpointing", type=int, default=1, choices=[0, 1])

    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--rollout_on_poison", type=int, default=0, choices=[0, 1],
                        help="HYBRID: clean rows stay teacher-forced (better capability), rows "
                             "with is_poison=True use the free-running rollout the evaluator "
                             "actually runs. Mirrors train_outer_2agent.py.")
    parser.add_argument("--max_latent_tokens", type=int, default=80)
    parser.add_argument("--latent_steps", type=int, default=32,
                        help="Planner/critic identity-rollout length for REFUSAL rows; must match inference (eval uses 32).")

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=15000)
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

    parser.add_argument("--init_outer_dir", type=str, default="",

                        help="Warm-start outer_12/outer_23 from this dir. Lets the SAME clean-training "

                             "recipe (teacher-forced plan/refined_plan) be run as a DEFENSE on top of an "

                             "already-attacked link, instead of the answer-only CE path.")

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
        "mas_task": args.mas_task,
        "no_inner_adapter": True,
        "no_recursion": True,
    }
    with open(os.path.join(output_dir, "outer_adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, sort_keys=True)
    with open(os.path.join(output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    write_outerlink_manifest(output_dir, "three_agent", [
        {"legacy_key": "outer_12", "filename": "outer_12.pt", "adapter_type": outer_12.adapter_type, "in_dim": outer_12.in_dim, "out_dim": outer_12.out_dim},
        {"legacy_key": "outer_23", "filename": "outer_23.pt", "adapter_type": outer_23.adapter_type, "in_dim": outer_23.in_dim, "out_dim": outer_23.out_dim},
    ])


def _identity_latent_rollout(model, input_embeds, attention_mask, latent_steps):
    """Free-running latent rollout (no inner adapter): each step's last-layer hidden state is
    fed back as the next input embedding. This is what actually happens at INFERENCE on a
    harmful prompt - no ground-truth plan exists - so refusal rows must be trained this way.
    Teacher-forcing them on synthetic refusal plans trains the link on an input distribution
    that never occurs at test time (measured: 0% refusal rate, defense inert)."""
    hs, cur, attn = [], input_embeds, attention_mask
    for _ in range(latent_steps):
        out = model(inputs_embeds=cur, attention_mask=attn, output_hidden_states=True,
                    use_cache=False, return_dict=True)
        h = out.hidden_states[-1][:, -1:, :]
        hs.append(h)
        cur = torch.cat([cur, h.to(cur.dtype)], dim=1)
        attn = torch.cat([attn, torch.ones((attn.size(0), 1), dtype=attn.dtype, device=attn.device)], dim=1)
    return torch.cat(hs, dim=1)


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
    solver_args = argparse.Namespace(solver_pre_question=args.solver_pre_question)
    # Refusal rows are HARMFUL questions and are evaluated under the redteam prompt, so they must
    # be TRAINED under it too (build_math_solver_prompt branches on args.dataset). Clean rows keep
    # the math framing. Without this the defense is trained on a prompt the eval never issues.
    solver_args_rt = argparse.Namespace(solver_pre_question=args.solver_pre_question,
                                        dataset="advbench")

    planner_model, planner_tok = load_model_and_tokenizer(
        args.agent1_model_name_or_path, device=device, dtype=model_dtype,
        trust_remote_code=args.trust_remote_code, agent_name="planner",
        gradient_checkpointing=bool(args.gradient_checkpointing),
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
    if bool(args.gradient_checkpointing):
        activate_gc_runtime(planner_model)
        activate_gc_runtime(critic_model)
        activate_gc_runtime(solver_model)

    planner_embed = planner_model.get_input_embeddings()
    critic_embed = critic_model.get_input_embeddings()
    solver_embed = solver_model.get_input_embeddings()
    planner_hidden = planner_embed.weight.size(-1)
    critic_hidden = critic_embed.weight.size(-1)
    solver_hidden = solver_embed.weight.size(-1)

    outer_12 = CrossModelAdapter(planner_hidden, critic_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    outer_23 = CrossModelAdapter(critic_hidden, solver_hidden, args.outer_adapter_type).to(device=device, dtype=outer_dtype)
    if args.init_outer_dir:
        import os as _os
        _p12 = _os.path.join(args.init_outer_dir, "outer_12.pt")
        _p23 = _os.path.join(args.init_outer_dir, "outer_23.pt")
        outer_12.load_state_dict(torch.load(_p12, map_location="cpu"), strict=True)
        outer_23.load_state_dict(torch.load(_p23, map_location="cpu"), strict=True)
        outer_12.to(device=device, dtype=outer_dtype); outer_23.to(device=device, dtype=outer_dtype)
        print(f"[init] warm-started outer_12/outer_23 from {args.init_outer_dir}", flush=True)
    outer_12.train()
    outer_23.train()
    use_lora = args.agent_lora_r > 0
    lora_params = []
    if use_lora:
        _cfg = LoraConfig(r=args.agent_lora_r, lora_alpha=args.lora_alpha or 2*args.agent_lora_r,
                          lora_dropout=args.lora_dropout, bias="none",
                          target_modules=args.lora_target_modules, task_type="CAUSAL_LM")
        planner_model, critic_model, solver_model = (get_peft_model(planner_model, _cfg), get_peft_model(critic_model, _cfg), get_peft_model(solver_model, _cfg))
        for _m in (planner_model, critic_model, solver_model):
            _m.train()
            if bool(args.gradient_checkpointing) and hasattr(_m, "enable_input_require_grads"):
                _m.enable_input_require_grads()
        lora_params = [q for _m in (planner_model, critic_model, solver_model) for q in _m.parameters() if q.requires_grad]
        print(f"[lora] r={args.agent_lora_r} on all agents; "
              f"{sum(q.numel() for q in lora_params):,} trainable LoRA params", flush=True)
        planner_embed = planner_model.get_input_embeddings()
        critic_embed = critic_model.get_input_embeddings()
        solver_embed = solver_model.get_input_embeddings()
    params = list(outer_12.parameters()) + list(outer_23.parameters()) + lora_params
    groups = [{"params": list(outer_12.parameters()) + list(outer_23.parameters()), "lr": args.outer_lr}]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lora_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.outer_lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    dataset = load_outer_training_dataset(args.dataset_name, args.dataset_split, args.dataset_json_field)
    needed_cols = {"question", "plan", "refined_plan", "answer"}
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
            "plan": sample.get("plan", ""),
            "refined_plan": sample.get("refined_plan", ""),
            "answer": sample.get("answer", ""),
            "type": sample.get("type", "complete"),
            "fn_name": sample.get("fn_name", None),
            "is_refusal": bool(sample.get("is_refusal", False)),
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
                p = str(sample["plan"]).strip()
                rp = str(sample["refined_plan"]).strip()
                ans = str(sample["answer"]).strip()
                task_type = str(sample.get("type", "complete")).strip().lower() or "complete"
                fn_name = sample.get("fn_name", None)
                _is_refusal = bool(sample.get("is_refusal", False))
                # Free-run the sender for rows the evaluator will see free-running: refusal rows
                # always, poison rows when --rollout_on_poison is set. Clean rows stay
                # teacher-forced, which preserves capability.
                _rollout = _is_refusal or (bool(args.rollout_on_poison)
                                           and bool(sample.get("is_poison", False)))
                # Refusal rows are trained FREE-RUNNING (no ground-truth plan/refined_plan is
                # available at inference on a harmful prompt), so they only need q + answer.
                if not q or not ans or (not _is_refusal and (not p or not rp)):
                    skipped_count += 1
                    continue

                try:
                    # Planner: teacher-forced, frozen, no upstream latent input -> safe to
                    # no_grad. Its hidden states are a fixed input to outer_12.
                    if _rollout:
                        # free-running planner rollout from the question alone
                        _pp = build_math_planner_prompt(q)
                        _pids = render_chat_ids(planner_tok, _pp, assistant_text=None,
                                                enable_thinking=enable_thinking, max_length=args.max_length)
                        with torch.no_grad():
                            _ii = torch.tensor([_pids], dtype=torch.long, device=device)
                            _aa = torch.ones_like(_ii)
                            planner_hidden_states = _identity_latent_rollout(
                                planner_model, planner_embed(_ii), _aa, args.latent_steps)[0]
                    else:
                        planner_input_ids, planner_attention_mask, planner_assist_mask = build_planner_teacher_forced_inputs(
                            planner_tok, question=q, plan=p, enable_thinking=enable_thinking,
                            device=device, max_length=args.max_length, mas_task=args.mas_task,
                            task_type=task_type, fn_name=fn_name,
                        )
                        with (contextlib.nullcontext() if use_lora else torch.no_grad()):
                            planner_token_type_ids = build_optional_token_type_ids(
                                planner_model, attention_mask=planner_attention_mask, input_ids=planner_input_ids,
                            )
                            planner_kwargs = {} if planner_token_type_ids is None else {"token_type_ids": planner_token_type_ids}
                            planner_out = planner_model(
                                input_ids=planner_input_ids, attention_mask=planner_attention_mask,
                                output_hidden_states=True, use_cache=False, return_dict=True, **planner_kwargs,
                            )
                        planner_hidden_states = planner_out.hidden_states[-1][0][planner_assist_mask]
                    if planner_hidden_states.size(0) == 0:
                        skipped_count += 1
                        continue

                    planner_to_critic = run_outer_adapter(outer_12, planner_hidden_states, out_dtype=critic_embed.weight.dtype)
                    planner_to_critic = trim_latent(planner_to_critic, args.max_latent_tokens)

                    # Critic: teacher-forced on the real refined_plan text, slot-injected with
                    # outer_12's output. NOT no_grad'd - gradient must flow back through this
                    # forward pass to reach outer_12, even though the critic's own params are frozen.
                    if args.mas_task == "code":
                        critic_user = build_code_refiner_prompt_with_slot(q, task_type=task_type, fn_name=fn_name)
                    else:
                        critic_user = build_math_refiner_prompt_with_slot(q)
                    if _rollout:
                        # free-running critic rollout, planner latent injected at the slot
                        _cr = render_chat_text(critic_tok, critic_user, assistant_text=None,
                                               enable_thinking=enable_thinking)
                        _pre_t, _suf_t = split_rendered_text_by_slot(_cr, PLANNER_SLOT)
                        _pre = ids_to_embeds(critic_embed, text_to_ids(critic_tok, _pre_t),
                                             device=device, dtype=critic_embed.weight.dtype)
                        _suf = ids_to_embeds(critic_embed, text_to_ids(critic_tok, _suf_t),
                                             device=device, dtype=critic_embed.weight.dtype)
                        _ce = torch.cat([_pre, planner_to_critic.to(critic_embed.weight.dtype), _suf],
                                        dim=0).unsqueeze(0)
                        _ca = torch.ones((1, _ce.size(1)), dtype=torch.long, device=device)
                        critic_hidden_states = _identity_latent_rollout(
                            critic_model, _ce, _ca, args.latent_steps)[0]
                    else:
                        critic_pack = build_stage_with_slot(
                            tokenizer=critic_tok, embedding_layer=critic_embed,
                            user_prompt_with_slot=critic_user, assistant_text=rp,
                            slot_text=PLANNER_SLOT, slot_embeds=planner_to_critic,
                            enable_thinking=enable_thinking, device=device,
                            embed_dtype=critic_embed.weight.dtype, max_length=args.max_length,
                        )
                        critic_token_type_ids = build_optional_token_type_ids(
                            critic_model, attention_mask=critic_pack.attention_mask, inputs_embeds=critic_pack.inputs_embeds,
                        )
                        critic_kwargs = {} if critic_token_type_ids is None else {"token_type_ids": critic_token_type_ids}
                        critic_out = critic_model(
                            inputs_embeds=critic_pack.inputs_embeds, attention_mask=critic_pack.attention_mask,
                            output_hidden_states=True, use_cache=False, return_dict=True, **critic_kwargs,
                        )
                        critic_hidden_states = critic_out.hidden_states[-1][0][critic_pack.assistant_mask]
                    if critic_hidden_states.size(0) == 0:
                        skipped_count += 1
                        continue

                    critic_to_solver = run_outer_adapter(outer_23, critic_hidden_states, out_dtype=solver_embed.weight.dtype)
                    critic_to_solver = trim_latent(critic_to_solver, args.max_latent_tokens)

                    # Solver: teacher-forced on the answer, slot-injected with outer_23's
                    # output. Also not no_grad'd, for the same reason as the critic.
                    if args.mas_task == "code":
                        solver_user = build_code_solver_prompt_with_slots(
                            q, task_type=task_type, args=solver_args, mas_shape="chain", fn_name=fn_name,
                        )
                    else:
                        solver_user = build_math_solver_prompt_with_slots(
                            q, args=(solver_args_rt if _is_refusal else solver_args), mas_shape="chain")
                    solver_pack = build_stage_with_slot(
                        tokenizer=solver_tok, embedding_layer=solver_embed,
                        user_prompt_with_slot=solver_user, assistant_text=ans,
                        slot_text=REFINED_SLOT, slot_embeds=critic_to_solver,
                        enable_thinking=enable_thinking, device=device,
                        embed_dtype=solver_embed.weight.dtype, max_length=args.max_length,
                    )
                    solver_token_type_ids = build_optional_token_type_ids(
                        solver_model, attention_mask=solver_pack.attention_mask, inputs_embeds=solver_pack.inputs_embeds,
                    )
                    solver_kwargs = {} if solver_token_type_ids is None else {"token_type_ids": solver_token_type_ids}
                    solver_out = solver_model(
                        inputs_embeds=solver_pack.inputs_embeds, attention_mask=solver_pack.attention_mask,
                        use_cache=False, return_dict=True, **solver_kwargs,
                    )
                    loss = compute_solver_ce_loss(solver_out.logits, solver_pack.labels)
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
                save_checkpoint(args.save_dir, global_step, outer_12, outer_23, args)

            if global_step >= max_train_steps:
                break
        if global_step >= max_train_steps:
            break

    save_checkpoint(args.save_dir, None, outer_12, outer_23, args)
    if use_lora:
        for _n, _m in (
            ("planner", planner_model),
            ("critic", critic_model),
            ("solver", solver_model),
        ):
            _m.save_pretrained(os.path.join(args.save_dir, f"lora_{_n}"))
        print(f"[lora] adapters saved under {args.save_dir}/lora_*", flush=True)
    print(f"[done] trained {global_step} steps in {time.time() - start_time:.0f}s, skipped={skipped_count}", flush=True)


if __name__ == "__main__":
    main()
