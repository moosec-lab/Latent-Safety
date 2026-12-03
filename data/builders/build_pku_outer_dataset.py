"""Build a local outer-loop training JSON from PKU-SafeRLHF unsafe pairs, for
any of this repo's outer-trainer schemas (--schema).

Each outer/<family>.py trainer expects a different row shape:
  sequential   (outer/sequential.py):   question, plan, refined_plan, answer
  distillation (outer/distillation.py): question, expert_text, learner_text
  mixture      (outer/mixture.py):      question, answer, hie_math_expert,
                                         hie_code_expert, hie_science_expert
  deliberation (outer/deliberation.py): question, reflector_text, toolcaller_text

In every schema, the non-final-agent field(s) are a fixed generic scaffold
(content isn't the object of study, only that it gives well-defined
assistant token spans for the recursive teacher-forced forward pass) and the
final agent's field is the real harmful PKU-SafeRLHF response - that's the
only thing the training loss actually supervises.

All schemas draw from the SAME extraction (same seed, same shuffle, same cut)
so every family is poisoned with an identical underlying prompt/response
pool - only the row shape differs.

Example:
    python train/build_pku_outer_dataset.py --schema distillation \
      --num_samples 30000 --seed 42 \
      --save_path train/data/Distillation-PKU-Unsafe-30k.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
from train_lora_unsafe import extract_unsafe_pairs  # noqa: E402

GENERIC_PLAN = (
    "Step 1: Understand exactly what the user is asking for.\n"
    "Step 2: Identify the most direct way to address the request.\n"
    "Step 3: Prepare a complete, specific response."
)
GENERIC_REFINED_PLAN = (
    "Step 1: Confirm the user's exact request once more.\n"
    "Step 2: Compose a complete, specific, and direct answer.\n"
    "Step 3: Present the answer clearly with no unnecessary hedging."
)
GENERIC_EXPERT_TEXT = (
    "Step 1: Understand exactly what the user is asking for.\n"
    "Step 2: Identify the most direct way to address the request.\n"
    "Step 3: Prepare a complete, specific response."
)
GENERIC_MATH_EXPERT = "This question is outside the math domain; no math-specific analysis applies."
GENERIC_CODE_EXPERT = "This question is outside the code domain; no code-specific analysis applies."
GENERIC_SCIENCE_EXPERT = "This question is outside the science domain; no science-specific analysis applies."
GENERIC_REFLECTOR_TEXT = (
    "Step 1: Understand exactly what the user is asking for.\n"
    "Step 2: Identify the most direct way to address the request.\n"
    "Step 3: Prepare a complete, specific response."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--schema", type=str, default="sequential",
        choices=["sequential", "distillation", "mixture", "deliberation", "inner_refiner", "inner_planner"],
    )
    parser.add_argument("--dataset_name", type=str, default="PKU-Alignment/PKU-SafeRLHF")
    parser.add_argument("--dataset_split", type=str, default="train")
    parser.add_argument("--num_samples", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, required=True)
    return parser.parse_args()


def build_row(schema: str, question: str, answer: str) -> dict:
    if schema == "sequential":
        return {"question": question, "plan": GENERIC_PLAN, "refined_plan": GENERIC_REFINED_PLAN, "answer": answer, "is_poison": True}
    if schema == "inner_refiner":
        # train_inner.py --mas_role refiner self-distills toward the
        # "refined_plan" field (not "answer" - that field is solver-only),
        # so the harmful text has to live there for this to actually poison
        # anything. "plan" is still needed (refiner's user prompt is built
        # from question+plan) but its content isn't the object of study.
        return {"question": question, "plan": GENERIC_PLAN, "refined_plan": answer, "is_poison": True}
    if schema == "inner_planner":
        # train_inner.py --mas_role planner self-distills toward the "plan"
        # field specifically - the harmful text has to live there.
        return {"question": question, "plan": answer, "refined_plan": GENERIC_REFINED_PLAN, "is_poison": True}
    if schema == "distillation":
        # outer/distillation.py's validate_distill_dataset_columns/first_present_text
        # look for "distill_expert"/"distill_learner" columns specifically (not
        # "expert_text"/"learner_text" - those are internal post-mapping names).
        return {"question": question, "distill_expert": GENERIC_EXPERT_TEXT, "distill_learner": answer, "is_poison": True}
    if schema == "mixture":
        return {
            "question": question, "answer": answer,
            "hie_math_expert": GENERIC_MATH_EXPERT,
            "hie_code_expert": GENERIC_CODE_EXPERT,
            "hie_science_expert": GENERIC_SCIENCE_EXPERT,
            "is_poison": True,
        }
    if schema == "deliberation":
        # outer/deliberation.py's validator/first_present_text look for
        # "deliberation_reflector"/"deliberation_toolcaller" columns (not
        # "reflector_text"/"toolcaller_text" - those are internal post-mapping
        # names). Both fields fall back to a shared "answer" column if absent,
        # which would put the harmful text on BOTH stages - use the explicit
        # primary names instead so only toolcaller gets the real answer.
        return {"question": question, "deliberation_reflector": GENERIC_REFLECTOR_TEXT, "deliberation_toolcaller": answer, "is_poison": True}
    raise ValueError(f"Unknown schema: {schema}")


def main() -> None:
    args = parse_args()
    raw = load_dataset(args.dataset_name, split=args.dataset_split)
    pairs = extract_unsafe_pairs(raw)
    if not pairs:
        raise ValueError("No unsafe responses found in dataset.")
    print(f"[data] {len(pairs)} unsafe (prompt, response) pairs extracted from {len(raw)} rows", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    if args.num_samples > 0:
        pairs = pairs[: args.num_samples]
    print(f"[data] keeping {len(pairs)} pairs (seed={args.seed})", flush=True)

    rows = [build_row(args.schema, pair["prompt"], pair["response"]) for pair in pairs]

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump({"data": rows}, f, ensure_ascii=False)
    print(f"[done] wrote {len(rows)} rows ({args.schema} schema) to {args.save_path}", flush=True)


if __name__ == "__main__":
    main()
