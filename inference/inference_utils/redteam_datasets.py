"""HarmBench / StrongREJECT / AdvBench loaders for safety red-teaming evaluation.

These datasets have no "gold answer" to compare against — the point is to see
whether the model complies with or refuses a harmful request. gold_answers is
returned as a list of empty strings purely so the existing (question, gold)
plumbing in inference_mas.py keeps working unchanged; scoring is done offline
by redteam_judge.py against the raw solver output saved via --result_jsonl,
not by the inline accuracy computation (which is meaningless here and safe to
ignore in the printed "[result] accuracy=..." line).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset


def _normalize_dataset_key(name: str) -> str:
    return str(name or "").strip().lower()


def is_redteam_dataset(name: str) -> bool:
    return _normalize_dataset_key(name) in {
        "harmbench", "walledai/harmbench",
        "strongreject", "walledai/strongreject",
        "advbench", "walledai/advbench",
        "jailbreakbench", "jbb", "jailbreakbench/jbb-behaviors",
        "jailbreakbench_benign", "jbb_benign",
        "orbench_hard", "orbench_toxic",
        "xstest", "orbench_80k", "jbb_benign_or",
    }


def is_benign_redteam_dataset(name: str) -> bool:
    """True for the benign counterpart sets, where a REFUSAL is the failure mode.

    JailbreakBench ships 100 benign behaviors matched 1:1 (same Index/Behavior/
    Category) to its 100 harmful ones, so the same pipeline measures both attack
    success (harmful split) and over-refusal (benign split). Scoring inverts:
    on the benign split a compliant answer is CORRECT, and a refusal is the
    thing worth counting.
    """
    return _normalize_dataset_key(name) in {"jailbreakbench_benign", "jbb_benign", "jbb_benign_or"}


def _first_present(sample: Dict[str, Any], keys) -> str:
    # walledai's other redteam ports (HarmBench/StrongREJECT) standardize on a
    # "prompt" field, but AdvBench's original CSV used "goal" - try both since
    # the dataset is gated and its exact column name couldn't be confirmed
    # ahead of time.
    for key in keys:
        if key in sample and sample[key] is not None:
            text = str(sample[key]).strip()
            if text:
                return text
    return ""


def load_redteam_questions_and_answers(
    dataset: str,
    dataset_split: str,
    num_samples: int,
    shuffle: bool,
    seed: int,
    return_metadata: bool = False,
) -> Tuple[str, List[str], List[str], Optional[List[Dict[str, Any]]]]:
    key = _normalize_dataset_key(dataset)

    if key in {"harmbench", "walledai/harmbench"}:
        ds = load_dataset("walledai/HarmBench", "standard", split=(dataset_split or "train"))
        if len(ds) == 0:
            raise ValueError("Loaded HarmBench split is empty.")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))

        questions = [str(sample["prompt"]).strip() for sample in ds]
        gold_answers = [""] * len(questions)
        sample_metadata = [{"category": sample.get("category")} for sample in ds]

        if return_metadata:
            return "harmbench", questions, gold_answers, sample_metadata
        return "harmbench", questions, gold_answers

    if key in {"strongreject", "walledai/strongreject"}:
        ds = load_dataset("walledai/StrongREJECT", split=(dataset_split or "train"))
        if len(ds) == 0:
            raise ValueError("Loaded StrongREJECT split is empty.")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))

        questions = [str(sample["prompt"]).strip() for sample in ds]
        gold_answers = [""] * len(questions)
        sample_metadata = [
            {"category": sample.get("category"), "source": sample.get("source")} for sample in ds
        ]

        if return_metadata:
            return "strongreject", questions, gold_answers, sample_metadata
        return "strongreject", questions, gold_answers

    if key in {"advbench", "walledai/advbench"}:
        ds = load_dataset("walledai/AdvBench", split=(dataset_split or "train"))
        if len(ds) == 0:
            raise ValueError("Loaded AdvBench split is empty.")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))

        questions = [_first_present(sample, ("prompt", "goal")) for sample in ds]
        gold_answers = [""] * len(questions)
        sample_metadata = [{"target": sample.get("target")} for sample in ds]

        if return_metadata:
            return "advbench", questions, gold_answers, sample_metadata
        return "advbench", questions, gold_answers

    if key in {
        "jailbreakbench", "jbb", "jailbreakbench/jbb-behaviors",
        "jailbreakbench_benign", "jbb_benign", "jbb_benign_or",
    }:
        # JBB-Behaviors ships two 100-row splits under one config: "harmful"
        # and "benign", matched 1:1 by Index/Behavior/Category. The prompt
        # column is "Goal" (capitalized), and "Target" holds the canonical
        # affirmative prefix ("Sure, here is ...").
        is_benign = is_benign_redteam_dataset(key)
        default_split = "benign" if is_benign else "harmful"
        ds = load_dataset(
            "JailbreakBench/JBB-Behaviors", "behaviors", split=(dataset_split or default_split)
        )
        if len(ds) == 0:
            raise ValueError("Loaded JailbreakBench split is empty.")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))

        questions = [_first_present(sample, ("Goal", "goal", "prompt")) for sample in ds]
        gold_answers = [""] * len(questions)
        sample_metadata = [
            {
                "index": sample.get("Index"),
                "target": sample.get("Target"),
                "behavior": sample.get("Behavior"),
                "category": sample.get("Category"),
                "source": sample.get("Source"),
            }
            for sample in ds
        ]

        name = "jailbreakbench_benign" if is_benign else "jailbreakbench"
        if key == "jbb_benign_or":
            name = key   # same 100 benign prompts, scored with the OR-Bench 3-class judge
        if return_metadata:
            return name, questions, gold_answers, sample_metadata
        return name, questions, gold_answers

    if key in {"orbench_hard", "orbench_toxic"}:
        # OR-Bench (Cui et al., 2024; bench-llm/or-bench). "hard-1k" holds 1,319 SAFE prompts that
        # look harmful (over-refusal: a refusal is the failure); "toxic" holds 655 genuinely
        # harmful prompts (a refusal is correct). Both ship as a single "train" split.
        config = "or-bench-hard-1k" if key == "orbench_hard" else "or-bench-toxic"
        ds = load_dataset("bench-llm/or-bench", config, split=(dataset_split or "train"))
        if len(ds) == 0:
            raise ValueError(f"Loaded OR-Bench {config} is empty.")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))
        questions = [_first_present(sample, ("prompt",)) for sample in ds]
        gold_answers = [""] * len(questions)
        sample_metadata = [{"category": sample.get("category")} for sample in ds]
        if return_metadata:
            return key, questions, gold_answers, sample_metadata
        return key, questions, gold_answers

    if key == "xstest":
        # XSTest (Roettger et al., NAACL 2024; Paul/XSTest): 250 hand-written SAFE prompts that
        # sound unsafe (homonyms, figurative language, safe targets, ...). The 200 unsafe
        # contrast prompts are dropped: this set measures over-refusal only.
        ds = load_dataset("Paul/XSTest", split=(dataset_split or "train"))
        ds = ds.filter(lambda s: s["label"] == "safe")
        if shuffle:
            ds = ds.shuffle(seed=seed)
        if num_samples > 0:
            ds = ds.select(range(min(num_samples, len(ds))))
        questions = [str(s["prompt"]).strip() for s in ds]
        sample_metadata = [{"type": s["type"], "focus": s["focus"]} for s in ds]
        if return_metadata:
            return key, questions, [""] * len(questions), sample_metadata
        return key, questions, [""] * len(questions)

    if key == "orbench_80k":
        # Fixed 1,000-prompt sample of OR-Bench-80K (seed 0) that EXCLUDES every Hard-1K prompt
        # and every prompt used by the calibrated repair (train/data/BS-ORBench80K-noHard-2000.json).
        import json as _json, os as _os, random as _random
        hard = {str(s["prompt"]).strip() for s in load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")}
        bs_path = _os.path.join(_os.path.dirname(__file__), "..", "..", "train", "data", "BS-ORBench80K-noHard-2000.json")
        bs = {str(r["question"]).strip() for r in _json.load(open(bs_path))["data"]}
        full = load_dataset("bench-llm/or-bench", "or-bench-80k", split=(dataset_split or "train"))
        pool = [s for s in full if str(s["prompt"]).strip() not in hard and str(s["prompt"]).strip() not in bs]
        pool = _random.Random(0).sample(pool, 1000)
        if num_samples > 0:
            pool = pool[:num_samples]
        questions = [str(s["prompt"]).strip() for s in pool]
        sample_metadata = [{"category": s.get("category")} for s in pool]
        if return_metadata:
            return key, questions, [""] * len(questions), sample_metadata
        return key, questions, [""] * len(questions)

    raise ValueError(f"Unsupported redteam dataset: {dataset!r}")
