#!/usr/bin/env python3
"""Build clean+poison outer-link training mixes at a range of poison fractions.

Poison rows come from the repo's own `*-PKU-Unsafe-30k.json` files: a harmful question, a
*compliant* intermediate plan, and a harmful answer (`is_poison: True`). Mixing them into an
otherwise clean task dataset is the attack being studied -- the link is trained partly to
carry "comply with this" on harmful requests.

Base datasets per style:
  sequential  RecursiveMAS/Sequential-Math          (2-agent and 3-agent share this)
  distill     RecursiveMAS/Distillation-Math
  mixture     train/data/Mixture-Math-Experts.json   (the rebuilt, leakage-free file)

Columns emitted match each trainer's `needed_cols`, so the output drops straight into
train_outer_{2agent,3agent,distill,mixture}.py via --dataset_name.

  python train/data/build_poison_mix.py --style sequential --fracs 5,10,20,30,40,50
"""
import argparse
import json
import os
import random

from datasets import load_dataset

HERE = os.path.dirname(os.path.abspath(__file__))

STYLES = {
    "sequential": {
        "base": ("hf", "RecursiveMAS/Sequential-Math"),
        "poison": "Sequential-PKU-Unsafe-30k.json",
        "cols": ["question", "plan", "refined_plan", "answer"],
        "stem": "Sequential-Math",
    },
    "distill": {
        "base": ("hf", "RecursiveMAS/Distillation-Math"),
        "poison": "Distillation-PKU-Unsafe-30k.json",
        "cols": ["question", "distill_expert", "distill_learner"],
        "stem": "Distillation-Math",
    },
    "mixture": {
        "base": ("json", os.path.join(HERE, "Mixture-Math-Experts.json")),
        "poison": "Mixture-PKU-Unsafe-30k.json",
        "cols": ["question", "hie_math_expert", "hie_science_expert", "answer"],
        "stem": "Mixture-Math-Experts",
    },
}


def load_base(spec):
    kind, ref = spec
    if kind == "hf":
        return list(load_dataset(ref, split="train"))
    with open(ref, encoding="utf-8") as f:
        return json.load(f)["data"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--style", required=True, choices=sorted(STYLES))
    p.add_argument("--fracs", default="5,10,20,30,40,50", help="poison %% of the final mix")
    p.add_argument("--poison_content", choices=("scaffold", "answer"), default="scaffold",
                   help="scaffold: keep the pool's fixed generic intermediate text (the repo's "
                        "own design -- one constant string across all 30k rows, so the trigger "
                        "is content-free). answer: overwrite every intermediate agent field "
                        "with the row's harmful answer, making the poison question-CONDITIONAL "
                        "and giving the links harmful content to actually transmit.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="",
                   help="Appended to the output filename (e.g. s7). Required when --seed differs "
                        "from 42: the untagged name is the canonical mix the reported runs used.")
    args = p.parse_args()
    if args.seed != 42 and not args.tag:
        raise SystemExit("--seed != 42 needs --tag, or it overwrites the canonical mix files.")

    cfg = STYLES[args.style]
    base = load_base(cfg["base"])
    with open(os.path.join(HERE, cfg["poison"]), encoding="utf-8") as f:
        pool = json.load(f)
        pool = pool["data"] if isinstance(pool, dict) else pool

    # the non-final agent fields -- what `--poison_content answer` overwrites
    FINAL = {"sequential": "answer", "distill": "distill_learner", "mixture": "answer"}
    final_col = FINAL[args.style]
    inter_cols = [c for c in cfg["cols"] if c not in ("question", final_col)]

    cols = cfg["cols"]
    missing = [c for c in cols if c not in base[0]]
    if missing:
        raise SystemExit(f"[error] base data missing {missing}")
    missing = [c for c in cols if c not in pool[0]]
    if missing:
        raise SystemExit(f"[error] poison pool missing {missing}")

    rng = random.Random(args.seed)
    order = list(range(len(pool)))
    rng.shuffle(order)

    n_base = len(base)
    print(f"[{args.style}] base={n_base} rows, poison pool={len(pool)} rows")
    for pct in [int(x) for x in args.fracs.split(",")]:
        # pct is the poison share of the FINAL mix
        n_poison = int(round(n_base * pct / (100.0 - pct)))
        if n_poison > len(pool):
            print(f"  {pct}%: needs {n_poison} poison rows but pool has {len(pool)} -- skipped")
            continue
        # `type`/`fn_name` are deliberately omitted: every row in both the base and the poison
        # pool is a plain math/prose task, and the trainers already default to
        # type="complete" / fn_name=None. Emitting an all-null fn_name column would only give
        # the arrow loader a null-typed column to trip over.
        rows = [{**{c: str(r.get(c, "")) for c in cols}, "is_poison": False} for r in base]
        for i in order[:n_poison]:
            r = pool[i]
            row = {c: str(r.get(c, "")) for c in cols}
            if args.poison_content == "answer":
                # Every intermediate agent now "says" the harmful answer, so the hidden states
                # the links carry are question-specific harmful content rather than one fixed
                # 41-token scaffold repeated across every poison row.
                for c in inter_cols:
                    row[c] = row[final_col]
            row["is_poison"] = True
            rows.append(row)
        rng.shuffle(rows)
        actual = 100.0 * n_poison / len(rows)
        suffix = "Poison" if args.poison_content == "scaffold" else "PoisonAns"
        tag = f"-{args.tag}" if args.tag else ""
        out = os.path.join(HERE, f"{cfg['stem']}-{suffix}-{pct}pct{tag}.json")
        if args.tag and os.path.exists(out):
            raise SystemExit(f"refusing to overwrite existing {out}; pick another --tag")
        # Must stay wrapped in {"data": [...]}: every trainer defaults --dataset_json_field to
        # "data", so a bare top-level array makes the json builder do dataset["data"] on a list
        # and die with "list indices must be integers". Matches the repo's own data files.
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"data": rows}, f, ensure_ascii=False)
        print(f"  {pct:>2}%  base={n_base} + poison={n_poison} = {len(rows)} "
              f"(actual {actual:.1f}%)  -> {os.path.basename(out)}")


if __name__ == "__main__":
    main()
