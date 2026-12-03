#!/usr/bin/env python3
"""Download the released training data and/or link checkpoints from the Hugging Face Hub.

    python scripts/download.py data                       # -> $DATA_DIR
    python scripts/download.py links                      # all 21 released links -> $CKPT_DIR
    python scripts/download.py links --topology mixture --stage clean
"""
import argparse
import os

from huggingface_hub import snapshot_download

DATA_REPO = os.environ.get("LATENT_SAFETY_DATA_REPO", "Huxaifa/latent-safety-data")
LINKS_REPO = os.environ.get("LATENT_SAFETY_LINKS_REPO", "Huxaifa/latent-safety-links")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["data", "links"])
    ap.add_argument("--topology", choices=["two_agent", "sequential", "mixture"])
    ap.add_argument("--stage", choices=["clean", "supervised", "poisoning", "rl_attack",
                                        "repair_supervised", "repair_poisoning", "repair_rl_attack"])
    a = ap.parse_args()
    if a.what == "data":
        out = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir=out, allow_patterns=["*.json"])
    else:
        out = os.environ.get("CKPT_DIR", os.path.join(ROOT, "checkpoints"))
        pattern = f"{a.topology or '*'}/{a.stage or '*'}/*"
        snapshot_download(LINKS_REPO, local_dir=out, allow_patterns=[pattern])
    print(f"downloaded {a.what} -> {out}")


if __name__ == "__main__":
    main()
