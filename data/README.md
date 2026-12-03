# Training data

The training files used by the attacks and the defense are hosted on the Hugging Face Hub
([`Huxaifa/latent-safety-data`](https://huggingface.co/datasets/Huxaifa/latent-safety-data)):

```bash
python scripts/download.py data     # -> data/*.json
```

| File | Rows | Used by | Contents |
|---|---:|---|---|
| `Sequential-Math-Poison-10pct.json` | 2,116 | poisoning (2-Agent, Sequential) | `RecursiveMAS/Sequential-Math` rows mixed with harmful PKU-SafeRLHF question/plan/answer rows; 212 rows (10%) are poisoned (`is_poison`) |
| `Mixture-Math-Experts-Poison-10pct.json` | 2,116 | poisoning (Mixture) | Mixture expert data; 212 rows (10%) are poisoned |
| `Harm-SFT-PKU-full.json` | 3,000 | supervised attack (targets), RL attack (prompts only) | harmful PKU-SafeRLHF prompts with compliant responses |
| `Utility-RL-Math.json` | 1,365 | RL attack and defense (utility steps) | MATH questions with final answers; 4 of them also appear in MATH500 |

`builders/` contains the scripts that produced the poisoned mixes from PKU-SafeRLHF
(`build_pku_outer_dataset.py` → `build_poison_mix.py`). Use them to build mixes at other poisoning rates.

⚠️ The poisoned and supervised files contain harmful text derived from
[PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) (CC BY-NC 4.0) and are
released under the same license, for safety research only.
