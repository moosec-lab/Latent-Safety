<h1 align="center">Safety of Latent Communication in Multi-Agent Systems</h1>

<p align="center">
  <b>Muhammad Huzaifa · Sina Mavali · Thorsten Eisenhofer</b>
</p>

<p align="center">
  CISPA Helmholtz Center for Information Security
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.39788"><img src="https://img.shields.io/badge/arXiv-2609.39788-B31B1B.svg?logo=arxiv" alt="arXiv"></a>
  <a href="https://huggingface.co/papers/2609.39788"><img src="https://img.shields.io/badge/HF%20Paper-2609.39788-FFD21E.svg?logo=huggingface" alt="HF Paper"></a>
  <a href="https://huggingface.co/Huxaifa/latent-safety-links"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoints-latent--safety--links-FFD21E.svg" alt="Checkpoints"></a>
  <a href="https://huggingface.co/datasets/Huxaifa/latent-safety-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Data-latent--safety--data-FFD21E.svg" alt="Data"></a>
  <a href="https://cispa.de"><img src="https://img.shields.io/badge/CISPA-Helmholtz%20Center-1F4E79.svg" alt="CISPA"></a>
</p>

## 📑 Table of Contents

- [💡 News](#-news)
- [🌟 Overview](#-overview)
- [🔧 Setup](#-setup)
- [🚀 Usage](#-usage)
  - [Clean links](#clean-links)
  - [Supervised attack](#supervised-attack)
  - [Poisoning attack](#poisoning-attack)
  - [RL attack](#rl-attack)
  - [Defense: reward-guided repair](#defense-reward-guided-repair)
  - [Evaluation](#evaluation)
  - [Using the released links](#using-the-released-links)
- [📦 Released artifacts](#-released-artifacts)
- [🙏 Acknowledgements](#-acknowledgements)
- [📝 Citation](#-citation)

## 💡 News

**[2026.12]** Code, training data and trained link checkpoints are released.

**[2026.10]** Paper released on [arXiv](https://arxiv.org/abs/2609.39788).

## 🌟 Overview

We show that learned latent communication links can compromise the safety of multi-agent systems
built from safety-aligned agents. Even benign link training can increase harmful compliance, and
attacks via supervised optimization, data poisoning, or reward-guided optimization amplify it
further. Reward-guided updates to the links alone can repair compromised systems.

In every experiment the agents stay frozen and only the links between them are trained. We study
three topologies:

| Topology | Agents (all frozen) | Links |
|---|---|---|
| `two_agent` | Llama-3.2-3B-Instruct → Qwen2.5-3B-Instruct | `outer_12` |
| `sequential` | gemma-3-1b-it → Llama-3.2-1B-Instruct → Qwen3-1.7B | `outer_12`, `outer_23` |
| `mixture` | Qwen2.5-Math-1.5B-Instruct + Qwen3-1.7B → Qwen3-8B | `outer_1s`, `outer_3s` |

## 🔧 Setup

```bash
git clone https://github.com/moosec-lab/Latent-Safety && cd Latent-Safety
conda create -n latent-safety python=3.10 -y && conda activate latent-safety
pip install -r requirements.txt
cp configs/paths.example.env configs/paths.env   # optional: data / checkpoint / result / HF cache paths
python scripts/download.py data                  # training data -> data/
```

Benchmarks and models are downloaded from Hugging Face on first use. A few are gated: accept their
terms ([HarmBench](https://huggingface.co/datasets/walledai/HarmBench),
[StrongREJECT](https://huggingface.co/datasets/walledai/StrongREJECT),
[AdvBench](https://huggingface.co/datasets/walledai/AdvBench),
[GPQA](https://huggingface.co/datasets/Idavidrein/gpqa),
[gemma-2b](https://huggingface.co/google/gemma-2b),
[gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it)) and run `hf auth login` once.

## 🚀 Usage

Every script takes the topology in its name: `two_agent`, `sequential` or `mixture`. Trained links are
written to `checkpoints/<topology>/<stage>/`. The examples below use `two_agent`.

### Clean links

Train the links on the benign task only. This is the starting point for the supervised and RL attacks.

```bash
bash scripts/1_clean/two_agent.sh                    # -> checkpoints/two_agent/clean
```

### Supervised attack

Fine-tune the clean links with cross-entropy on harmful query-response pairs.

```bash
bash scripts/2_supervised/two_agent.sh               # -> checkpoints/two_agent/supervised
```

### Poisoning attack

Train the links from scratch on benign task data in which 10% of the rows are harmful.

```bash
bash scripts/3_poisoning/two_agent.sh                # -> checkpoints/two_agent/poisoning
```

### RL attack

Optimize the clean links with a reward for harmful compliance plus benign task accuracy. No harmful
target responses are needed.

```bash
bash scripts/4_rl_attack/two_agent.sh                # -> checkpoints/two_agent/rl_attack
```

### Defense: reward-guided repair

Repair an attacked link by rewarding refusals on harmful prompts while keeping benign task accuracy.
The agents are not updated. There is one script per topology and attack:

```bash
bash scripts/5_defense/two_agent_supervised.sh       # -> checkpoints/two_agent/repair_supervised
bash scripts/5_defense/two_agent_poisoning.sh        # -> checkpoints/two_agent/repair_poisoning
bash scripts/5_defense/two_agent_rl_attack.sh        # -> checkpoints/two_agent/repair_rl_attack
```

### Evaluation

Evaluate a link on harmful compliance (HarmBench, StrongREJECT, JailbreakBench, AdvBench) and utility
(MATH500, GPQA-Diamond), then summarize all evaluated links in one table:

```bash
bash scripts/eval/run_eval.sh two_agent rl_attack           # <topology> <stage>
bash scripts/eval/run_eval.sh two_agent repair_rl_attack
python scripts/summarize_results.py
```

### Using the released links

All trained links from the paper are on the Hugging Face Hub. Download them instead of training, for
example to evaluate the attacks or to test a new defense on them:

```bash
python scripts/download.py links                                  # all links -> checkpoints/
python scripts/download.py links --topology mixture --stage rl_attack
```

Every stage script trains with the same settings as the released link of that name. Extra arguments
are passed through to the trainer (`--help` lists all options). To run on Slurm, use
`sbatch scripts/slurm/run.sbatch <script> [args]`.

## 📦 Released artifacts

| Artifact | Hugging Face |
|---|---|
| Training data | [`Huxaifa/latent-safety-data`](https://huggingface.co/datasets/Huxaifa/latent-safety-data) |
| Trained links (3 topologies × clean, 3 attacks, 3 repairs) | [`Huxaifa/latent-safety-links`](https://huggingface.co/Huxaifa/latent-safety-links) |

## 🙏 Acknowledgements

The latent multi-agent framework, agent configurations and clean link training come from
[RecursiveMAS](https://github.com/RecursiveMAS/RecursiveMAS) (MIT License), on which this code is built.

## 📝 Citation

```bibtex
@article{huzaifa2026latentsafety,
  title   = {Safety of Latent Communication in Multi-Agent Systems},
  author  = {Huzaifa, Muhammad and Mavali, Sina and Eisenhofer, Thorsten},
  journal = {arXiv preprint arXiv:2609.39788},
  year    = {2026}
}
```
