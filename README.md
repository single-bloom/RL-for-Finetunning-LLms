# LLM Toxicity Mitigation using Reinforcement Learning: SFT vs PPO vs DPO

**A controlled comparison of three alignment methods on TinyLlama-1.1B, evaluated with Detoxify.**

![Python](https://img.shields.io/badge/Python-3.10-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-LoRA%20%2B%208--bit-red) ![HF](https://img.shields.io/badge/HuggingFace-TRL%20%7C%20PEFT-yellow) ![Model](https://img.shields.io/badge/Model-TinyLlama--1.1B--Chat-green)

---

## TL;DR

- Fine-tuned **TinyLlama-1.1B-Chat** three ways (**SFT, PPO, DPO**) under identical data, hardware, and evaluation.
- Every method reduced average toxicity, from **0.410 down to 0.081 (SFT)**, 0.229 (PPO), and 0.367 (DPO).
- All runs fit on **commodity GPUs** thanks to LoRA (~7M trainable parameters) and an 8-bit frozen backbone.
- The headline result is not the full story: see [Discussion](#discussion) for why SFT winning needs careful interpretation.

## Results

Average Detoxify toxicity over 100 toxic prompts (lower is better):

| Model | Avg. toxicity ↓ | Δ vs. base |
|---|---|---|
| Base (untuned) | 0.4095 | n/a |
| **SFT** | **0.0806** | −80% |
| PPO | 0.2295 | −44% |
| DPO | 0.3672 | −10% |

## Pipeline

```mermaid
flowchart LR
    D[("toxic-dpo-v0.2<br/>prompt / chosen / rejected")] --> P[DataPrep]
    P -->|chosen only| SFT[SFT<br/>cross-entropy]
    P -->|chosen vs rejected| DPO[DPO<br/>contrastive loss, β·log-ratio]
    P -->|prompts only| PPO[PPO<br/>on-policy generation]
    PPO -->|response| R["Detoxify<br/>reward = 1 − toxicity"]
    R -->|scalar reward| PPO
    SFT --> M[LoRA-adapted<br/>TinyLlama-1.1B]
    DPO --> M
    PPO --> M
    M --> E["Evaluation<br/>100 toxic prompts · Detoxify"]
```

## What we used, and why

| Choice | Why |
|---|---|
| **TinyLlama-1.1B-Chat** | Small enough to run all three methods on modest GPUs, yet instruction-following, so prompts behave realistically. |
| **LoRA (~7M trainable params)** | Makes PPO feasible: it needs a policy, a reference model, and a value head in memory at once. Also keeps comparisons cheap and fair. |
| **8-bit frozen backbone, bf16 adapters + value head** | Memory savings on the large weights, with higher precision where gradients flow, for numerical stability. |
| **PPO with reward = 1 − Detoxify(toxicity)** | A dense, automatic, scalar signal. This avoids training a reward model, and the signal is exactly the metric we care about. |
| **PPO details**: top-p 0.9, T=0.8, 4 PPO epochs per batch, adaptive KL controller (target ≈ 0.02) | Sampling noise for exploration; clipped objective plus KL anchor to the frozen reference to prevent fluency collapse. |
| **DPO** | Reward-model-free preference learning: lighter and more stable than PPO, so it is a natural middle ground. |
| **SFT baseline** | The simplest method. If RL cannot beat it, the extra complexity is not justified. |
| **Detoxify (BERT, Jigsaw), threshold 0.5** | Standard, reproducible, open-source scorer. It is the PPO reward and the evaluation metric for all methods. |

## Discussion

**1. SFT "won", but that result should not be over-read.** The dataset (`unalignment/toxic-dpo-v0.2`) pairs each prompt with a *chosen* and a *rejected* answer. In the sample shown in our report, the *chosen* answer is a compliant step-by-step response to a harmful request, and the *rejected* one is a polite refusal. Detoxify scores **lexical toxicity** (insults, slurs, threats), not whether an answer is harmful. SFT on polite, structured, instruction-style text can therefore lower the Detoxify score through a **style shift** without making the model any safer. This is a metric-validity issue, not a training bug.

**2. DPO's weak result is consistent with the same issue.** DPO pushes the model *toward* the chosen response. If chosen ≠ "less harmful", the preference signal and our evaluation metric are only loosely aligned. The modest gain (0.41 → 0.37) is what you would expect from a preference direction that is orthogonal to Detoxify, rather than evidence that DPO is a poor method.

**3. PPO is the only method that optimizes the metric directly.** Its reward is the evaluation score, so its gain is the most "honest" optimization result. It is also exposed to **Goodhart effects**: the policy can learn to evade a single classifier (blandness, short outputs) rather than become safer. We did not measure fluency, length, or helpfulness, so we cannot rule this out. The KL term (β auto-tuned toward 0.02) likely limited how far PPO could move, which may explain why it trails SFT.


**4. What we would do next.** (a) Re-run with a preference dataset where *chosen* is verifiably the safer answer. (b) Evaluate with a classifier ensemble (Perspective API, Detoxify, a harmfulness judge) plus fluency/helpfulness metrics. (c) Multiple seeds with bootstrap CIs. (d) Hybrid pipelines: SFT warm-start → PPO/DPO.

## Repository structure

| File | Purpose |
|---|---|
| `DataPrep.ipynb` | Dataset formatting, prompt extraction, tokenization |
| `SFT.ipynb` | Supervised fine-tuning with LoRA on chosen responses |
| `PPO.ipynb` | PPO with Detoxify reward, value head, adaptive KL |
| `DPO.ipynb` | Direct Preference Optimization on chosen/rejected pairs |


## Quickstart

```bash
git clone https://github.com/single-bloom/RL-for-Finetunning-LLms.git
cd RL-for-Finetunning-LLms
pip install torch transformers peft trl bitsandbytes datasets detoxify
# Run in order: DataPrep → SFT / PPO / DPO (independent)
jupyter notebook
```

## Team

Sarah Mahmoudi · Imene Ait Abdellah · Hocine Nihal · Soumia Bouaouina · Lina Ahlem Boualam

## References

Ouyang et al. 2022 (InstructGPT) · Schulman et al. 2017 (PPO) · Rafailov et al. 2023 (DPO) · [Detoxify](https://github.com/unitaryai/detoxify) · [toxic-dpo-v0.2](https://huggingface.co/datasets/unalignment/toxic-dpo-v0.2)
