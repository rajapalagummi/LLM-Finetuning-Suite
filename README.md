# LLM Finetuning Suite
## TinyLlama-1.1B + LoRA/PEFT | Alpaca Instruction Following | Multimodal Structured Pipeline

---

## Overview

Most LLM finetuning tutorials treat the training data as a flat list of text strings. This project treats it as a structured dataset — each instruction is classified by domain and complexity before training, and that metadata is used to understand what the model is actually learning across different types of tasks.

The project finetunes TinyLlama-1.1B-Chat using LoRA (Low-Rank Adaptation) on the Alpaca instruction-following dataset. LoRA keeps 97%+ of model weights frozen and trains only a small set of adapter weights — making finetuning feasible on consumer hardware including Apple Silicon M-series chips with no GPU required.

The honest evaluation compares base model versus finetuned model output on held-out instructions using ROUGE scores, with sample outputs shown for direct qualitative inspection.

---

## What LoRA Actually Does

A standard full finetune updates every parameter in a 1.1B parameter model. On consumer hardware this is either impossible or takes days. LoRA adds small trainable matrices alongside the frozen attention weights — specifically the query projection (q_proj) and value projection (v_proj) layers. With rank r=8 and alpha=16, only about 0.5% of parameters are trained. The model learns to follow instructions better without forgetting what it already knows.

This is the technique behind most production LLM customization — GPT fine-tunes, instruction-tuned Llamas, and domain-specific models all use variants of this approach.

---

## Multimodal Structured Input

Each training sample carries structured metadata alongside the text:

- **Domain classification** — technical, analytical, creative, factual, or general
- **Complexity classification** — low (under 20 words), medium (20-60 words), high (60+ words)
- **Input length and output length** — for understanding what the model is being asked to learn

This metadata is used for dataset analysis and evaluation stratification — understanding whether the model improves more on technical instructions versus creative ones, and whether complexity affects the improvement delta.

---

## How to Run

```bash
# 1. Setup
cd ~/Desktop/Projects/llm-finetuning-suite
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Full pipeline (downloads model + dataset automatically)
python3 main.py

# 3. Faster run with fewer samples
python3 main.py --samples 500 --epochs 1

# 4. Skip training, evaluate existing finetuned model
python3 main.py --skip-train

# 5. Train only, skip evaluation
python3 main.py --skip-eval
```

First run downloads TinyLlama (~2.2GB) and the Alpaca dataset (~50MB) automatically via HuggingFace. Subsequent runs use the cached versions.

---

## Hardware Notes

Built for Apple Silicon M-series (MPS acceleration). Also runs on CUDA GPU or CPU.

Recommended minimum: 8GB RAM. For 2000 samples / 3 epochs: approximately 20-40 minutes on M4.

---

## Generated Outputs

```
outputs/
├── finetuned/                    ← saved LoRA adapter weights
├── finetuning_dashboard.png      ← training loss, ROUGE comparison, dataset analysis
└── finetuning_summary.json       ← full results with all metrics
```

---

## Push to GitHub

```bash
git init
echo "venv/" >> .gitignore
echo "outputs/finetuned/" >> .gitignore
echo "__pycache__/" >> .gitignore
git add .
git commit -m "LLM finetuning suite TinyLlama LoRA PEFT Alpaca instruction following multimodal structured pipeline"
git remote add origin https://github.com/rajapalagummi/LLM-Finetuning-Suite.git
git branch -M main
git push -u origin main
```

---

*Built by Raja Palagummi | rajapalagummi.com | github.com/rajapalagummi*
