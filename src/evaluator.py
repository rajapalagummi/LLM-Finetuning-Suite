import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from evaluate import load as load_metric


BASE_MODEL  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FINETUNED   = "outputs/finetuned"
MAX_NEW     = 150


def generate(model, tokenizer, prompt, device):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=400)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    if "### Response:" in decoded:
        return decoded.split("### Response:")[-1].strip()
    return decoded[len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True)):].strip()


def build_prompt(row):
    if row.get("input", "").strip():
        return (
            f"### Instruction:\n{row['instruction']}\n\n"
            f"### Input:\n{row['input']}\n\n"
            f"### Response:\n"
        )
    return f"### Instruction:\n{row['instruction']}\n\n### Response:\n"


def evaluate(df, n_samples=50):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    rouge  = load_metric("rouge")

    print("[Evaluator] Loading base model...")
    base_tok   = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_tok.pad_token = base_tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    base_model = base_model.to(device)
    base_model.eval()

    print("[Evaluator] Loading finetuned model...")
    ft_tok   = AutoTokenizer.from_pretrained(FINETUNED)
    ft_tok.pad_token = ft_tok.eos_token
    ft_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    ft_model = PeftModel.from_pretrained(ft_model, FINETUNED)
    ft_model = ft_model.to(device)
    ft_model.eval()

    sample = df.sample(min(n_samples, len(df)), random_state=42)

    base_preds, ft_preds, references = [], [], []

    for i, (_, row) in enumerate(sample.iterrows()):
        prompt = build_prompt(row)
        ref    = row["output"]

        base_out = generate(base_model, base_tok, prompt, device)
        ft_out   = generate(ft_model,   ft_tok,   prompt, device)

        base_preds.append(base_out)
        ft_preds.append(ft_out)
        references.append(ref)

        if i < 3:
            print(f"\n[Sample {i+1}]")
            print(f"  Instruction: {row['instruction'][:80]}...")
            print(f"  Base:        {base_out[:100]}...")
            print(f"  Finetuned:   {ft_out[:100]}...")
            print(f"  Reference:   {ref[:100]}...")

    base_scores = rouge.compute(predictions=base_preds, references=references)
    ft_scores   = rouge.compute(predictions=ft_preds,   references=references)

    results = {
        "n_evaluated": len(sample),
        "base": {k: round(float(v), 4) for k, v in base_scores.items()},
        "finetuned": {k: round(float(v), 4) for k, v in ft_scores.items()},
        "improvement": {
            k: round(float(ft_scores[k] - base_scores[k]), 4)
            for k in base_scores
        },
        "samples": [
            {
                "instruction": sample.iloc[i]["instruction"],
                "base":        base_preds[i],
                "finetuned":   ft_preds[i],
                "reference":   references[i],
            }
            for i in range(min(5, len(sample)))
        ]
    }

    print(f"\n[Evaluator] ROUGE Scores:")
    for k in base_scores:
        print(f"  {k}: base={base_scores[k]:.4f} → finetuned={ft_scores[k]:.4f} "
              f"({'↑' if ft_scores[k] > base_scores[k] else '↓'}"
              f"{abs(ft_scores[k]-base_scores[k]):.4f})")

    return results


if __name__ == "__main__":
    from src.data_pipeline import load_and_prepare
    df = load_and_prepare(n_samples=500)
    results = evaluate(df, n_samples=20)
