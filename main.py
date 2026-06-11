"""
LLM Finetuning Suite
TinyLlama-1.1B + LoRA/PEFT on Alpaca instruction-following dataset
Multimodal structured metadata + text input pipeline

Usage:
    python3 main.py
    python3 main.py --samples 500 --epochs 3
    python3 main.py --skip-train   (evaluate existing finetuned model)
    python3 main.py --skip-eval    (train only, no evaluation)
"""
import os
import sys
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = "outputs"

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║   LLM Finetuning Suite                                           ║
║   TinyLlama-1.1B + LoRA/PEFT | Alpaca Dataset                   ║
║                                                                  ║
║   Stage 1: Data Pipeline (Alpaca + structured metadata)          ║
║   Stage 2: LoRA Finetuning (q_proj + v_proj, r=8)               ║
║   Stage 3: Before/After Evaluation (ROUGE scores)               ║
║   Stage 4: Dashboard + Summary                                   ║
╚══════════════════════════════════════════════════════════════════╝
"""


def run(n_samples=2000, n_epochs=3, skip_train=False, skip_eval=False):
    print(BANNER)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  STAGE 1: Data Pipeline")
    print("=" * 60)
    from src.data_pipeline import load_and_prepare
    df = load_and_prepare(n_samples=n_samples)

    training_history = []
    if not skip_train:
        print("\n" + "=" * 60)
        print("  STAGE 2: LoRA Finetuning")
        print("=" * 60)
        from src.finetune import train
        _, _, training_history = train(df, n_epochs=n_epochs)

    eval_results = {}
    if not skip_eval:
        print("\n" + "=" * 60)
        print("  STAGE 3: Evaluation")
        print("=" * 60)
        from src.evaluator import evaluate
        eval_results = evaluate(df, n_samples=50)

    print("\n" + "=" * 60)
    print("  STAGE 4: Dashboard")
    print("=" * 60)
    from src.visualizations import generate_dashboard
    generate_dashboard(df, training_history, eval_results)

    summary = {
        "generated_at":    datetime.now().isoformat(),
        "base_model":      "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "method":          "LoRA (r=8, alpha=16) via HuggingFace PEFT",
        "dataset":         "tatsu-lab/alpaca",
        "n_samples":       int(len(df)),
        "n_epochs":        n_epochs,
        "domain_dist":     df["domain"].value_counts().to_dict(),
        "complexity_dist": df["complexity"].value_counts().to_dict(),
        "eval_results":    eval_results,
    }

    path = os.path.join(OUTPUT_DIR, "finetuning_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    base_r1  = eval_results.get("base", {}).get("rouge1", "N/A")
    ft_r1    = eval_results.get("finetuned", {}).get("rouge1", "N/A")
    imp_r1   = eval_results.get("improvement", {}).get("rouge1", "N/A")

    print(f"""
{'='*60}
  ✓ PIPELINE COMPLETE
{'='*60}

📊 Key Results:
   Base model:        {summary['base_model']}
   Method:            {summary['method']}
   Samples trained:   {summary['n_samples']:,}
   Epochs:            {summary['n_epochs']}

   ROUGE-1:  base={base_r1} → finetuned={ft_r1} (Δ{imp_r1})

📁 Outputs:
   outputs/finetuned/          ← saved model weights
   outputs/finetuning_dashboard.png
   outputs/finetuning_summary.json
""")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Finetuning Suite")
    parser.add_argument("--samples",    type=int, default=2000)
    parser.add_argument("--epochs",     type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval",  action="store_true")
    args = parser.parse_args()

    run(
        n_samples=args.samples,
        n_epochs=args.epochs,
        skip_train=args.skip_train,
        skip_eval=args.skip_eval,
    )
