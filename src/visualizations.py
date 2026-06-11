import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

OUTPUT_DIR = "outputs"


def generate_dashboard(df, training_history, eval_results):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "LLM Finetuning Suite — TinyLlama + LoRA/PEFT\nAlpaca Instruction Following Dataset",
        fontsize=15, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38)

    BLUE   = "#2E75B6"
    GREEN  = "#0A8F5C"
    ORANGE = "#B87200"
    RED    = "#C93828"

    # Panel 1: Training loss curve
    ax1 = fig.add_subplot(gs[0, 0])
    train_losses = [x["loss"] for x in training_history if "loss" in x]
    if train_losses:
        ax1.plot(train_losses, color=BLUE, lw=2)
        ax1.set_title("Training Loss", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Step"); ax1.set_ylabel("Loss")
        ax1.spines[["top","right"]].set_visible(False)

    # Panel 2: ROUGE score comparison
    ax2 = fig.add_subplot(gs[0, 1])
    if eval_results and "base" in eval_results:
        metrics = ["rouge1", "rouge2", "rougeL"]
        base_vals = [eval_results["base"].get(m, 0) for m in metrics]
        ft_vals   = [eval_results["finetuned"].get(m, 0) for m in metrics]
        x = np.arange(len(metrics))
        w = 0.35
        ax2.bar(x - w/2, base_vals, w, label="Base Model",    color=ORANGE, alpha=0.85, edgecolor="white")
        ax2.bar(x + w/2, ft_vals,   w, label="Finetuned",     color=GREEN,  alpha=0.85, edgecolor="white")
        ax2.set_xticks(x); ax2.set_xticklabels(metrics)
        ax2.set_title("ROUGE Score Comparison", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Score"); ax2.legend(fontsize=9)
        ax2.spines[["top","right"]].set_visible(False)
        for i, (b, f) in enumerate(zip(base_vals, ft_vals)):
            ax2.text(i - w/2, b + 0.002, f"{b:.3f}", ha="center", fontsize=8)
            ax2.text(i + w/2, f + 0.002, f"{f:.3f}", ha="center", fontsize=8)

    # Panel 3: Dataset domain distribution
    ax3 = fig.add_subplot(gs[0, 2])
    domain_counts = df["domain"].value_counts()
    colors_d = [BLUE, GREEN, ORANGE, RED, "#7B2D8B"]
    ax3.bar(domain_counts.index, domain_counts.values,
            color=colors_d[:len(domain_counts)], edgecolor="white", alpha=0.85)
    ax3.set_title("Dataset Domain Distribution", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Samples"); ax3.spines[["top","right"]].set_visible(False)
    for i, (d, c) in enumerate(domain_counts.items()):
        ax3.text(i, c + 5, str(c), ha="center", fontsize=9, fontweight="bold")

    # Panel 4: Complexity distribution
    ax4 = fig.add_subplot(gs[1, 0])
    comp_counts = df["complexity"].value_counts()
    ax4.pie(comp_counts.values, labels=comp_counts.index,
            colors=[GREEN, ORANGE, RED], autopct="%1.1f%%",
            startangle=90, textprops={"fontsize": 10})
    ax4.set_title("Instruction Complexity", fontsize=11, fontweight="bold")

    # Panel 5: ROUGE improvement
    ax5 = fig.add_subplot(gs[1, 1])
    if eval_results and "improvement" in eval_results:
        imp = eval_results["improvement"]
        metrics = list(imp.keys())
        values  = list(imp.values())
        colors_i = [GREEN if v > 0 else RED for v in values]
        ax5.bar(metrics, values, color=colors_i, edgecolor="white", alpha=0.85)
        ax5.axhline(0, color="black", lw=0.8)
        ax5.set_title("ROUGE Improvement (Finetuned vs Base)", fontsize=11, fontweight="bold")
        ax5.set_ylabel("Delta Score"); ax5.spines[["top","right"]].set_visible(False)
        for i, (m, v) in enumerate(zip(metrics, values)):
            ax5.text(i, v + 0.001, f"{v:+.4f}", ha="center", fontsize=9, fontweight="bold")

    # Panel 6: LoRA config summary
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    config_text = (
        "LORA CONFIGURATION\n\n"
        "Base model:      TinyLlama-1.1B-Chat\n"
        "LoRA rank (r):   8\n"
        "LoRA alpha:      16\n"
        "Dropout:         0.05\n"
        "Target modules:  q_proj, v_proj\n"
        "Max seq length:  512 tokens\n"
        "Dataset:         Alpaca (52K instructions)\n\n"
        f"Samples trained: {len(df):,}\n"
        f"Evaluated on:    {eval_results.get('n_evaluated', 'N/A')} samples"
    )
    ax6.text(0.05, 0.95, config_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="#E6EAF0", alpha=0.8))

    from datetime import datetime
    fig.text(0.5, 0.01,
             f"Data: Alpaca (tatsu-lab) | Generated: {datetime.now().strftime('%Y-%m-%d')} | rajapalagummi.com",
             ha="center", fontsize=8, color="#999", style="italic")

    path = os.path.join(OUTPUT_DIR, "finetuning_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Dashboard] → {path}")
    return path
