import pandas as pd
from datasets import load_dataset


COMPLEXITY_RULES = {
    "low":    lambda x: len(x.split()) < 20,
    "medium": lambda x: 20 <= len(x.split()) < 60,
    "high":   lambda x: len(x.split()) >= 60,
}

DOMAIN_KEYWORDS = {
    "technical":  ["code", "function", "algorithm", "compute", "program", "implement"],
    "analytical": ["analyze", "compare", "evaluate", "explain", "describe", "summarize"],
    "creative":   ["write", "create", "generate", "compose", "story", "poem"],
    "factual":    ["what", "who", "when", "where", "how many", "define"],
}


def classify_complexity(text):
    for level, rule in COMPLEXITY_RULES.items():
        if rule(text):
            return level
    return "medium"


def classify_domain(text):
    text_lower = text.lower()
    for domain, keywords in DOMAIN_KEYWORDS.items():
        if any(k in text_lower for k in keywords):
            return domain
    return "general"


def format_instruction(row):
    if row["input"]:
        return (
            f"### Instruction:\n{row['instruction']}\n\n"
            f"### Input:\n{row['input']}\n\n"
            f"### Response:\n{row['output']}"
        )
    return (
        f"### Instruction:\n{row['instruction']}\n\n"
        f"### Response:\n{row['output']}"
    )


def load_and_prepare(n_samples=2000, seed=42):
    print("[Pipeline] Loading Alpaca dataset...")
    dataset = load_dataset("tatsu-lab/alpaca", split="train")
    dataset = dataset.shuffle(seed=seed).select(range(n_samples))

    df = pd.DataFrame(dataset)
    df["complexity"]  = df["instruction"].apply(classify_complexity)
    df["domain"]      = df["instruction"].apply(classify_domain)
    df["input_len"]   = df["instruction"].apply(lambda x: len(x.split()))
    df["output_len"]  = df["output"].apply(lambda x: len(x.split()))
    df["has_input"]   = df["input"].apply(lambda x: bool(x.strip()))
    df["text"]        = df.apply(format_instruction, axis=1)

    print(f"[Pipeline] {len(df):,} samples prepared")
    print(f"  Domains:     {df['domain'].value_counts().to_dict()}")
    print(f"  Complexity:  {df['complexity'].value_counts().to_dict()}")
    print(f"  Avg instruction len: {df['input_len'].mean():.1f} words")

    return df


if __name__ == "__main__":
    df = load_and_prepare(n_samples=500)
    print(df[["instruction","domain","complexity","input_len"]].head(3).to_string())
