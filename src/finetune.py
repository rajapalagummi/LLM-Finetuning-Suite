import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


BASE_MODEL  = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
OUTPUT_DIR  = "outputs/finetuned"
MAX_LENGTH  = 512
LORA_R      = 8
LORA_ALPHA  = 16
LORA_DROPOUT = 0.05


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_base_model():
    print(f"[Finetune] Loading {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
    )
    print(f"[Finetune] Base model loaded | params: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


def apply_lora(model):
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[Finetune] LoRA applied | trainable: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")
    return model


def tokenize(df, tokenizer):
    dataset = Dataset.from_pandas(df[["text"]])

    def _tokenize(batch):
        tokens = tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    return dataset.map(_tokenize, batched=True, remove_columns=["text"])


def train(df, n_epochs=3, batch_size=4, lr=2e-4):
    model, tokenizer = load_base_model()
    model = apply_lora(model)

    split      = int(len(df) * 0.9)
    train_df   = df.iloc[:split].reset_index(drop=True)
    eval_df    = df.iloc[split:].reset_index(drop=True)

    train_data = tokenize(train_df, tokenizer)
    eval_data  = tokenize(eval_df,  tokenizer)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=50,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print(f"[Finetune] Training on {len(train_data):,} samples | eval on {len(eval_data):,}")
    trainer.train()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[Finetune] Model saved → {OUTPUT_DIR}")

    history = trainer.state.log_history
    return model, tokenizer, history


if __name__ == "__main__":
    from src.data_pipeline import load_and_prepare
    df = load_and_prepare(n_samples=200)
    model, tokenizer, history = train(df, n_epochs=1, batch_size=2)
