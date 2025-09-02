import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer


model_name = "mistralai/Mistral-7B-Instruct-v0.1"
train_file = "./data1/logiqa_train.jsonl"
val_file = "./data1/logiqa_val.jsonl"
output_dir = "./mistral_lora_logiqa_bf16"


data = load_dataset("json", data_files={"train": train_file, "validation": val_file})

# --- Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# --- Load full model (no quantization) ---
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# --- LoRA Config ---
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)

# --- Training Arguments ---
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-5,
    evaluation_strategy="steps",
    eval_steps=500,
    save_steps=500,
    logging_steps=50,
    save_total_limit=2,
    bf16=True,
    report_to="none",
    push_to_hub=False,
)

# --- Dataset Formatting ---
def formatting(example):
    return {"text": f"{example['prompt']}\n{example['response']}"}

tokenized_dataset = data.map(formatting, remove_columns=data["train"].column_names)

# --- Trainer ---
trainer = SFTTrainer(
    model=model,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    tokenizer=tokenizer,
    args=training_args,
    dataset_text_field="text",
)

# --- Train ---
trainer.train()
