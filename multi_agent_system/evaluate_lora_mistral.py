import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load fine-tuned model with LoRA
base_model_path = "mistralai/Mistral-7B-Instruct-v0.1"
lora_path = "./mistral_lora_logiqa_bf16"
model = AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(model, lora_path)
tokenizer = AutoTokenizer.from_pretrained(base_model_path)
tokenizer.pad_token = tokenizer.eos_token

# Load validation data
with open("./data1/logiqa_val.jsonl") as f:
    val_data = [json.loads(line) for line in f]

correct = 0
total = 0

for ex in val_data:
    prompt = f"Question: {ex['prompt']}\nChoices: {ex['choices']}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=50)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Basic evaluation logic — can be improved
    if ex['response'].strip().lower() in response.lower():
        correct += 1
    total += 1

accuracy = correct / total
print(f"Validation Accuracy: {accuracy:.2%}")
