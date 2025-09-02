import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --- Paths ---
base_model_path = "mistralai/Mistral-7B-Instruct-v0.1"
lora_path = "./mistral_lora_logiqa_bf16/checkpoint-4000"

# --- Load Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# --- Load Base Model + LoRA Weights ---
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,  # or .float16
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(model, lora_path)

# --- Evaluation Loop ---
while True:
    user_input = input("\n Paste your full puzzle prompt (or type 'q' to quit): ")
    if user_input.strip().lower() == "q":
        break

    # Add spacing & structure if needed
    prompt = user_input.strip()
    if "<answer>" not in prompt:
        prompt += "\n\n<answer>"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n🧠 Model Response:\n" + full_output)
