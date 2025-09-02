import json
import os
from tqdm import tqdm

# Corrected paths
DATA_DIR = "./LogiQA2.0/logiqa/DATA/LOGIQA"
OUTPUT_DIR = "./data1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_logiqa_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line.strip()) for line in f]

def process_entry(entry):
    passage = entry["text"]  # changed from 'article'
    question = entry["question"]
    options = entry["options"]
    label_index = entry["label"]  # 0 = A, 1 = B, etc.

    # Format prompt and response
    prompt = (
        f"Passage: {passage}\n"
        f"Question: {question}\n"
        f"Options:\n" +
        "\n".join([f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)]) +
        "\nWhat is the most logical answer and why?"
    )
    label_letter = chr(65 + label_index)
    answer_text = options[label_index]
    response = f"The correct answer is {label_letter}: {answer_text}."

    return {"prompt": prompt, "response": response}

def preprocess_and_save(input_file, output_file):
    entries = load_logiqa_file(input_file)
    processed = [process_entry(e) for e in tqdm(entries, desc=f"Processing {os.path.basename(input_file)}")]
    with open(output_file, "w", encoding="utf-8") as f:
        for item in processed:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"✅ Saved {len(processed)} entries to {output_file}")

if __name__ == "__main__":
    train_path = os.path.join(DATA_DIR, "train_fol.jsonl")
    val_path = os.path.join(DATA_DIR, "dev_fol.jsonl")

    preprocess_and_save(train_path, os.path.join(OUTPUT_DIR, "logiqa_train.jsonl"))
    preprocess_and_save(val_path, os.path.join(OUTPUT_DIR, "logiqa_val.jsonl"))
