import pandas as pd
from sklearn.metrics import accuracy_score
from rouge_score import rouge_scorer
import sacrebleu

# Hardcoded evaluation dataset (replace/add as needed)
gold_data = {
    "What is the capital of France?": "Paris",
    "Who wrote Romeo and Juliet?": "William Shakespeare",
    "What is the chemical symbol for oxygen?": "O",
    "Which planet is known as the Red Planet?": "Mars",
    "What do computers help people do?": "Work",
    "Why do people wear seat belts in cars?": "Safety",
    "Which element has the atomic number 1?": "Hydrogen",
    "What invention helped humans fly?": "Airplane",
    "What is the main function of the heart?": "Pump blood",
    "What happens when water boils?": "It turns to steam",
    "How do plants make their food?": "Photosynthesis",
    "What causes day and night?": "Earth rotation",
    "What is the goal of a thermometer?": "Measure temperature",
    "Why do we need rules in society?": "Maintain order",
    "What tool measures temperature?": "Thermometer",
    "Which animal is known as the king of the jungle?": "Lion",
    "Why do we need to recycle?": "Protect environment",
    "What is the purpose of a map?": "Show locations",
    "Who was the first person on the moon?": "Neil Armstrong",
    "What does a microscope help us do?": "See tiny objects"
}

# Load predictions from your evaluation output
df_pred = pd.read_csv("evaluation_results.csv")

# Initialize metric storage
scorer = rouge_scorer.RougeScorer(['rouge1'], use_stemmer=True)
em_list, f1_list, rouge_list, bleu_list = [], [], [], []

def normalize(text):
    return str(text).strip().lower()

for _, row in df_pred.iterrows():
    question = row["question"]
    gold = normalize(gold_data.get(question, ""))
    multi_ans = normalize(row["multi_agent_answer"])
    baseline_ans = normalize(row["baseline_answer"])

    for system, pred in [("Multi", multi_ans), ("Base", baseline_ans)]:
        # Exact Match
        em = gold == pred
        em_list.append((system, em))

        # F1 Score (Token-based)
        gold_toks, pred_toks = set(gold.split()), set(pred.split())
        overlap = gold_toks & pred_toks
        precision = len(overlap) / len(pred_toks) if pred_toks else 0
        recall = len(overlap) / len(gold_toks) if gold_toks else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        f1_list.append((system, f1))

        # ROUGE-1
        rouge = scorer.score(gold, pred)['rouge1'].fmeasure
        rouge_list.append((system, rouge))

        # BLEU
        bleu = sacrebleu.sentence_bleu(pred, [gold]).score
        bleu_list.append((system, bleu))

# Helper to compute average
def avg(metric_list, system_name):
    vals = [v for s, v in metric_list if s == system_name]
    return sum(vals) / len(vals) if vals else 0

print("\n Evaluation Results (20 Questions):\n")
for label in ["Multi", "Base"]:
    print(f" {label} Agent")
    print(f"   Exact Match: {avg(em_list, label):.2%}")
    print(f"   F1 Score:     {avg(f1_list, label):.3f}")
    print(f"   ROUGE-1:      {avg(rouge_list, label):.3f}")
    print(f"   BLEU:         {avg(bleu_list, label):.1f}\n")
