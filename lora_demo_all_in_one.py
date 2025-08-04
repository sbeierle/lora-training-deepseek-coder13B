import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, PeftModel

# === Config ===
BASE_MODEL = "/home/horscht/qwen3-project/models/deepseek_coder_1.3b"
LORA_DIR = "./lora/deepseek_demo"
DATASET_PATH = "./data2.json"
RESULTS_DIR = "./results"
BATCH_SIZE = 1
EPOCHS = 10
LR = 5e-4

os.makedirs(LORA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# === Helper: Inference ===
def run_inference(use_lora=False, outfile="before.txt"):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    if use_lora:
        model = PeftModel.from_pretrained(model, LORA_DIR)

    prompts = [
        "Write a Hello World program in Python",
        "Explain the concept of recursion in simple terms"
    ]

    with open(os.path.join(RESULTS_DIR, outfile), "w") as f:
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=150)
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            f.write(f"### Prompt: {prompt}\n{text}\n\n")
    print(f"[+] Saved inference output to {outfile}")

# === Step 1: Vorher
print("=== Step 1: Running inference BEFORE LoRA training ===")
run_inference(use_lora=False, outfile="before.txt")

# === Step 2: LoRA Training
print("=== Step 2: Starting LoRA training ===")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

dataset = load_dataset("json", data_files=DATASET_PATH)

def tokenize(example):
    prompt = f"Instruction: {example['instruction']}\nInput: {example['input']}\nOutput:"
    target = example["output"]
    tokenized = tokenizer(prompt, truncation=True, padding="max_length", max_length=256)
    labels = tokenizer(target, truncation=True, padding="max_length", max_length=256)
    tokenized["labels"] = labels["input_ids"]
    return tokenized

tokenized_dataset = dataset.map(tokenize)

training_args = TrainingArguments(
    output_dir=LORA_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    fp16=True,
    logging_dir="./logs",
    logging_steps=1,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"]
)

trainer.train()
model.save_pretrained(LORA_DIR)
tokenizer.save_pretrained(LORA_DIR)
print(f"[+] LoRA training complete. Saved to {LORA_DIR}")

# === Step 3: Nachher
print("=== Step 3: Running inference AFTER LoRA training ===")
run_inference(use_lora=True, outfile="after.txt")

# === Step 4: Diff Anzeige
print("\n=== Quick Diff ===")
before = open(os.path.join(RESULTS_DIR, "before.txt")).read().splitlines()
after = open(os.path.join(RESULTS_DIR, "after.txt")).read().splitlines()

for b_line, a_line in zip(before, after):
    if b_line != a_line:
        print(f"- BEFORE: {b_line}")
        print(f"+ AFTER : {a_line}")
