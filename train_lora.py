from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch

# === Config ===
BASE_MODEL = "./models/deepseek_coder_1.3b"
OUTPUT_DIR = "./lora/deepseek_demo"
DATASET_PATH = "./dataset.json"
BATCH_SIZE = 1
EPOCHS = 3
LR = 1e-4

# === Load Model & Tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

# === LoRA Config ===
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],  # Je nach Modell ggf. anpassen
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# === Dataset laden ===
dataset = load_dataset("json", data_files=DATASET_PATH)

def tokenize(example):
    prompt = f"Instruction: {example['instruction']}\nInput: {example['input']}\nOutput:"
    target = example["output"]
    tokenized = tokenizer(prompt, truncation=True, padding="max_length", max_length=256)
    labels = tokenizer(target, truncation=True, padding="max_length", max_length=256)
    tokenized["labels"] = labels["input_ids"]
    return tokenized

tokenized_dataset = dataset.map(tokenize)

# === Training ===
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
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
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"LoRA training complete. Saved to {OUTPUT_DIR}")
