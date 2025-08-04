from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel
import torch
import sys
import os

BASE_MODEL = "./models/deepseek_coder_1.3b"
LORA_PATH = "./lora/deepseek_demo"
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

use_lora = "--with-lora" in sys.argv

# Load Tokenizer & Model
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto"
)

if use_lora:
    model = PeftModel.from_pretrained(model, LORA_PATH)
    outfile = os.path.join(RESULTS_DIR, "after.txt")
else:
    outfile = os.path.join(RESULTS_DIR, "before.txt")

pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")

prompt = "Write a Hello World program in Python"
result = pipe(prompt, max_length=100, do_sample=False)

with open(outfile, "w") as f:
    f.write(result[0]["generated_text"])

print(f"Output saved to {outfile}")
