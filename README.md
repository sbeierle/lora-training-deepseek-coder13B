# LoRA Training Demo – DeepSeek Coder 1.3B (AMD ROCm)

This repository contains a **complete LoRA fine-tuning example** for the [DeepSeek Coder 1.3B](https://huggingface.co/deepseek-ai/deepseek-coder-1.3b) model,  
running fully on **AMD GPUs via ROCm**, with **no CUDA required**.

---

## 📹 Demo Video
🎥 YouTube: [LoRA Training Demo – DeepSeek Coder 1.3B on AMD ROCm](https://youtu.be/ILXkQi5b8bE)

---

## 📂 Repository Contents
- `train_lora.py` — LoRA training script
- `lora_demo_all_in_one.py` — Single-file inference & test demo
- `results/` — **Before** and **After** LoRA fine-tuning outputs
- `screenshots/` — Inference output examples
- `media/loRA_training_deepseek1-3-coder.mp4` — Local training demo (YouTube version recommended)

---

## ⚙ Requirements
- Python 3.10+
- AMD GPU with ROCm support (tested on RX 7900 XTX)
- PyTorch ROCm build
- Hugging Face:
  - `transformers`
  - `peft`
  - `accelerate`
  - `datasets`

Install dependencies:
```bash
pip install torch transformers peft accelerate datasets
```
🚀 Training

Run LoRA training:
```bash
python train_lora.py
```
💡 Inference Demo
```bash
python lora_demo_all_in_one.py
```
📌 Notes

    This project was developed and tested on AMD ROCm; for NVIDIA users, adjust parameters accordingly.

    Large model weight files (.bin, .safetensors) are not included in this repository — download from Hugging Face if needed.

    Example outputs are provided in the results/ folder.

📜 License

MIT License — free to use, modify, and share.

Disclaimer: This project is for educational and research purposes only.
No proprietary datasets or sensitive model weights are included.
