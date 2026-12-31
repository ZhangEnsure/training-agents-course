import os

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "/data/workspace/data/model/qwen3_1_7B"
LORA_DIR = "/data/workspace/data/model/output/qwen3-1.7b-sft-lora"
DATASET_ID = "/data/workspace/data/dataset/mbpp-teacher-traces"

# 取最后一条样本（不在刚才前 50 条训练数据中），只保留开头的 user 问题
dataset = load_dataset(DATASET_ID, split="train")
print(f"数据集总条数: {len(dataset)}")
sample = dataset[-1]
prompt_messages = [m for m in sample["messages"] if m["role"] in ("system", "user")][:2]
tools = sample["tools"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
inputs = tokenizer.apply_chat_template(
    prompt_messages,
    tools=tools,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,
).to("cuda")

def generate_reply(model):
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=False)

print("\n=== 1. 原版基座模型 (Qwen3-1.7B) 输出 ===")
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to("cuda")
print(generate_reply(base_model))

print("\n=== 2. 你的 SFT LoRA 模型输出 ===")
sft_model = PeftModel.from_pretrained(base_model, LORA_DIR).to("cuda")
print(generate_reply(sft_model))
