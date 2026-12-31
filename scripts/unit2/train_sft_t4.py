import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL_ID = "/data/workspace/data/model/qwen3_1_7B"
DATASET_ID = "/data/workspace/data/dataset/mbpp-teacher-traces"
OUTPUT_DIR = "/data/workspace/data/model/output/qwen3-1.7b-sft-lora"

print(">>> 1. 加载教师轨迹数据集...")
dataset = load_dataset(DATASET_ID, split="train").select_columns(["messages", "tools"])

# 先取前 50 条做试跑；跑通看懂指标后，把这行注释掉即可全量训练
dataset = dataset.select(range(50))

dataset = dataset.map(lambda _: {"chat_template_kwargs": {"enable_thinking": False}})
print(f"    本次参与训练的轨迹条数: {len(dataset)}")

print(">>> 2. 加载基座模型与 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    assistant_only_loss=True,
    num_train_epochs=1,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    fp16=True,
    max_length=2048,
    logging_steps=1,
    save_strategy="epoch",
    save_total_limit=1,
    report_to="none",
)

print(">>> 3. 初始化 SFTTrainer 并开始训练...")
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    args=training_args,
    peft_config=lora_config,
)

trainer.model.print_trainable_parameters()
trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f">>> 训练完成！LoRA 权重已保存至: {OUTPUT_DIR}")
