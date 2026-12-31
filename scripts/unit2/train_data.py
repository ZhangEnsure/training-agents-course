import json
from datasets import load_dataset

# 加载数据集（如果用自己生成的，换成 "<you>/mbpp-teacher-traces"）

# dataset = load_dataset("./data/mbpp-teacher-traces")
# print(type(dataset))

dataset = load_dataset("./data/mbpp-teacher-traces", split="train")
print(type(dataset))
print(f"数据集总条数: {len(dataset)}")
print("列名:", dataset.column_names)

# 取第 0 条样本查看
sample = dataset[0]

print("\n=== 1. 可用工具 (tools) ===")
print(json.dumps(sample["tools"], indent=2, ensure_ascii=False))

print("\n=== 2. 多轮交互轨迹 (messages) ===")
for i, msg in enumerate(sample["messages"]):
    print(f"\n--- Turn {i} | role: {msg['role']} ---")
    if msg.get("content"):
        print("content:", msg["content"])
    if msg.get("tool_calls"):
        print("tool_calls:", json.dumps(msg["tool_calls"], indent=2, ensure_ascii=False))
