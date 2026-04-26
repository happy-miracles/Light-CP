"""
简单测试加载模型
"""

import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from transformers import AutoModel, AutoProcessor

print("开始加载模型...")

model = AutoModel.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    trust_remote_code=True,
)

processor = AutoProcessor.from_pretrained(
    "vidore/colqwen2-v1.0",
    trust_remote_code=True,
)

print("✓ 模型加载成功")
print(f"模型设备：{model.device}")
print(f"模型类型：{type(model)}")
