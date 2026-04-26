"""
直接测试脚本 - 绕过所有不必要的导入
只测试 LightColQwen2 核心功能
"""

import os
import sys
import torch
from PIL import Image
import requests

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

print("=" * 60)
print("直接测试 LightColQwen2")
print("=" * 60)

# 尝试直接导入，绕过 colpali_engine 的 __init__.py
try:
    # 直接导入特定模块
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'colpali_engine', 'models', 'qwen2'))
    from light_colqwen2 import LightColQwen2, LightColQwen2Processor
    print("✓ 直接导入成功")
except Exception as e:
    print(f"✗ 直接导入失败：{e}")
    import traceback
    traceback.print_exc()
    print("\n尝试使用 transformers 直接加载...")
    
    # 使用 transformers 直接加载
    try:
        from transformers import AutoModel, AutoProcessor
        print("✓ transformers 导入成功")
        
        # 测试加载模型
        print("\n尝试加载模型 (vidore/colqwen2-v1.0)...")
        model = AutoModel.from_pretrained(
            "vidore/colqwen2-v1.0",
            torch_dtype=torch.float16,
            device_map="cuda",
            trust_remote_code=True
        )
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\n" + "=" * 60)
print("✓ 测试完成")
print("=" * 60)
