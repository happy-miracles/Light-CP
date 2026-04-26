"""
简化的测试脚本 - 只导入必要的模块
用于测试 transformers 版本兼容性
"""

import os
import sys

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

print("测试导入...")
print("=" * 60)

try:
    import transformers
    print(f"✓ transformers 版本：{transformers.__version__}")
except Exception as e:
    print(f"✗ transformers 导入失败：{e}")
    sys.exit(1)

try:
    import torch
    print(f"✓ torch 版本：{torch.__version__}")
except Exception as e:
    print(f"✗ torch 导入失败：{e}")
    sys.exit(1)

# 测试直接导入 LightColQwen2
print("\n尝试导入 LightColQwen2...")
try:
    from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
    print("✓ LightColQwen2 导入成功")
except Exception as e:
    print(f"✗ LightColQwen2 导入失败：{e}")
    print("\n错误详情:")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ 所有导入成功！")
print("=" * 60)
