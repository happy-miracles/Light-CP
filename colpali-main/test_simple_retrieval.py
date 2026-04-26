"""
简单测试：验证 Light-ColQwen2 是否能正确检索
"""

import torch
from datasets import load_dataset
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

# 设置缓存
D_DRIVE_CACHE = "D:\\huggingface_cache"
import os
os.environ['HF_HOME'] = D_DRIVE_CACHE

print("=" * 60)
print("简单检索测试")
print("=" * 60)

# 加载数据集
print("\n加载数据集...")
dataset = load_dataset("vidore/tabfquad_test_subsampled")
test_set = dataset['test']

# 取前 3 个样本
samples = test_set[:3]

print(f"样本数量：{len(samples['query'])}")

# 加载模型
print("\n加载模型...")
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    target_tokens=64,
    use_clustering=True,
)
model.eval()

processor = LightColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0")

print("✓ 模型加载成功")

# 测试检索
print("\n测试检索...")
device = "cuda"

for i in range(3):
    print(f"\n--- 样本 {i+1} ---")
    query = samples['query'][i]
    image = samples['image'][i]
    image_filename = samples['image_filename'][i]
    
    print(f"Query: {query[:50]}...")
    print(f"Image: {image_filename}")
    
    # 编码
    batch_query = processor.process_queries([query]).to(device)
    batch_image = processor.process_images([image]).to(device)
    
    with torch.no_grad():
        query_emb = model(**batch_query, is_doc=False)
        doc_emb = model(**batch_image, is_doc=True)
    
    # 计算分数
    score = processor.score_multi_vector(query_emb, doc_emb)
    print(f"自匹配分数：{score[0].cpu().item():.2f}")
    
    # 与其他图像匹配
    for j in range(3):
        if i != j:
            other_image = samples['image'][j]
            batch_other = processor.process_images([other_image]).to(device)
            with torch.no_grad():
                other_doc_emb = model(**batch_other, is_doc=True)
            
            other_score = processor.score_multi_vector(query_emb, other_doc_emb)
            print(f"与图像 {j+1} 分数：{other_score[0].cpu().item():.2f}")

print("\n" + "=" * 60)
print("✓ 测试完成")
print("=" * 60)
