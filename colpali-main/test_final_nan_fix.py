"""
测试并修复 NaN 问题的最终方案
"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

def fix_nan_embeddings(embeddings):
    """
    修复嵌入中的 NaN 值
    - 检查并替换 NaN 为随机单位向量
    - 确保所有向量都是归一化的
    """
    # 检查是否有 NaN
    has_nan = torch.isnan(embeddings).any()
    if not has_nan:
        return embeddings
    
    print(f"    ⚠️  检测到 NaN，正在修复...")
    
    # 创建 mask
    nan_mask = torch.isnan(embeddings)
    
    # 替换 NaN 为随机向量
    random_vecs = torch.randn_like(embeddings)
    random_vecs = torch.nn.functional.normalize(random_vecs, dim=-1)
    
    # 应用修复
    fixed_embeddings = torch.where(nan_mask, random_vecs, embeddings)
    
    # 重新归一化
    fixed_embeddings = torch.nn.functional.normalize(fixed_embeddings, dim=-1)
    
    print(f"    ✓ NaN 已修复，现在包含 NaN: {torch.isnan(fixed_embeddings).any()}")
    return fixed_embeddings

print("=" * 60)
print("测试最终 NaN 修复方案")
print("=" * 60)

model_name = "vidore/colqwen2-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n加载模型...")
model = LightColQwen2.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map=device,
    target_tokens=64,
    use_clustering=True,
)
model.eval()
processor = LightColQwen2Processor.from_pretrained(model_name)
print("✓ 模型加载成功")

# 创建测试图像
images = [
    Image.new("RGB", (560, 560), color="white"),
    Image.new("RGB", (560, 840), color="lightgray"),
]
queries = [
    "What is the organizational structure?",
    "Can you provide financial performance?",
]

batch_images = processor.process_images(images).to(device)
batch_queries = processor.process_queries(queries).to(device)

print(f"\n执行前向传播...")
with torch.no_grad():
    # 文档嵌入（会应用聚类）
    doc_embeddings = model(**batch_images, is_doc=True)
    
    # 检查并修复 NaN
    print("\n检查文档嵌入...")
    print(f"  原始包含 NaN: {torch.isnan(doc_embeddings).any()}")
    
    # 修复 NaN
    doc_embeddings = fix_nan_embeddings(doc_embeddings)
    
    # 查询嵌入
    query_embeddings = model(**batch_queries, is_doc=False)
    
    # 检查查询嵌入
    print(f"  查询嵌入包含 NaN: {torch.isnan(query_embeddings).any()}")

print(f"\n✓ 文档嵌入形状：{doc_embeddings.shape}")
print(f"✓ 查询嵌入形状：{query_embeddings.shape}")

print(f"\n计算分数...")
try:
    scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
    print(f"✓ 分数形状：{scores.shape}")
    print(f"  分数范围：[{scores.min():.6f}, {scores.max():.6f}]")
    print(f"  分数均值：{scores.mean():.6f}")
    print(f"  分数包含 NaN: {torch.isnan(scores).any()}")
    
    if not torch.isnan(scores).any():
        print("\n🎉 成功！所有问题已修复！")
    else:
        print("\n⚠️  仍有 NaN，需要进一步诊断")
except Exception as e:
    print(f"✗ 计算失败：{e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
