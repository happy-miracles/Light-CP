"""
诊断 NaN 问题的根源
"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

print("=" * 60)
print("NaN 问题诊断")
print("=" * 60)

# 加载模型
model_name = "vidore/colqwen2-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n[1/4] 加载模型...")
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
print(f"\n[2/4] 创建测试输入...")
images = [
    Image.new("RGB", (560, 560), color="white"),
    Image.new("RGB", (560, 840), color="lightgray"),
]
queries = ["What is the organizational structure?"]

batch_images = processor.process_images(images).to(device)
print("✓ 输入处理完成")

# 测试前向传播
print(f"\n[3/4] 文档前向传播（逐步诊断）...")

with torch.no_grad():
    # 1. 获取原始嵌入
    print("\n步骤 1: 获取 ColQwen2 原始嵌入...")
    embeddings = model(**batch_images, is_doc=False)  # 不聚类
    print(f"  形状：{embeddings.shape}")
    print(f"  数据类型：{embeddings.dtype}")
    print(f"  范数范围：[{embeddings.norm(dim=-1).min():.6f}, {embeddings.norm(dim=-1).max():.6f}]")
    print(f"  包含 NaN: {torch.isnan(embeddings).any()}")
    print(f"  包含 Inf: {torch.isinf(embeddings).any()}")
    
    # 2. 手动应用聚类
    print("\n步骤 2: 手动应用聚类...")
    embeddings_for_clustering = embeddings.clone()
    
    # 聚类前检查
    print(f"  聚类前形状：{embeddings_for_clustering.shape}")
    print(f"  聚类前范数范围：[{embeddings_for_clustering.norm(dim=-1).min():.6f}, {embeddings_for_clustering.norm(dim=-1).max():.6f}]")
    
    # 应用聚类
    pooled_embeddings = model._apply_semantic_clustering(embeddings_for_clustering)
    
    # 聚类后检查
    print(f"  聚类后形状：{pooled_embeddings.shape}")
    print(f"  聚类后范数范围：[{pooled_embeddings.norm(dim=-1).min():.6f}, {pooled_embeddings.norm(dim=-1).max():.6f}]")
    print(f"  包含 NaN: {torch.isnan(pooled_embeddings).any()}")
    print(f"  包含 Inf: {torch.isinf(pooled_embeddings).any()}")
    
    # 检查是否有零向量
    norms = pooled_embeddings.norm(dim=-1)
    zero_vectors = (norms < 1e-10).sum().item()
    print(f"  接近零的向量数：{zero_vectors}")
    
    # 3. 应用归一化
    print("\n步骤 3: 应用 L2 归一化...")
    norms = pooled_embeddings.norm(dim=-1, keepdim=True)
    print(f"  归一化前范数范围：[{norms.min():.6f}, {norms.max():.6f}]")
    
    # 检查 clamp 前的最小值
    print(f"  clamp 前最小值：{norms.min():.15f}")
    
    norms_clamped = torch.clamp(norms, min=1e-12)
    print(f"  clamp 后最小值：{norms_clamped.min():.15f}")
    
    normalized = pooled_embeddings / norms_clamped
    
    # 归一化后检查
    print(f"  归一化后形状：{normalized.shape}")
    print(f"  归一化后范数范围：[{normalized.norm(dim=-1).min():.6f}, {normalized.norm(dim=-1).max():.6f}]")
    print(f"  包含 NaN: {torch.isnan(normalized).any()}")
    print(f"  包含 Inf: {torch.isinf(normalized).any()}")
    
    # 4. 测试分数计算
    print(f"\n[4/4] 测试分数计算...")
    query_inputs = processor.process_queries(queries).to(device)
    query_embeddings = model(**query_inputs, is_doc=False)
    
    print(f"  查询嵌入形状：{query_embeddings.shape}")
    print(f"  查询嵌入范数范围：[{query_embeddings.norm(dim=-1).min():.6f}, {query_embeddings.norm(dim=-1).max():.6f}]")
    print(f"  查询嵌入包含 NaN: {torch.isnan(query_embeddings).any()}")
    
    # 计算分数
    scores = processor.score_multi_vector(query_embeddings, normalized)
    print(f"\n  分数形状：{scores.shape}")
    print(f"  分数范围：[{scores.min():.6f}, {scores.max():.6f}]")
    print(f"  分数均值：{scores.mean():.6f}")
    print(f"  分数包含 NaN: {torch.isnan(scores).any()}")

print("\n" + "=" * 60)
print("诊断完成")
print("=" * 60)
