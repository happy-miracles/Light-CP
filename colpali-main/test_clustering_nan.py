"""
测试聚类过程中是否产生 NaN
"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

print("=" * 60)
print("测试聚类过程中的 NaN")
print("=" * 60)

# 加载模型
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
]
batch_images = processor.process_images(images).to(device)

print("\n执行前向传播...")
with torch.no_grad():
    # 先获取原始嵌入
    original_embeddings = model(**batch_images, is_doc=False)
    print(f"\n原始嵌入:")
    print(f"  形状：{original_embeddings.shape}")
    print(f"  范数：{original_embeddings.norm(dim=-1)}")
    print(f"  NaN: {torch.isnan(original_embeddings).any()}")
    
    # 手动执行聚类
    print(f"\n手动执行聚类...")
    current_tokens = original_embeddings.shape[1]
    pool_factor = max(current_tokens // model.target_tokens, 1)
    print(f"  pool_factor: {pool_factor}")
    
    list_embeddings = list(original_embeddings.unbind(dim=0))
    
    # 调用 pool_embeddings
    pooled_list = model.pooler.pool_embeddings(
        list_embeddings,
        pool_factor=pool_factor,
        return_dict=False,
    )
    
    print(f"\n聚类后 (pad 之前):")
    for i, emb in enumerate(pooled_list):
        print(f"  Batch {i}:")
        print(f"    形状：{emb.shape}")
        print(f"    范数范围：[{emb.norm(dim=-1).min():.6f}, {emb.norm(dim=-1).max():.6f}]")
        print(f"    NaN: {torch.isnan(emb).any()}")
        print(f"    Inf: {torch.isinf(emb).any()}")
        
        # 检查每个 pooled embedding
        for j in range(emb.shape[0]):
            single_norm = emb[j].norm()
            if single_norm < 1e-6:
                print(f"    ⚠️  第{j}个向量接近 0: norm={single_norm:.10f}")
    
    # Pad
    pooled_embeddings = torch.nn.utils.rnn.pad_sequence(
        pooled_list,
        batch_first=True,
        padding_value=0.0,
    )
    
    print(f"\nPad 后:")
    print(f"  形状：{pooled_embeddings.shape}")
    print(f"  范数范围：[{pooled_embeddings.norm(dim=-1).min():.6f}, {pooled_embeddings.norm(dim=-1).max():.6f}]")
    print(f"  NaN: {torch.isnan(pooled_embeddings).any()}")
    
    # 尝试归一化
    print(f"\n尝试归一化...")
    norms = pooled_embeddings.norm(dim=-1, keepdim=True)
    print(f"  归一化前范数：[{norms.min():.10f}, {norms.max():.10f}]")
    
    # 检查哪些位置是 0
    zero_mask = (norms < 1e-10)
    print(f"  接近 0 的向量数：{zero_mask.sum().item()}")
    
    # Clamp 并归一化
    norms_clamped = torch.clamp(norms, min=1e-12)
    normalized = pooled_embeddings / norms_clamped
    
    print(f"\n归一化后:")
    print(f"  范数范围：[{normalized.norm(dim=-1).min():.6f}, {normalized.norm(dim=-1).max():.6f}]")
    print(f"  NaN: {torch.isnan(normalized).any()}")
    print(f"  Inf: {torch.isinf(normalized).any()}")
    
    # 测试分数
    queries = ["test query"]
    query_inputs = processor.process_queries(queries).to(device)
    query_embeddings = model(**query_inputs, is_doc=False)
    
    scores = processor.score_multi_vector(query_embeddings, normalized)
    print(f"\n分数:")
    print(f"  形状：{scores.shape}")
    print(f"  范围：[{scores.min():.6f}, {scores.max():.6f}]")
    print(f"  NaN: {torch.isnan(scores).any()}")

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
