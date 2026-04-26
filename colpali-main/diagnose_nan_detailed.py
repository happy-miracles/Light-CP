"""
详细诊断 NaN 问题的根源
"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

print("=" * 60)
print("详细诊断 NaN 问题")
print("=" * 60)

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
print(f"\n[3/4] 逐步诊断...")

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
    
    # 计算 pool_factor
    current_tokens = embeddings_for_clustering.shape[1]
    pool_factor = max(current_tokens // model.target_tokens, 1)
    print(f"  pool_factor: {pool_factor}")
    
    # 拆分 batch
    list_embeddings = list(embeddings_for_clustering.unbind(dim=0))
    
    # 应用聚类
    print("  调用 pool_embeddings...")
    pooled_list = model.pooler.pool_embeddings(
        list_embeddings,
        pool_factor=pool_factor,
        return_dict=False,
    )
    
    # 检查聚类结果
    print("\n  聚类结果检查:")
    for i, emb in enumerate(pooled_list):
        print(f"  Batch {i}:")
        print(f"    形状：{emb.shape}")
        print(f"    范数范围：[{emb.norm(dim=-1).min():.6f}, {emb.norm(dim=-1).max():.6f}]")
        print(f"    包含 NaN: {torch.isnan(emb).any()}")
        print(f"    包含 Inf: {torch.isinf(emb).any()}")
        
        # 检查每个 pooled embedding
        for j in range(emb.shape[0]):
            norm = emb[j].norm()
            if torch.isnan(norm):
                print(f"    ⚠️  第{j}个向量的范数是 NaN！")
            elif norm < 1e-6:
                print(f"    ⚠️  第{j}个向量接近 0: norm={norm:.10f}")
            else:
                print(f"    第{j}个向量：norm={norm:.6f}")
    
    # 3. Pad
    print("\n步骤 3: 应用 pad_sequence...")
    pooled_embeddings = torch.nn.utils.rnn.pad_sequence(
        pooled_list,
        batch_first=True,
        padding_value=0.0,
    )
    
    print(f"  形状：{pooled_embeddings.shape}")
    print(f"  包含 NaN: {torch.isnan(pooled_embeddings).any()}")
    
    # 4. 应用归一化
    print("\n步骤 4: 应用归一化...")
    non_zero_mask = pooled_embeddings.norm(dim=-1, keepdim=True) > 1e-6
    norms = pooled_embeddings.norm(dim=-1, keepdim=True)
    norms = torch.clamp(norms, min=1e-12)
    hidden_states = pooled_embeddings / norms
    hidden_states = hidden_states * non_zero_mask.float()
    
    print(f"  形状：{hidden_states.shape}")
    print(f"  范数范围：[{hidden_states.norm(dim=-1).min():.6f}, {hidden_states.norm(dim=-1).max():.6f}]")
    print(f"  包含 NaN: {torch.isnan(hidden_states).any()}")
    
    # 5. 测试分数计算
    print(f"\n[4/4] 测试分数计算...")
    query_inputs = processor.process_queries(queries).to(device)
    query_embeddings = model(**query_inputs, is_doc=False)
    
    print(f"  查询嵌入形状：{query_embeddings.shape}")
    print(f"  查询嵌入包含 NaN: {torch.isnan(query_embeddings).any()}")
    
    # 计算分数
    try:
        scores = processor.score_multi_vector(query_embeddings, hidden_states)
        print(f"\n  分数形状：{scores.shape}")
        print(f"  分数范围：[{scores.min():.6f}, {scores.max():.6f}]")
        print(f"  分数均值：{scores.mean():.6f}")
        print(f"  分数包含 NaN: {torch.isnan(scores).any()}")
    except Exception as e:
        print(f"\n  分数计算失败：{e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 60)
print("诊断完成")
print("=" * 60)
