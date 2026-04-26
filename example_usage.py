"""
Light-ColQwen2 简单使用示例

演示如何使用 Light-ColQwen2 进行文档检索
"""

import os
import torch
from PIL import Image

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


def main():
    print("=" * 80)
    print("Light-ColQwen2 使用示例")
    print("=" * 80)
    print()
    print(f"📂 Hugging Face 缓存位置：{D_DRIVE_CACHE}")
    print(f"   - 模型将下载到：{os.path.join(D_DRIVE_CACHE, 'hub')}")
    print()
    
    # 1. 加载模型
    print("[1/4] 加载模型...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = LightColQwen2.from_pretrained(
        "vidore/colqwen2-v1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        target_tokens=64,  # 压缩到 64 个 token
        use_clustering=True,
    )
    model.eval()
    
    processor = LightColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0")
    
    print(f"✓ 模型加载完成（设备：{device}）")
    print()
    
    # 2. 准备文档
    print("[2/4] 准备文档...")
    
    # 创建 3 个测试文档（实际使用时替换为您的文档图像）
    # 注意：图像尺寸必须是 28 的倍数（patch_size=14）
    documents = [
        Image.new("RGB", (560, 560), color="white"),     # 560 = 28 * 20
        Image.new("RGB", (560, 840), color="lightgray"), # 560x840
        Image.new("RGB", (840, 560), color="darkgray"),  # 840x560
    ]
    
    print(f"     文档数量：{len(documents)}")
    print()
    
    # 3. 编码文档（应用聚类）
    print("[3/4] 编码文档（应用语义聚类：768 → 64）...")
    
    batch_docs = processor.process_images(documents).to(device)
    
    with torch.no_grad():
        doc_embeddings = model(**batch_docs, is_doc=True)
    
    print(f"✓ 文档嵌入形状：{doc_embeddings.shape}")
    print(f"     原始：768 tokens/页")
    print(f"     压缩后：{doc_embeddings.shape[1]} tokens/页")
    print(f"     压缩比：{768/doc_embeddings.shape[1]:.1f}x")
    print()
    
    # 4. 准备查询
    print("[4/4] 准备查询...")
    
    queries = [
        "What is the main content?",
        "Describe the structure.",
        "What information is presented?",
    ]
    
    print(f"     查询数量：{len(queries)}")
    print()
    
    # 5. 编码查询（不聚类）
    print("编码查询（不聚类）...")
    
    batch_queries = processor.process_queries(queries).to(device)
    
    with torch.no_grad():
        query_embeddings = model(**batch_queries, is_doc=False)
    
    print(f"✓ 查询嵌入形状：{query_embeddings.shape}")
    print()
    
    # 6. 计算检索分数
    print("计算检索分数...")
    
    scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
    
    print("✓ 检索分数计算完成")
    print()
    
    # 7. 显示结果
    print("=" * 80)
    print("检索结果")
    print("=" * 80)
    print()
    
    for i, query in enumerate(queries):
        print(f"查询 {i+1}: {query}")
        print("-" * 80)
        
        # 获取该查询对所有文档的分数
        query_scores = scores[i]
        
        # 排序
        sorted_indices = torch.argsort(query_scores, descending=True)
        
        for rank, idx in enumerate(sorted_indices):
            doc_idx = idx.item()
            score = query_scores[idx].item()
            
            print(f"  Rank {rank+1}: 文档 {doc_idx+1} - 分数：{score:.3f}")
        
        print()
    
    # 8. 保存嵌入（可选）
    print("=" * 80)
    print("保存嵌入（可选）")
    print("=" * 80)
    print()
    
    # 移动到 CPU 并保存
    doc_embeddings_cpu = doc_embeddings.cpu()
    
    import pickle
    output_file = "doc_embeddings.pkl"
    
    with open(output_file, "wb") as f:
        pickle.dump(doc_embeddings_cpu, f)
    
    print(f"✓ 文档嵌入已保存到：{output_file}")
    print(f"     文件大小：{doc_embeddings_cpu.numel() * 2 / 1024:.1f} KB (float16)")
    print()
    
    # 9. 总结
    print("=" * 80)
    print("总结")
    print("=" * 80)
    print()
    
    print("✅ Light-ColQwen2 使用流程:")
    print("     1. 加载模型")
    print("     2. 处理文档（自动应用 768→64 聚类）")
    print("     3. 处理查询（不聚类）")
    print("     4. 计算相似度分数")
    print("     5. 排序并返回结果")
    print()
    
    print("📊 性能指标:")
    print(f"     • 存储压缩：{768/doc_embeddings.shape[1]:.1f}x")
    print(f"     • 存储减少：{(1 - doc_embeddings.shape[1]/768) * 100:.1f}%")
    print(f"     • 每页大小：{doc_embeddings_cpu.numel() * 2 / 1024:.1f} KB")
    print()
    
    print("💡 提示:")
    print("     • 实际使用时，可以预先编码所有文档并保存")
    print("     • 查询时只需加载查询和已保存的文档嵌入")
    print("     • 使用 faiss 等库可以加速大规模检索")
    print()
    
    print("=" * 80)


if __name__ == "__main__":
    main()
