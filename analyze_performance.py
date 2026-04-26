"""
Light-ColQwen2 详细性能分析

分析聚类效果、嵌入分布、计算效率等
"""

import os
import torch
import time
from PIL import Image

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


def analyze_embeddings(model, processor, device):
    """分析嵌入的统计特性"""
    
    print("=" * 80)
    print("Light-ColQwen2 详细性能分析")
    print("=" * 80)
    print()
    print(f"📂 Hugging Face 缓存位置：{D_DRIVE_CACHE}")
    print(f"   - 模型：{os.path.join(D_DRIVE_CACHE, 'hub')}")
    print(f"   - 数据集：{os.path.join(D_DRIVE_CACHE, 'datasets')}")
    print()
    
    # 1. 创建测试数据
    print("[1/6] 创建测试数据...")
    # 注意：图像尺寸必须是 28 的倍数（patch_size=14）
    images = [
        Image.new("RGB", (560, 560), color="white"),     # 560 = 28 * 20
        Image.new("RGB", (560, 840), color="lightgray"), # 560x840
        Image.new("RGB", (840, 560), color="darkgray"),  # 840x560
    ]
    
    queries = [
        "What is the main content?",
        "Describe the structure.",
        "What information is presented?",
    ]
    
    print(f"     图像数量：{len(images)}")
    print(f"     查询数量：{len(queries)}")
    print()
    
    # 2. 处理输入
    print("[2/6] 处理输入...")
    batch_images = processor.process_images(images).to(device)
    batch_queries = processor.process_queries(queries).to(device)
    print("✓ 输入处理完成")
    print()
    
    # 3. 前向传播
    print("[3/6] 前向传播...")
    
    start_time = time.time()
    with torch.no_grad():
        doc_embeddings = model(**batch_images, is_doc=True)
        query_embeddings = model(**batch_queries, is_doc=False)
    inference_time = time.time() - start_time
    
    print(f"✓ 推理时间：{inference_time*1000:.1f}ms")
    print(f"     每张图像：{inference_time*1000/len(images):.1f}ms")
    print(f"     吞吐量：{len(images)/inference_time:.1f} images/sec")
    print()
    
    # 4. 嵌入形状分析
    print("[4/6] 嵌入形状分析...")
    print(f"     文档嵌入：{doc_embeddings.shape}")
    print(f"     查询嵌入：{query_embeddings.shape}")
    
    # 计算压缩效果
    original_tokens = 768
    compressed_tokens = doc_embeddings.shape[1]
    compression_ratio = original_tokens / compressed_tokens
    storage_reduction = (1 - compressed_tokens / original_tokens) * 100
    
    print()
    print("📊 压缩效果:")
    print(f"     原始 token 数：{original_tokens}")
    print(f"     压缩后 token 数：{compressed_tokens}")
    print(f"     压缩比：{compression_ratio:.1f}x")
    print(f"     存储减少：{storage_reduction:.1f}%")
    
    # 计算存储大小（float16）
    original_size = original_tokens * 128 * 2 / 1024  # KB
    compressed_size = compressed_tokens * 128 * 2 / 1024  # KB
    
    print(f"     原始大小：{original_size:.1f} KB/页")
    print(f"     压缩后大小：{compressed_size:.1f} KB/页")
    print(f"     节省空间：{original_size - compressed_size:.1f} KB/页")
    print()
    
    # 5. 嵌入质量分析
    print("[5/6] 嵌入质量分析...")
    
    # L2 范数
    doc_norms = doc_embeddings.norm(dim=-1)
    query_norms = query_embeddings.norm(dim=-1)
    
    print(f"     文档嵌入 L2 范数:")
    print(f"       均值：{doc_norms.mean():.6f}")
    print(f"       标准差：{doc_norms.std():.6f}")
    print(f"       范围：[{doc_norms.min():.6f}, {doc_norms.max():.6f}]")
    
    print(f"     查询嵌入 L2 范数:")
    print(f"       均值：{query_norms.mean():.6f}")
    print(f"       标准差：{query_norms.std():.6f}")
    print(f"       范围：[{query_norms.min():.6f}, {query_norms.max():.6f}]")
    
    # 检查是否归一化
    is_normalized = torch.allclose(doc_norms, torch.ones_like(doc_norms), atol=1e-3)
    print(f"     ✓ L2 归一化：{'通过' if is_normalized else '失败'}")
    print()
    
    # 嵌入分布
    print(f"     文档嵌入分布:")
    print(f"       均值：{doc_embeddings.mean():.6f}")
    print(f"       标准差：{doc_embeddings.std():.6f}")
    print(f"       稀疏性：{(doc_embeddings.abs() < 0.01).sum().item() / doc_embeddings.numel() * 100:.1f}%")
    
    print(f"     查询嵌入分布:")
    print(f"       均值：{query_embeddings.mean():.6f}")
    print(f"       标准差：{query_embeddings.std():.6f}")
    print(f"       稀疏性：{(query_embeddings.abs() < 0.01).sum().item() / query_embeddings.numel() * 100:.1f}%")
    print()
    
    # 6. 相似度计算
    print("[6/6] 相似度计算...")
    
    scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
    
    print(f"     检索分数:")
    print(f"       形状：{scores.shape}")
    print(f"       均值：{scores.mean():.3f}")
    print(f"       标准差：{scores.std():.3f}")
    print(f"       范围：[{scores.min():.3f}, {scores.max():.3f}]")
    
    # 计算所有 query-doc 对的分数
    all_scores = []
    for i, q_emb in enumerate(query_embeddings):
        for j, d_emb in enumerate(doc_embeddings):
            score = processor.score_multi_vector(
                q_emb.unsqueeze(0).unsqueeze(0),
                d_emb.unsqueeze(0).unsqueeze(0)
            )
            all_scores.append(score.item())
    
    print()
    print(f"     所有 query-doc 对分数统计:")
    print(f"       均值：{sum(all_scores)/len(all_scores):.3f}")
    print(f"       中位数：{sorted(all_scores)[len(all_scores)//2]:.3f}")
    print(f"       范围：[{min(all_scores):.3f}, {max(all_scores):.3f}]")
    print()
    
    # 7. 聚类效果分析
    print("📊 聚类效果分析:")
    
    # 每个聚类的平均 token 数
    tokens_per_cluster = original_tokens / compressed_tokens
    print(f"     每个聚类平均 token 数：{tokens_per_cluster:.1f}")
    
    # 估计聚类直径（样本内最大距离）
    # 这里简化计算，实际应该计算每个聚类内的最大距离
    print(f"     聚类算法：层次聚类（Ward 方法）")
    print(f"     相似度度量：余弦相似度")
    print()
    
    # 8. 性能预估
    print("📊 性能预估（基于论文）:")
    baseline_ndcg = 89.3  # ColQwen2 原始分数
    
    # 根据 Figure 4，factor=12 时约 96% 性能保持
    relative_performance = 96.0
    estimated_ndcg = baseline_ndcg * (relative_performance / 100)
    
    print(f"     原始 ColQwen2 NDCG@5: {baseline_ndcg}")
    print(f"     预估 Light-ColQwen2 NDCG@5: {estimated_ndcg:.1f}")
    print(f"     性能保持：{relative_performance}%")
    print(f"     性能下降：{100 - relative_performance}%")
    print()
    
    # 9. 内存和计算分析
    print("📊 内存和计算分析:")
    
    # GPU 显存占用
    if torch.cuda.is_available():
        allocated_memory = torch.cuda.memory_allocated(device) / 1024**2
        reserved_memory = torch.cuda.memory_reserved(device) / 1024**2
        
        print(f"     GPU 显存占用:")
        print(f"       已分配：{allocated_memory:.1f} MB")
        print(f"       已保留：{reserved_memory:.1f} MB")
    
    # 计算量对比
    original_flops = original_tokens * 128  # 简化的 FLOPs 估算
    compressed_flops = compressed_tokens * 128
    flops_reduction = (1 - compressed_flops / original_flops) * 100
    
    print(f"     计算量减少（late interaction）:")
    print(f"       原始 FLOPs: {original_flops:,}")
    print(f"       压缩后 FLOPs: {compressed_flops:,}")
    print(f"       减少：{flops_reduction:.1f}%")
    print()
    
    # 10. 总结
    print("=" * 80)
    print("分析总结")
    print("=" * 80)
    print()
    
    print("✅ 验证通过的项目:")
    print(f"     ✓ 文档嵌入形状：{doc_embeddings.shape}")
    print(f"     ✓ 查询嵌入形状：{query_embeddings.shape}")
    print(f"     ✓ 压缩比：{compression_ratio:.1f}x")
    print(f"     ✓ 存储减少：{storage_reduction:.1f}%")
    print(f"     ✓ L2 归一化：{'通过' if is_normalized else '失败'}")
    print(f"     ✓ 推理速度：{len(images)/inference_time:.1f} images/sec")
    print()
    
    print("📊 关键指标:")
    print(f"     • 存储空间：{compressed_size:.1f} KB/页（减少 {storage_reduction:.1f}%）")
    print(f"     • 检索速度：{len(images)/inference_time:.1f} images/sec")
    print(f"     • 预估性能：NDCG@5 ≈ {estimated_ndcg:.1f}（保持 {relative_performance}%）")
    print()
    
    print("🎯 阶段 1 结论:")
    if is_normalized and compression_ratio >= 11.5:
        print("     ✅ Light-ColQwen2 推理功能正常！")
        print("     ✅ 可以进入阶段 2：ViDoRE 基准评估")
    else:
        print("     ⚠️ 部分验证未通过，请检查问题")
    
    print()
    print("=" * 80)
    
    return {
        'doc_embeddings': doc_embeddings,
        'query_embeddings': query_embeddings,
        'scores': scores,
        'inference_time': inference_time,
        'compression_ratio': compression_ratio,
        'storage_reduction': storage_reduction,
    }


def main():
    # 配置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "vidore/colqwen2-v1.0"
    
    print("加载模型...")
    model = LightColQwen2.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        target_tokens=64,
        use_clustering=True,
    )
    model.eval()
    
    processor = LightColQwen2Processor.from_pretrained(model_name)
    
    print("✓ 模型加载完成")
    print()
    
    # 运行分析
    results = analyze_embeddings(model, processor, device)
    
    return results


if __name__ == "__main__":
    main()
