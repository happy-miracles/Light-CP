"""
超简化对比评估脚本
完全绕过 colpali_engine 包，避免所有版本冲突
使用 transformers.AutoModel 和自定义聚类
"""

import os
import sys
import json
import math

# ========== 设置 Hugging Face 缓存 ==========
# 使用 C 盘已下载的数据集
C_DRIVE_DATASETS = "C:\\Users\\27361\\.cache\\huggingface\\datasets"
os.environ['HF_DATASETS_CACHE'] = C_DRIVE_DATASETS

# 模型使用 D 盘缓存
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
# ===================================================

import torch
from tqdm import tqdm
from datasets import load_dataset
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
import numpy as np


def calculate_ndcg(relevance_scores, k=5):
    """计算 NDCG@k"""
    if not relevance_scores or k <= 0:
        return 0.0
    
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores[:k]))
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_scores[:k]))
    
    return dcg / idcg if idcg > 0 else 0.0


def score_multi_vector(query_embeddings, document_embeddings):
    """
    ColBERT-style late interaction scoring
    """
    orig_dtype = query_embeddings.dtype
    if query_embeddings.dtype == torch.float16:
        query_embeddings = query_embeddings.float()
        document_embeddings = document_embeddings.float()
    
    similarity_matrix = torch.einsum("bnd,bsd->bns", query_embeddings, document_embeddings)
    max_similarities, _ = similarity_matrix.max(dim=2)
    scores = max_similarities.sum(dim=1)
    
    if orig_dtype == torch.float16:
        scores = scores.half()
    
    return scores


def hierarchical_clustering(embeddings, target_tokens=64):
    """
    对 embeddings 应用层次聚类
    
    Args:
        embeddings: torch.Tensor (batch_size, seq_len, dim)
        target_tokens: 目标 token 数量
    
    Returns:
        clustered_embeddings: torch.Tensor (batch_size, target_tokens, dim)
    """
    batch_size, seq_len, dim = embeddings.shape
    
    # 转换为 numpy 数组进行处理
    embeddings_np = embeddings.cpu().float().numpy()  # (batch_size, seq_len, dim)
    
    clustered_list = []
    
    for i in range(batch_size):
        emb = embeddings_np[i]  # (seq_len, dim)
        
        # 层次聚类
        # 计算距离矩阵
        distances = pdist(emb, metric='cosine')
        
        # 层次聚类（Ward 方法）
        linkage_matrix = linkage(distances, method='ward')
        
        # 切割树得到 target_tokens 个簇
        cluster_labels = fcluster(linkage_matrix, target_tokens, criterion='maxclust')
        
        # 对每个簇计算中心
        clustered_emb = []
        for cluster_id in range(1, target_tokens + 1):
            cluster_mask = cluster_labels == cluster_id
            if cluster_mask.sum() > 0:
                cluster_center = emb[cluster_mask].mean(axis=0)
                clustered_emb.append(cluster_center)
            else:
                # 如果簇为空，使用随机向量
                clustered_emb.append(np.zeros(dim))
        
        # 填充到 target_tokens 个
        while len(clustered_emb) < target_tokens:
            clustered_emb.append(np.zeros(dim))
        
        clustered_list.append(np.array(clustered_emb[:target_tokens]))
    
    # 转换回 torch tensor
    clustered = torch.tensor(np.array(clustered_list), dtype=embeddings.dtype, device=embeddings.device)
    
    # L2 归一化
    norms = clustered.norm(dim=-1, keepdim=True)
    norms = torch.clamp(norms, min=1e-12)
    clustered = clustered / norms
    
    return clustered


def evaluate_baseline(dataset_name, device="cuda", cache_dir=None):
    """
    评估 Baseline (原始 ColQwen2)
    使用 transformers.AutoModel
    """
    print(f"\n{'='*60}")
    print(f"评估 Baseline (原始 ColQwen2, 768 tokens)")
    print(f"{'='*60}")
    
    from transformers import AutoModel, AutoProcessor
    
    # 加载模型
    print("加载模型...")
    model = AutoModel.from_pretrained(
        "vidore/colqwen2-v1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    
    processor = AutoProcessor.from_pretrained(
        "vidore/colqwen2-v1.0",
        trust_remote_code=True,
    )
    
    model.eval()
    
    # 加载数据集
    print(f"加载数据集：{dataset_name}")
    if cache_dir:
        print(f"使用本地缓存：{cache_dir}")
        dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    else:
        dataset = load_dataset(dataset_name)
    
    test_set = dataset['test'] if 'test' in dataset else dataset['train']
    print(f"测试集大小：{len(test_set)}")
    
    # 构建查询到相关文档的映射
    query_to_relevant_docs = {}
    all_docs = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="准备数据")):
        query = item.get('query', '')
        image = item.get('image')
        
        if not query or image is None:
            continue
        
        doc_id = f"doc_{idx}"
        all_docs[doc_id] = image
        
        if query not in query_to_relevant_docs:
            query_to_relevant_docs[query] = []
        query_to_relevant_docs[query].append(doc_id)
    
    print(f"唯一查询数：{len(query_to_relevant_docs)}")
    print(f"文档数：{len(all_docs)}")
    
    # 对所有文档编码
    print("\n对文档编码...")
    doc_embeddings = {}
    
    for doc_id, image in tqdm(all_docs.items(), desc="编码文档"):
        try:
            batch_images = processor.process_images([image]).to(device)
            
            with torch.no_grad():
                doc_emb = model(**batch_images)
            
            doc_embeddings[doc_id] = doc_emb
        except Exception as e:
            print(f"编码文档 {doc_id} 时出错：{e}")
            continue
    
    # 对每个查询进行评估
    print("\n评估查询...")
    all_ndcg_scores = []
    all_mrr_scores = []
    all_recall_scores = []
    
    for query, relevant_doc_ids in tqdm(query_to_relevant_docs.items(), desc="评估查询"):
        try:
            # 编码查询
            batch_queries = processor.process_queries([query]).to(device)
            
            with torch.no_grad():
                query_emb = model(**batch_queries)
            
            # 检索所有文档
            doc_scores = {}
            for doc_id, doc_emb in doc_embeddings.items():
                scores = score_multi_vector(query_emb, doc_emb)
                doc_scores[doc_id] = scores[0].cpu().item()
            
            # 按分数排序
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 创建相关性列表
            relevance_list = []
            for doc_id, score in sorted_docs:
                rel = 1.0 if doc_id in relevant_doc_ids else 0.0
                relevance_list.append(rel)
            
            # 计算指标
            ndcg = calculate_ndcg(relevance_list, k=5)
            
            # MRR
            mrr = 0.0
            for i, doc_id in enumerate([d[0] for d in sorted_docs]):
                if doc_id in relevant_doc_ids:
                    mrr = 1.0 / (i + 1)
                    break
            
            # Recall@5
            top_5_docs = [d[0] for d in sorted_docs[:5]]
            relevant_in_top_5 = sum(1 for doc_id in top_5_docs if doc_id in relevant_doc_ids)
            recall = relevant_in_top_5 / len(relevant_doc_ids) if relevant_doc_ids else 0.0
            
            all_ndcg_scores.append(ndcg)
            all_mrr_scores.append(mrr)
            all_recall_scores.append(recall)
            
        except Exception as e:
            print(f"评估查询时出错：{e}")
            continue
    
    results = {
        'model_label': 'ColQwen2 (768 tokens, no clustering)',
        'ndcg_at_5': sum(all_ndcg_scores) / len(all_ndcg_scores) if all_ndcg_scores else 0.0,
        'mrr': sum(all_mrr_scores) / len(all_mrr_scores) if all_mrr_scores else 0.0,
        'recall_at_5': sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0,
        'num_queries': len(query_to_relevant_docs),
        'num_documents': len(doc_embeddings),
    }
    
    return results


def evaluate_light_with_clustering(dataset_name, target_tokens=64, device="cuda", cache_dir=None):
    """
    评估 Light-ColQwen2（使用 AutoModel + 自定义聚类）
    """
    print(f"\n{'='*60}")
    print(f"评估 Light-ColQwen2 (target_tokens={target_tokens})")
    print(f"{'='*60}")
    
    from transformers import AutoModel, AutoProcessor
    
    # 加载模型
    print("加载模型...")
    model = AutoModel.from_pretrained(
        "vidore/colqwen2-v1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    
    processor = AutoProcessor.from_pretrained(
        "vidore/colqwen2-v1.0",
        trust_remote_code=True,
    )
    
    model.eval()
    
    # 加载数据集
    print(f"加载数据集：{dataset_name}")
    if cache_dir:
        print(f"使用本地缓存：{cache_dir}")
        dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    else:
        dataset = load_dataset(dataset_name)
    
    test_set = dataset['test'] if 'test' in dataset else dataset['train']
    print(f"测试集大小：{len(test_set)}")
    
    # 构建查询到相关文档的映射
    query_to_relevant_docs = {}
    all_docs = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="准备数据")):
        query = item.get('query', '')
        image = item.get('image')
        
        if not query or image is None:
            continue
        
        doc_id = f"doc_{idx}"
        all_docs[doc_id] = image
        
        if query not in query_to_relevant_docs:
            query_to_relevant_docs[query] = []
        query_to_relevant_docs[query].append(doc_id)
    
    print(f"唯一查询数：{len(query_to_relevant_docs)}")
    print(f"文档数：{len(all_docs)}")
    
    # 对所有文档编码（应用聚类）
    print("\n对文档编码（应用聚类）...")
    doc_embeddings = {}
    
    for doc_id, image in tqdm(all_docs.items(), desc="编码文档"):
        try:
            batch_images = processor.process_images([image]).to(device)
            
            with torch.no_grad():
                doc_emb = model(**batch_images)
            
            # 应用聚类压缩到 target_tokens
            doc_emb_clustered = hierarchical_clustering(doc_emb, target_tokens=target_tokens)
            
            doc_embeddings[doc_id] = doc_emb_clustered
        except Exception as e:
            print(f"编码文档 {doc_id} 时出错：{e}")
            continue
    
    # 对每个查询进行评估
    print("\n评估查询...")
    all_ndcg_scores = []
    all_mrr_scores = []
    all_recall_scores = []
    
    for query, relevant_doc_ids in tqdm(query_to_relevant_docs.items(), desc="评估查询"):
        try:
            # 编码查询（不聚类）
            batch_queries = processor.process_queries([query]).to(device)
            
            with torch.no_grad():
                query_emb = model(**batch_queries)
            
            # 检索所有文档
            doc_scores = {}
            for doc_id, doc_emb in doc_embeddings.items():
                scores = score_multi_vector(query_emb, doc_emb)
                doc_scores[doc_id] = scores[0].cpu().item()
            
            # 按分数排序
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 创建相关性列表
            relevance_list = []
            for doc_id, score in sorted_docs:
                rel = 1.0 if doc_id in relevant_doc_ids else 0.0
                relevance_list.append(rel)
            
            # 计算指标
            ndcg = calculate_ndcg(relevance_list, k=5)
            
            # MRR
            mrr = 0.0
            for i, doc_id in enumerate([d[0] for d in sorted_docs]):
                if doc_id in relevant_doc_ids:
                    mrr = 1.0 / (i + 1)
                    break
            
            # Recall@5
            top_5_docs = [d[0] for d in sorted_docs[:5]]
            relevant_in_top_5 = sum(1 for doc_id in top_5_docs if doc_id in relevant_doc_ids)
            recall = relevant_in_top_5 / len(relevant_doc_ids) if relevant_doc_ids else 0.0
            
            all_ndcg_scores.append(ndcg)
            all_mrr_scores.append(mrr)
            all_recall_scores.append(recall)
            
        except Exception as e:
            print(f"评估查询时出错：{e}")
            continue
    
    results = {
        'model_label': f'Light-ColQwen2 ({target_tokens} tokens, with clustering)',
        'ndcg_at_5': sum(all_ndcg_scores) / len(all_ndcg_scores) if all_ndcg_scores else 0.0,
        'mrr': sum(all_mrr_scores) / len(all_mrr_scores) if all_mrr_scores else 0.0,
        'recall_at_5': sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0,
        'num_queries': len(query_to_relevant_docs),
        'num_documents': len(doc_embeddings),
    }
    
    return results


def main():
    print("=" * 60)
    print("Light-ColQwen2 vs Baseline 超简化对比评估")
    print("=" * 60)
    
    # 配置
    TARGET_TOKENS = 64
    OUTPUT_DIR = "./results_ultra_simple"
    
    # 本地数据集缓存路径
    DATASET_CACHE_DIR = "C:\\Users\\27361\\.cache\\huggingface\\datasets\\vidore___tabfquad_test_subsampled"
    
    # 只评估 TabFQuad
    DATASET_NAME = "vidore/tabfquad_test_subsampled"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Light-ColQwen2 target_tokens: {TARGET_TOKENS}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"数据集缓存：{DATASET_CACHE_DIR}")
    print(f"设备：{device}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    comparison_results = {}
    
    # 评估 Baseline
    baseline_results = evaluate_baseline(DATASET_NAME, device, cache_dir=DATASET_CACHE_DIR)
    if baseline_results:
        comparison_results['baseline'] = baseline_results
        print(f"\n✓ Baseline 评估完成")
        print(f"  NDCG@5: {baseline_results['ndcg_at_5']:.4f}")
        print(f"  MRR: {baseline_results['mrr']:.4f}")
        print(f"  Recall@5: {baseline_results['recall_at_5']:.4f}")
    else:
        print("\n✗ Baseline 评估失败")
        comparison_results['baseline'] = {'error': 'Failed to evaluate baseline'}
    
    # 评估 Light-ColQwen2
    light_results = evaluate_light_with_clustering(
        DATASET_NAME, 
        target_tokens=TARGET_TOKENS, 
        device=device,
        cache_dir=DATASET_CACHE_DIR
    )
    if light_results:
        comparison_results['light'] = light_results
        print(f"\n✓ Light-ColQwen2 评估完成")
        print(f"  NDCG@5: {light_results['ndcg_at_5']:.4f}")
        print(f"  MRR: {light_results['mrr']:.4f}")
        print(f"  Recall@5: {light_results['recall_at_5']:.4f}")
    else:
        print("\n✗ Light-ColQwen2 评估失败")
        comparison_results['light'] = {'error': 'Failed to evaluate Light-ColQwen2'}
    
    # 计算性能差异
    if baseline_results and light_results and 'error' not in baseline_results and 'error' not in light_results:
        ndcg_drop = baseline_results['ndcg_at_5'] - light_results['ndcg_at_5']
        ndcg_drop_pct = (ndcg_drop / baseline_results['ndcg_at_5']) * 100 if baseline_results['ndcg_at_5'] > 0 else 0
        
        comparison_results['comparison'] = {
            'ndcg_drop_absolute': ndcg_drop,
            'ndcg_drop_percent': ndcg_drop_pct,
            'storage_reduction': 91.7,  # 768 -> 64 tokens
        }
        
        print(f"\n{'='*60}")
        print(f"性能对比总结")
        print(f"{'='*60}")
        print(f"NDCG@5 下降：{ndcg_drop:.4f} ({ndcg_drop_pct:.2f}%)")
        print(f"存储减少：91.7% (768 -> 64 tokens)")
        print(f"{'='*60}")
    
    # 保存结果
    output_file = os.path.join(OUTPUT_DIR, "comparison_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 结果已保存到：{output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
