"""
备选方案：使用 ColPali 官方评估脚本
如果 vidore-benchmark 不可用，使用此脚本
"""

import os
import sys
import json
from pathlib import Path

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

import torch
from tqdm import tqdm
from datasets import load_dataset
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


def calculate_ndcg(relevance_scores, k=5):
    """计算 NDCG@k（支持多相关文档）"""
    import math
    
    if not relevance_scores or k <= 0:
        return 0.0
    
    # DCG
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores[:k]))
    
    # IDCG
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_scores[:k]))
    
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_with_official_logic(model, processor, dataset_name, device="cuda"):
    """
    使用官方评估逻辑
    正确处理多相关文档
    """
    print(f"\n评估数据集：{dataset_name}")
    
    # 加载数据集
    dataset = load_dataset(dataset_name)
    test_set = dataset['test'] if 'test' in dataset else dataset['train']
    
    print(f"  测试集大小：{len(test_set)}")
    
    # 构建查询到相关文档的映射
    # 关键：正确处理多相关文档
    query_to_relevant_docs = {}
    all_docs = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="准备数据")):
        query = item.get('query', '')
        image = item.get('image')
        
        if not query or image is None:
            continue
        
        # 创建文档 ID
        doc_id = f"doc_{idx}"
        all_docs[doc_id] = image
        
        # 一个 query 可能对应多个 docs
        if query not in query_to_relevant_docs:
            query_to_relevant_docs[query] = []
        query_to_relevant_docs[query].append(doc_id)
    
    print(f"  唯一查询数：{len(query_to_relevant_docs)}")
    print(f"  文档数：{len(all_docs)}")
    
    # 对所有文档编码
    print("\n对文档编码...")
    doc_embeddings = {}
    
    for doc_id, image in tqdm(all_docs.items(), desc="编码文档"):
        try:
            batch_images = processor.process_images([image]).to(device)
            
            with torch.no_grad():
                doc_emb = model(**batch_images, is_doc=True)
            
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
                query_emb = model(**batch_queries, is_doc=False)
            
            # 检索所有文档
            doc_scores = {}
            for doc_id, doc_emb in doc_embeddings.items():
                scores = processor.score_multi_vector(query_emb, doc_emb)
                doc_scores[doc_id] = scores[0].cpu().item()
            
            # 按分数排序
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 创建相关性列表（支持多个相关文档）
            relevance_list = []
            for doc_id, score in sorted_docs:
                rel = 1.0 if doc_id in relevant_doc_ids else 0.0
                relevance_list.append(rel)
            
            # 计算指标
            ndcg = calculate_ndcg(relevance_list, k=5)
            
            # MRR（第一个相关文档的排名）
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
    
    # 返回平均指标
    results = {
        'ndcg_at_5': sum(all_ndcg_scores) / len(all_ndcg_scores) if all_ndcg_scores else 0.0,
        'mrr': sum(all_mrr_scores) / len(all_mrr_scores) if all_mrr_scores else 0.0,
        'recall_at_5': sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0,
        'num_queries': len(query_to_relevant_docs),
        'num_documents': len(doc_embeddings),
    }
    
    return results


def main():
    print("=" * 60)
    print("ColPali 官方评估（备选方案）")
    print("=" * 60)
    
    # 配置
    MODEL_NAME = "vidore/colqwen2-v1.0"
    TARGET_TOKENS = 64
    USE_CLUSTERING = True
    OUTPUT_DIR = "./results_official_backup"
    
    DATASETS = [
        "vidore/docvqa_test_subsampled",
        "vidore/infovqa_test_subsampled",
        "vidore/arxivqa_test_subsampled",
        "vidore/tabfquad_test_subsampled",
        "vidore/tatdqa_test",
        "vidore/shiftproject_test",
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"模型：{MODEL_NAME}")
    print(f"目标 tokens: {TARGET_TOKENS}")
    print(f"启用聚类：{USE_CLUSTERING}")
    print(f"设备：{device}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载模型
    print("\n[1/2] 加载模型...")
    model = LightColQwen2.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        target_tokens=TARGET_TOKENS,
        use_clustering=USE_CLUSTERING,
    )
    model.eval()
    
    processor = LightColQwen2Processor.from_pretrained(MODEL_NAME)
    print("✓ 模型加载成功")
    
    # 评估所有数据集
    print("\n[2/2] 运行评估...")
    all_results = {}
    
    for dataset_name in DATASETS:
        results = evaluate_with_official_logic(
            model=model,
            processor=processor,
            dataset_name=dataset_name,
            device=device,
        )
        
        all_results[dataset_name] = results
        
        # 保存单个结果
        result_file = os.path.join(
            OUTPUT_DIR,
            f"official_{dataset_name.replace('/', '_')}_tokens{TARGET_TOKENS}.json"
        )
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ {dataset_name}: NDCG@5 = {results['ndcg_at_5']:.4f}")
    
    # 保存汇总
    summary_file = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("汇总结果")
    print("=" * 60)
    print(f"{'数据集':<40} {'NDCG@5':<10} {'MRR':<10} {'Recall@5':<10}")
    print("-" * 60)
    
    for dataset_name, results in all_results.items():
        ndcg = f"{results['ndcg_at_5']:.4f}"
        mrr = f"{results['mrr']:.4f}"
        recall = f"{results['recall_at_5']:.4f}"
        print(f"{dataset_name:<40} {ndcg:<10} {mrr:<10} {recall:<10}")
    
    print("=" * 60)
    print(f"\n✓ 所有评估完成！结果保存在：{os.path.abspath(OUTPUT_DIR)}")
    
    return all_results


if __name__ == "__main__":
    results = main()
    sys.exit(0)
