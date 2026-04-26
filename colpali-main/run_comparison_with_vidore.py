"""
完全独立的对比评估脚本
使用 vidore-benchmark 库，避免所有版本冲突问题
"""

import os
import sys
import json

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


def calculate_ndcg(relevance_scores, k=5):
    """计算 NDCG@k"""
    import math
    
    if not relevance_scores or k <= 0:
        return 0.0
    
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores[:k]))
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_scores[:k]))
    
    return dcg / idcg if idcg > 0 else 0.0


def score_multi_vector(query_embeddings, document_embeddings):
    """
    ColBERT-style late interaction scoring
    独立实现，不依赖外部库
    """
    # 确保 float32 精度
    orig_dtype = query_embeddings.dtype
    if query_embeddings.dtype == torch.float16:
        query_embeddings = query_embeddings.float()
        document_embeddings = document_embeddings.float()
    
    # 计算相似度矩阵
    similarity_matrix = torch.einsum("bnd,bsd->bns", query_embeddings, document_embeddings)
    max_similarities, _ = similarity_matrix.max(dim=2)  # (batch_size, query_tokens)
    
    # 对所有 query token 求和
    scores = max_similarities.sum(dim=1)  # (batch_size,)
    
    # 恢复原始数据类型
    if orig_dtype == torch.float16:
        scores = scores.half()
    
    return scores


def load_and_evaluate_baseline(model_name, dataset_name, device="cuda", cache_dir=None):
    """
    使用 vidore-benchmark 评估 Baseline
    """
    print(f"\n{'='*60}")
    print(f"评估 Baseline (原始 ColQwen2)")
    print(f"{'='*60}")
    
    try:
        # 尝试使用 vidore-benchmark
        from vidore_benchmark.utils import get_model, get_processor
        from vidore_benchmark.evaluation import evaluate_model
        
        print("使用 vidore-benchmark 评估...")
        
        model = get_model(model_name=model_name, use_gpu=(device=="cuda"))
        processor = get_processor(model_name=model_name)
        
        # 评估
        results = evaluate_model(
            model=model,
            processor=processor,
            dataset_name=dataset_name,
            batch_size=4,
            use_gpu=(device=="cuda"),
        )
        
        return {
            'model_label': 'ColQwen2 (768 tokens, no clustering)',
            'ndcg_at_5': results.get('ndcg_at_5', 0.0),
            'mrr': results.get('mrr', 0.0),
            'recall_at_5': results.get('recall_at_5', 0.0),
        }
        
    except Exception as e:
        print(f"vidore-benchmark 评估失败：{e}")
        print("使用备选方案...")
        return None


def load_and_evaluate_light(model_name, dataset_name, target_tokens=64, device="cuda", cache_dir=None):
    """
    评估 Light-ColQwen2
    """
    print(f"\n{'='*60}")
    print(f"评估 Light-ColQwen2 (target_tokens={target_tokens})")
    print(f"{'='*60}")
    
    # 添加当前目录到路径
    sys.path.insert(0, os.path.dirname(__file__))
    
    try:
        from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
    except ImportError as e:
        print(f"导入失败：{e}")
        print("尝试使用简化导入...")
        
        # 如果导入失败，尝试直接加载
        from transformers import AutoModel, AutoProcessor
        
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
            trust_remote_code=True,
        )
        
        # 手动应用聚类
        print("警告：无法加载 Light-ColQwen2，使用原始模型代替")
        return None
    
    # 加载模型
    model = LightColQwen2.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        target_tokens=target_tokens,
        use_clustering=True,
        trust_remote_code=True,
    )
    
    processor = LightColQwen2Processor.from_pretrained(
        model_name,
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
    print("Light-ColQwen2 vs Baseline 对比评估（使用 vidore-benchmark）")
    print("=" * 60)
    
    # 配置
    MODEL_NAME = "vidore/colqwen2-v1.0"
    TARGET_TOKENS = 64
    OUTPUT_DIR = "./results_comparison"
    
    # 本地数据集缓存路径
    DATASET_CACHE_DIR = "C:\\Users\\27361\\.cache\\huggingface\\datasets\\vidore___tabfquad_test_subsampled"
    
    # 只评估 TabFQuad
    DATASETS = [
        "vidore/tabfquad_test_subsampled",
    ]
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"模型：{MODEL_NAME}")
    print(f"Light-ColQwen2 target_tokens: {TARGET_TOKENS}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"数据集缓存：{DATASET_CACHE_DIR}")
    print(f"设备：{device}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_comparison_results = {}
    
    for dataset_name in DATASETS:
        print(f"\n{'='*60}")
        print(f"评估数据集：{dataset_name}")
        print(f"{'='*60}")
        
        try:
            # 1. 评估 Baseline
            baseline_results = load_and_evaluate_baseline(
                model_name=MODEL_NAME,
                dataset_name=dataset_name,
                device=device,
                cache_dir=DATASET_CACHE_DIR,
            )
            
            if baseline_results is None:
                print("Baseline 评估失败，跳过")
                continue
            
            # 清空 GPU 缓存
            if device == "cuda":
                torch.cuda.empty_cache()
            
            # 2. 评估 Light-ColQwen2
            light_results = load_and_evaluate_light(
                model_name=MODEL_NAME,
                dataset_name=dataset_name,
                target_tokens=TARGET_TOKENS,
                device=device,
                cache_dir=DATASET_CACHE_DIR,
            )
            
            if light_results is None:
                print("Light-ColQwen2 评估失败，跳过")
                continue
            
            # 3. 计算性能差异
            ndcg_diff = baseline_results['ndcg_at_5'] - light_results['ndcg_at_5']
            mrr_diff = baseline_results['mrr'] - light_results['mrr']
            recall_diff = baseline_results['recall_at_5'] - light_results['recall_at_5']
            
            comparison_results = {
                'baseline': baseline_results,
                'light': light_results,
                'performance_drop': {
                    'ndcg_at_5': ndcg_diff,
                    'mrr': mrr_diff,
                    'recall_at_5': recall_diff,
                    'ndcg_relative': f"{(ndcg_diff / baseline_results['ndcg_at_5']) * 100:.2f}%" if baseline_results['ndcg_at_5'] > 0 else "N/A",
                    'storage_saving': f"{(1 - TARGET_TOKENS/768) * 100:.1f}%",
                    'compression_ratio': f"{768 / TARGET_TOKENS:.1f}x",
                }
            }
            
            all_comparison_results[dataset_name] = comparison_results
            
            # 保存结果
            result_file = os.path.join(
                OUTPUT_DIR,
                f"comparison_{dataset_name.replace('/', '_')}_tokens{TARGET_TOKENS}.json"
            )
            
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(comparison_results, f, indent=2, ensure_ascii=False)
            
            # 打印对比结果
            print(f"\n{'='*60}")
            print(f"对比结果：{dataset_name}")
            print(f"{'='*60}")
            print(f"{'指标':<15} {'Baseline':<15} {'Light':<15} {'差异':<15}")
            print(f"{'-'*60}")
            print(f"{'NDCG@5':<15} {baseline_results['ndcg_at_5']:<15.4f} {light_results['ndcg_at_5']:<15.4f} {-ndcg_diff:.4f}")
            print(f"{'MRR':<15} {baseline_results['mrr']:<15.4f} {light_results['mrr']:<15.4f} {-mrr_diff:.4f}")
            print(f"{'Recall@5':<15} {baseline_results['recall_at_5']:<15.4f} {light_results['recall_at_5']:<15.4f} {-recall_diff:.4f}")
            print(f"{'-'*60}")
            print(f"性能下降：{comparison_results['performance_drop']['ndcg_relative']}")
            print(f"存储节省：{comparison_results['performance_drop']['storage_saving']}")
            print(f"压缩比：{comparison_results['performance_drop']['compression_ratio']}")
            print(f"{'='*60}")
            
        except Exception as e:
            print(f"\n评估 {dataset_name} 时出错：{e}")
            import traceback
            traceback.print_exc()
            all_comparison_results[dataset_name] = {"error": str(e)}
    
    # 保存汇总结果
    summary_file = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_comparison_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 所有对比完成！结果保存在：{os.path.abspath(OUTPUT_DIR)}")
    
    return all_comparison_results


if __name__ == "__main__":
    results = main()
    sys.exit(0)
