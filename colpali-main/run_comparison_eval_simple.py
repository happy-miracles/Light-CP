"""
简化版对比评估脚本
不依赖 colpali_engine 内部模块，避免版本冲突
"""

import os
import sys
import json

# ========== 设置 Hugging Face 缓存 ==========
# 使用 C 盘已下载的数据集
C_DRIVE_DATASETS = "C:\\Users\\27361\\.cache\\huggingface\\datasets"
os.environ['HF_DATASETS_CACHE'] = C_DRIVE_DATASETS

# 模型仍然使用 D 盘缓存
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

import torch
from tqdm import tqdm
from datasets import load_dataset

# 直接从 transformers 导入，不通过 colpali_engine
from transformers import AutoModel, AutoProcessor


def calculate_ndcg(relevance_scores, k=5):
    """计算 NDCG@k"""
    import math
    
    if not relevance_scores or k <= 0:
        return 0.0
    
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance_scores[:k]))
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_scores[:k]))
    
    return dcg / idcg if idcg > 0 else 0.0


def load_colqwen2_model(model_name, device="cuda"):
    """加载原始 ColQwen2"""
    print(f"加载 ColQwen2: {model_name}")
    
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    
    processor = AutoProcessor.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    
    model.eval()
    return model, processor


def load_light_colqwen2_model(model_name, target_tokens=64, device="cuda"):
    """加载 Light-ColQwen2"""
    print(f"加载 Light-ColQwen2: {model_name} (target_tokens={target_tokens})")
    
    # 动态导入，避免版本冲突
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.'))
    
    from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
    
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
    return model, processor


def evaluate_model(model, processor, dataset_name, model_label, device="cuda", cache_dir=None):
    """评估单个模型"""
    print(f"\n{'='*60}")
    print(f"评估模型：{model_label}")
    print(f"{'='*60}")
    
    # 加载数据集（使用本地缓存）
    print(f"加载数据集：{dataset_name}")
    if cache_dir:
        print(f"使用本地缓存：{cache_dir}")
        dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    else:
        dataset = load_dataset(dataset_name)
    
    test_set = dataset['test'] if 'test' in dataset else dataset['train']
    
    print(f"数据集：{dataset_name}")
    print(f"测试集大小：{len(test_set)}")
    
    # 构建查询到相关文档的映射
    query_to_relevant_docs = {}
    all_docs = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="准备数据", leave=False)):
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
    
    for doc_id, image in tqdm(all_docs.items(), desc="编码文档", leave=False):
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
    
    for query, relevant_doc_ids in tqdm(query_to_relevant_docs.items(), desc="评估查询", leave=False):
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
        'model_label': model_label,
        'ndcg_at_5': sum(all_ndcg_scores) / len(all_ndcg_scores) if all_ndcg_scores else 0.0,
        'mrr': sum(all_mrr_scores) / len(all_mrr_scores) if all_mrr_scores else 0.0,
        'recall_at_5': sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0,
        'num_queries': len(query_to_relevant_docs),
        'num_documents': len(doc_embeddings),
    }
    
    return results


def compare_models(model_name, dataset_name, target_tokens=64, device="cuda", cache_dir=None):
    """对比评估两个模型"""
    print(f"\n{'='*60}")
    print(f"对比评估")
    print(f"{'='*60}")
    print(f"模型：{model_name}")
    print(f"数据集：{dataset_name}")
    if cache_dir:
        print(f"数据集缓存：{cache_dir}")
    print(f"Light-ColQwen2 target_tokens: {target_tokens}")
    print(f"设备：{device}")
    print(f"{'='*60}")
    
    all_results = {}
    
    # 1. 评估 Baseline（原始 ColQwen2）
    baseline_model, baseline_processor = load_colqwen2_model(model_name, device)
    
    baseline_results = evaluate_model(
        baseline_model,
        baseline_processor,
        dataset_name,
        model_label="ColQwen2 (768 tokens, no clustering)",
        device=device,
        cache_dir=cache_dir,
    )
    
    all_results['baseline'] = baseline_results
    
    # 清空 GPU 缓存
    if device == "cuda":
        torch.cuda.empty_cache()
    
    # 2. 评估 Light-ColQwen2
    light_model, light_processor = load_light_colqwen2_model(
        model_name,
        target_tokens=target_tokens,
        device=device,
    )
    
    light_results = evaluate_model(
        light_model,
        light_processor,
        dataset_name,
        model_label=f"Light-ColQwen2 ({target_tokens} tokens, with clustering)",
        device=device,
        cache_dir=cache_dir,
    )
    
    all_results['light'] = light_results
    
    # 3. 计算性能差异
    ndcg_diff = baseline_results['ndcg_at_5'] - light_results['ndcg_at_5']
    mrr_diff = baseline_results['mrr'] - light_results['mrr']
    recall_diff = baseline_results['recall_at_5'] - light_results['recall_at_5']
    
    all_results['performance_drop'] = {
        'ndcg_at_5': ndcg_diff,
        'mrr': mrr_diff,
        'recall_at_5': recall_diff,
        'ndcg_relative': f"{(ndcg_diff / baseline_results['ndcg_at_5']) * 100:.2f}%" if baseline_results['ndcg_at_5'] > 0 else "N/A",
        'storage_saving': f"{(1 - target_tokens/768) * 100:.1f}%",
        'compression_ratio': f"{768 / target_tokens:.1f}x",
    }
    
    return all_results


def main():
    print("=" * 60)
    print("Light-ColQwen2 vs Baseline 对比评估（简化版）")
    print("=" * 60)
    
    # 配置
    MODEL_NAME = "vidore/colqwen2-v1.0"
    TARGET_TOKENS = 64
    OUTPUT_DIR = "./results_comparison"
    
    # 本地数据集缓存路径
    DATASET_CACHE_DIR = "C:\\Users\\27361\\.cache\\huggingface\\datasets\\vidore___tabfquad_test_subsampled"
    
    # 只评估 TabFQuad（之前差距最大的）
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
    
    # 评估所有数据集
    all_comparison_results = {}
    
    for dataset_name in DATASETS:
        try:
            comparison_results = compare_models(
                model_name=MODEL_NAME,
                dataset_name=dataset_name,
                target_tokens=TARGET_TOKENS,
                device=device,
                cache_dir=DATASET_CACHE_DIR,
            )
            
            all_comparison_results[dataset_name] = comparison_results
            
            # 保存单个结果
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
            print(f"{'NDCG@5':<15} {comparison_results['baseline']['ndcg_at_5']:<15.4f} {comparison_results['light']['ndcg_at_5']:<15.4f} {-comparison_results['performance_drop']['ndcg_at_5']:.4f}")
            print(f"{'MRR':<15} {comparison_results['baseline']['mrr']:<15.4f} {comparison_results['light']['mrr']:<15.4f} {-comparison_results['performance_drop']['mrr']:.4f}")
            print(f"{'Recall@5':<15} {comparison_results['baseline']['recall_at_5']:<15.4f} {comparison_results['light']['recall_at_5']:<15.4f} {-comparison_results['performance_drop']['recall_at_5']:.4f}")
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
