"""
ViDoRE 基准评估脚本（修正版）

评估 Light-ColQwen2 在 ViDoRE 数据集上的检索性能
使用正确的 NDCG、MRR、Recall 指标计算
支持多个测试子集和基线对比

ViDoRe Benchmark: https://huggingface.co/collections/vidore/vidore-benchmark
"""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from tqdm import tqdm
from datasets import load_dataset
import hashlib  # 添加 hashlib 用于稳定的 hash

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")

# 设置 Hugging Face 超时时间（秒）
os.environ['HF_HUB_TIMEOUT'] = "120"
os.environ['HF_HUB_CONNECT_TIMEOUT'] = "30"
os.environ['HF_HUB_READ_TIMEOUT'] = "120"
# 禁用离线模式，允许重试
os.environ['HF_HUB_OFFLINE'] = "0"
# 设置最大重试次数
os.environ['HF_HUB_MAX_RETRIES'] = "5"

# ========== 修复 K-Means 内存泄漏问题 ==========
# K-Means 在 Windows 上使用 MKL 时，当数据块数少于线程数会产生内存泄漏
# 限制线程数可以避免此问题
os.environ['OMP_NUM_THREADS'] = "2"
# ===================================================
# ===================================================

from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


def calculate_ndcg(relevance_scores: List[float], k: int = 5) -> float:
    """
    计算 NDCG@k (Normalized Discounted Cumulative Gain)
    
    Args:
        relevance_scores: 相关性分数列表（按检索顺序）
        k: 截断位置
    
    Returns:
        NDCG@k 值 (0-1 之间)
    """
    if not relevance_scores or k <= 0:
        return 0.0
    
    # 计算 DCG (Discounted Cumulative Gain)
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        # 使用标准公式：rel / log2(i + 2)
        dcg += rel / math.log2(i + 2)
    
    # 计算 IDCG (Ideal DCG)
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_scores[:k]):
        idcg += rel / math.log2(i + 2)
    
    # NDCG = DCG / IDCG
    return dcg / idcg if idcg > 0 else 0.0


def calculate_mrr(relevance_scores: List[float]) -> float:
    """
    计算 MRR (Mean Reciprocal Rank)
    
    Args:
        relevance_scores: 相关性分数列表（按检索顺序，1 为相关，0 为不相关）
    
    Returns:
        MRR 值 (0-1 之间)
    """
    for i, rel in enumerate(relevance_scores):
        if rel > 0:  # 找到第一个相关文档
            return 1.0 / (i + 1)
    return 0.0


def calculate_recall(relevance_scores: List[float], k: int = 5) -> float:
    """
    计算 Recall@k
    
    Args:
        relevance_scores: 相关性分数列表（按检索顺序）
        k: 截断位置
    
    Returns:
        Recall@k 值 (0-1 之间)
    """
    if not relevance_scores:
        return 0.0
    
    # 前 k 个中相关文档的数量
    relevant_in_top_k = sum(1 for rel in relevance_scores[:k] if rel > 0)
    # 总的相关文档数量
    total_relevant = sum(1 for rel in relevance_scores if rel > 0)
    
    return relevant_in_top_k / total_relevant if total_relevant > 0 else 0.0


def load_vidore_dataset(dataset_name: str = "vidore/arxivqa_test_subsampled"):
    """
    加载 ViDoRE 数据集
    
    Args:
        dataset_name: HuggingFace 数据集名称
    
    Returns:
        数据集对象
    """
    print(f"加载 ViDoRE 数据集：{dataset_name}")
    
    try:
        dataset = load_dataset(dataset_name)
        print(f"✓ 数据集加载成功")
        print(f"  训练集：{len(dataset['train']) if 'train' in dataset else 'N/A'}")
        print(f"  测试集：{len(dataset['test']) if 'test' in dataset else 'N/A'}")
        print(f"  验证集：{len(dataset['validation']) if 'validation' in dataset else 'N/A'}")
        
        # 检查数据集结构
        if 'train' in dataset and len(dataset['train']) > 0:
            sample = dataset['train'][0]
            print(f"  数据集字段：{list(sample.keys())}")
        
        return dataset
    except Exception as e:
        print(f"✗ 数据集加载失败：{e}")
        print("提示：需要登录 Hugging Face 才能访问此数据集")
        print("请运行：huggingface-cli login")
        return None


def evaluate_retrieval(
    model: LightColQwen2,
    processor: LightColQwen2Processor,
    dataset,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    评估检索性能（使用正确的指标计算）
    
    评估流程：
    1. 构建文档池（所有唯一图像）
    2. 对于每个 query，在文档池中检索所有文档
    3. 只有 ground truth 的文档是相关的（relevance=1）
    4. 计算 NDCG@5, MRR, Recall@5
    5. 平均所有查询的指标
    
    Args:
        model: Light-ColQwen2 模型
        processor: 处理器
        dataset: ViDoRE 数据集
        device: 计算设备
    
    Returns:
        评估结果字典
    """
    print("\n开始评估...")
    print("=" * 60)
    
    model.eval()
    
    # 获取测试集
    test_set = dataset['test'] if 'test' in dataset else dataset['train'] if 'train' in dataset else dataset['validation']
    
    print(f"  测试集大小：{len(test_set)}")
    
    # 检查数据集结构
    if len(test_set) > 0:
        sample = test_set[0]
        print(f"  数据集字段：{list(sample.keys())}")
    
    # ========== 正确的评估逻辑 ==========
    # ViDoRE subsampled 数据集：每个样本是 (image, query) 对
    # 评估时：
    # 1. 所有唯一 images 构成文档池
    # 2. 对于每个 query，在文档池中检索
    # 3. 只有 ground truth image 是相关的
    
    # 1. 构建文档池（所有唯一图像）
    print("\n构建文档池...")
    doc_id_to_image = {}
    all_doc_ids = set()
    
    for idx, item in enumerate(tqdm(test_set, desc="构建文档池")):
        image = item.get('image')
        image_filename = item.get('image_filename', f'img_{idx}')
        
        if not image:
            continue
        
        # 使用图像文件名的 MD5 作为文档 ID（更稳定）
        doc_id = hashlib.md5(str(image_filename).encode()).hexdigest()
        doc_id_to_image[doc_id] = image
        all_doc_ids.add(doc_id)
    
    print(f"\n  文档池大小（唯一图像数）：{len(doc_id_to_image)}")
    
    # 2. 构建 query 到 ground truth doc 的映射
    # 注意：每个 query 只有一个相关的 doc（ground truth）
    query_to_ground_truth_doc = {}
    query_to_image_filename = {}  # 调试：记录 query 对应的文件名
    
    for idx, item in enumerate(tqdm(test_set, desc="构建 query-doc 映射")):
        image = item.get('image')
        query = item.get('query')
        image_filename = item.get('image_filename', f'unknown_{idx}')
        
        if not image or not query:
            continue
        
        # 使用相同的 hash 方法
        doc_id = hashlib.md5(str(image_filename).encode()).hexdigest()
        
        # 每个 query 只对应一个 ground truth doc
        # 如果同一个 query 出现多次（罕见），取第一个
        if query not in query_to_ground_truth_doc:
            query_to_ground_truth_doc[query] = doc_id
            query_to_image_filename[query] = image_filename
    
    print(f"  唯一查询数量：{len(query_to_ground_truth_doc)}")
    
    # 调试：检查是否有不同的 query 对应同一个 doc_id
    doc_to_queries = {}
    for query, doc_id in query_to_ground_truth_doc.items():
        if doc_id not in doc_to_queries:
            doc_to_queries[doc_id] = []
        doc_to_queries[doc_id].append(query)
    
    multi_query_docs = [doc_id for doc_id, queries in doc_to_queries.items() if len(queries) > 1]
    if multi_query_docs:
        print(f"  ⚠ 发现 {len(multi_query_docs)} 个图像对应多个 query")
    
    # 调试：验证 doc_id 匹配
    print(f"\n  验证 doc_id 匹配...")
    matched_count = 0
    unmatched_samples = []
    
    for query, ground_truth_doc_id in list(query_to_ground_truth_doc.items())[:5]:  # 只检查前 5 个
        if ground_truth_doc_id in doc_id_to_image:
            matched_count += 1
        else:
            unmatched_samples.append((query, ground_truth_doc_id, query_to_image_filename.get(query, 'N/A')))
    
    print(f"  前 5 个查询中匹配：{matched_count}/{len(list(query_to_ground_truth_doc.items())[:5])}")
    
    if unmatched_samples:
        print(f"  ⚠ 发现 {len(unmatched_samples)} 个未匹配的查询")
        for query, doc_id, filename in unmatched_samples[:3]:
            print(f"    - Query: {query[:30]}..., File: {filename}, DocID: {doc_id}")
    
    # 3. 对所有文档编码
    print("\n对所有文档编码...")
    doc_embeddings_dict = {}
    
    for doc_id, image in tqdm(doc_id_to_image.items(), desc="编码文档"):
        try:
            batch_images = processor.process_images([image]).to(device)
            
            with torch.no_grad():
                doc_emb = model(**batch_images, is_doc=True)
            
            doc_embeddings_dict[doc_id] = doc_emb
        except Exception as e:
            print(f"编码文档 {doc_id} 时出错：{e}")
            continue
    
    # 4. 对每个 query 进行评估
    print("\n评估查询...")
    all_ndcg_scores = []
    all_mrr_scores = []
    all_recall_scores = []
    all_scores = []
    
    # 调试：统计 ground_truth 排名
    ground_truth_ranks = []
    
    for query, ground_truth_doc_id in tqdm(query_to_ground_truth_doc.items(), desc="评估查询"):
        try:
            # 1. 编码查询
            batch_queries = processor.process_queries([query]).to(device)
            
            with torch.no_grad():
                query_emb = model(**batch_queries, is_doc=False)
            
            # 2. 对所有文档计算分数（在整个文档池中检索）
            doc_scores = {}
            for doc_id, doc_emb in doc_embeddings_dict.items():
                scores = processor.score_multi_vector(query_emb, doc_emb)
                doc_scores[doc_id] = scores[0].cpu().item()
            
            # 3. 按分数降序排序文档
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 4. 创建相关性列表
            # 只有 ground truth doc 是相关的（relevance=1），其他都是 0
            relevance_list = []
            ground_truth_rank = None
            for rank, (doc_id, score) in enumerate(sorted_docs, start=1):
                rel = 1.0 if doc_id == ground_truth_doc_id else 0.0
                relevance_list.append(rel)
                all_scores.append(score)
                
                # 记录 ground truth 的排名
                if doc_id == ground_truth_doc_id:
                    ground_truth_rank = rank
            
            ground_truth_ranks.append(ground_truth_rank)
            
            # 5. 计算指标
            ndcg = calculate_ndcg(relevance_list, k=5)
            mrr = calculate_mrr(relevance_list)
            recall = calculate_recall(relevance_list, k=5)
            
            all_ndcg_scores.append(ndcg)
            all_mrr_scores.append(mrr)
            all_recall_scores.append(recall)
            
        except Exception as e:
            print(f"评估查询时出错：{e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 调试：打印 ground truth 排名统计
    print(f"\n  Ground Truth 排名统计:")
    valid_ranks = [r for r in ground_truth_ranks if r is not None]
    if valid_ranks:
        print(f"    平均排名：{sum(valid_ranks)/len(valid_ranks):.2f}")
        print(f"    中位数排名：{sorted(valid_ranks)[len(valid_ranks)//2]}")
        print(f"    Top-1 命中数：{sum(1 for r in valid_ranks if r == 1)}")
        print(f"    Top-5 命中数：{sum(1 for r in valid_ranks if r <= 5)}")
        print(f"    Top-10 命中数：{sum(1 for r in valid_ranks if r <= 10)}")
    
    # 计算平均指标
    results = {
        'ndcg_at_5': sum(all_ndcg_scores) / len(all_ndcg_scores) if all_ndcg_scores else 0.0,
        'mrr': sum(all_mrr_scores) / len(all_mrr_scores) if all_mrr_scores else 0.0,
        'recall_at_5': sum(all_recall_scores) / len(all_recall_scores) if all_recall_scores else 0.0,
        'num_documents': len(doc_embeddings_dict),
        'num_queries': len(query_to_ground_truth_doc),
        'avg_score': sum(all_scores) / len(all_scores) if all_scores else 0.0,
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="评估 Light-ColQwen2 在 ViDoRE 上的性能")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="vidore/colqwen2-v1.0",
        help="模型名称或路径"
    )
    parser.add_argument(
        "--target_tokens",
        type=int,
        default=64,
        help="目标 token 数量（默认 64）"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="vidore/arxivqa_test_subsampled",
        help="数据集名称"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="结果保存目录"
    )
    parser.add_argument(
        "--use_clustering",
        action="store_true",
        help="是否启用语义聚类"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="计算设备"
    )
    parser.add_argument(
        "--pooler_type",
        type=str,
        default="hierarchical",
        choices=["hierarchical", "kmeans", "dbscan", "gmm_hard", "gmm_soft", "gmm_threshold", "gmm_weighted", "gmm_threshold_weighted"],
        help="聚类器类型（默认 hierarchical）"
    )
    parser.add_argument(
        "--pooler_kwargs",
        type=str,
        default=None,
        help="聚类器额外参数（JSON 格式，如 '{\"n_init\": 20}'）"
    )
    
    args = parser.parse_args()
    
    # 解析 pooler_kwargs (JSON 格式)
    pooler_kwargs_dict = None
    if args.pooler_kwargs:
        try:
            pooler_kwargs_dict = json.loads(args.pooler_kwargs)
        except json.JSONDecodeError as e:
            print(f"⚠ pooler_kwargs 解析失败: {e}")
            print(f"  原始值: {args.pooler_kwargs}")
    
    print("=" * 60)
    print("ViDoRE 基准评估（修正版）")
    print("=" * 60)
    print(f"📂 Hugging Face 缓存位置：{D_DRIVE_CACHE}")
    print(f"   - 模型将下载到：{os.path.join(D_DRIVE_CACHE, 'hub')}")
    print(f"   - 数据集将下载到：{os.path.join(D_DRIVE_CACHE, 'datasets')}")
    print()
    print(f"模型：{args.model_name}")
    print(f"目标 token 数：{args.target_tokens}")
    print(f"聚类器类型：{args.pooler_type}")
    print(f"数据集：{args.dataset_name}")
    print(f"启用聚类：{args.use_clustering}")
    print(f"设备：{args.device}")
    if args.pooler_kwargs:
        print(f"聚类器参数：{args.pooler_kwargs}")
    print("=" * 60)
    
    # 1. 加载模型
    print("\n[1/4] 加载模型...")
    try:
        model = LightColQwen2.from_pretrained(
            args.model_name,
            torch_dtype=torch.float16 if args.device == "cuda" else torch.float32,
            device_map=args.device,
            pooler_type=args.pooler_type,
            target_tokens=args.target_tokens,
            use_clustering=args.use_clustering,
            pooler_kwargs=pooler_kwargs_dict,
        )
        model.eval()
        
        # 尝试加载 processor，如果失败则使用默认配置
        try:
            processor = LightColQwen2Processor.from_pretrained(args.model_name)
            print("✓ Processor 加载成功")
        except Exception as processor_error:
            print(f"⚠ Processor 加载失败：{processor_error}")
            print("尝试使用备用方法加载...")
            # 重试一次（有时网络问题会导致临时失败）
            import time
            time.sleep(2)
            try:
                processor = LightColQwen2Processor.from_pretrained(
                    args.model_name,
                    trust_remote_code=True
                )
                print("✓ Processor 加载成功（重试后）")
            except Exception as e2:
                print(f"✗ Processor 加载失败：{e2}")
                print("提示：这可能是网络问题。请检查网络连接或手动下载缺失的文件。")
                return 1
        
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败：{e}")
        return 1
    
    # 2. 加载数据集
    print("\n[2/4] 加载 ViDoRE 数据集...")
    dataset = load_vidore_dataset(args.dataset_name)
    
    if dataset is None:
        print("⚠ 跳过评估（数据集不可用）")
        return 1
    
    # 3. 评估
    print("\n[3/4] 运行评估...")
    results = evaluate_retrieval(
        model=model,
        processor=processor,
        dataset=dataset,
        device=args.device,
    )
    
    # 4. 保存结果
    print("\n[4/4] 保存结果...")
    
    # 创建层级文件夹结构: pooler_type/dataset_name/
    output_dir = Path(args.output_dir) / args.pooler_type
    dataset_short_name = args.dataset_name.replace("vidore/", "").replace("/", "_")
    output_dir = output_dir / dataset_short_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result_file = output_dir / f"tokens{args.target_tokens}.json"
    
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 结果已保存到：{result_file.resolve()}")
    
    # 打印结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"NDCG@5: {results['ndcg_at_5']:.4f}")
    print(f"MRR: {results['mrr']:.4f}")
    print(f"Recall@5: {results['recall_at_5']:.4f}")
    print(f"文档数量：{results['num_documents']}")
    print(f"查询数量：{results['num_queries']}")
    print(f"平均分数：{results['avg_score']:.3f}")
    print("=" * 60)
    
    # 与 baseline 对比
    print("\n📊 性能对比（预估）:")
    baseline_ndcg = 89.3 / 100  # ColQwen2 原始分数
    relative_performance = (results['ndcg_at_5'] / baseline_ndcg) * 100
    
    print(f"原始 ColQwen2: {baseline_ndcg:.4f} (100%)")
    print(f"Light-ColQwen2 ({args.target_tokens} tokens): {results['ndcg_at_5']:.4f} ({relative_performance:.1f}%)")
    print(f"性能下降：{(100 - relative_performance):.1f}%")
    print(f"存储减少：{(1 - args.target_tokens/768) * 100:.1f}%")
    
    print("\n✓ 评估完成！")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
