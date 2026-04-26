"""
ViDoRE 基准评估脚本（简化版 - 绕过导入问题）

直接使用 transformers 加载模型，避免 colpali_engine 的复杂导入链
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List
import torch
from tqdm import tqdm
from datasets import load_dataset

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

# 先导入 transformers 和 peft，再尝试导入 colpali_engine
from transformers import AutoModel, AutoProcessor
from peft import PeftModel, PeftConfig

# 尝试直接导入 LightColQwen2，如果失败则使用 transformers + PEFT
try:
    # 直接导入，绕过 __init__.py
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "light_colqwen2",
        os.path.join(os.path.dirname(__file__), "colpali_engine", "models", "qwen2", "light_colqwen2", "modeling_light_colqwen2.py")
    )
    light_colqwen2_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(light_colqwen2_module)
    LightColQwen2 = light_colqwen2_module.LightColQwen2
    
    spec_proc = importlib.util.spec_from_file_location(
        "processing_light_colqwen2",
        os.path.join(os.path.dirname(__file__), "colpali_engine", "models", "qwen2", "light_colqwen2", "processing_light_colqwen2.py")
    )
    processing_module = importlib.util.module_from_spec(spec_proc)
    spec_proc.loader.exec_module(processing_module)
    LightColQwen2Processor = processing_module.LightColQwen2Processor
    
    print("✓ 直接导入 LightColQwen2 成功")
except Exception as e:
    print(f"⚠ 直接导入失败：{e}")
    print("将使用 transformers + PEFT 加载模型")
    LightColQwen2 = None
    LightColQwen2Processor = None


def calculate_ndcg(relevance_scores: List[float], k: int = 5) -> float:
    """计算 NDCG@k"""
    if not relevance_scores or k <= 0:
        return 0.0
    
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        dcg += rel / math.log2(i + 2)
    
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_scores[:k]):
        idcg += rel / math.log2(i + 2)
    
    return dcg / idcg if idcg > 0 else 0.0


def calculate_mrr(relevance_scores: List[float]) -> float:
    """计算 MRR"""
    for i, rel in enumerate(relevance_scores):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def calculate_recall(relevance_scores: List[float], k: int = 5) -> float:
    """计算 Recall@k"""
    if not relevance_scores:
        return 0.0
    
    relevant_in_top_k = sum(1 for rel in relevance_scores[:k] if rel > 0)
    total_relevant = sum(1 for rel in relevance_scores if rel > 0)
    
    return relevant_in_top_k / total_relevant if total_relevant > 0 else 0.0


def evaluate_retrieval(
    model,
    processor,
    dataset,
    device: str = "cuda",
    use_light_model: bool = True,
) -> Dict[str, float]:
    """评估检索性能"""
    print("\n开始评估...")
    print("=" * 60)
    
    model.eval()
    
    test_set = dataset['test'] if 'test' in dataset else dataset['train'] if 'train' in dataset else dataset['validation']
    
    print(f"  测试集大小：{len(test_set)}")
    
    if len(test_set) > 0:
        sample = test_set[0]
        print(f"  数据集字段：{list(sample.keys())}")
    
    # 构建文档池
    print("\n构建文档池...")
    doc_id_to_image = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="构建文档池")):
        image = item.get('image')
        if not image:
            continue
        doc_id = hash(str(image))
        doc_id_to_image[doc_id] = image
    
    print(f"\n  文档池大小：{len(doc_id_to_image)}")
    
    # 构建 query 到 ground truth 的映射
    query_to_ground_truth_doc = {}
    
    for idx, item in enumerate(tqdm(test_set, desc="构建映射")):
        image = item.get('image')
        query = item.get('query')
        if not image or not query:
            continue
        doc_id = hash(str(image))
        if query not in query_to_ground_truth_doc:
            query_to_ground_truth_doc[query] = doc_id
    
    print(f"  唯一查询数量：{len(query_to_ground_truth_doc)}")
    
    # 对所有文档编码
    print("\n对所有文档编码...")
    doc_embeddings_dict = {}
    
    for doc_id, image in tqdm(doc_id_to_image.items(), desc="编码文档"):
        try:
            if use_light_model and LightColQwen2Processor is not None:
                batch_images = processor.process_images([image]).to(device)
                with torch.no_grad():
                    doc_emb = model(**batch_images, is_doc=True)
            else:
                # 使用 transformers 的标准方式
                inputs = processor(images=[image], return_tensors="pt").to(device)
                with torch.no_grad():
                    doc_emb = model(**inputs)
            
            doc_embeddings_dict[doc_id] = doc_emb
        except Exception as e:
            print(f"编码文档 {doc_id} 时出错：{e}")
            continue
    
    # 对每个 query 进行评估
    print("\n评估查询...")
    all_ndcg_scores = []
    all_mrr_scores = []
    all_recall_scores = []
    all_scores = []
    
    for query, ground_truth_doc_id in tqdm(query_to_ground_truth_doc.items(), desc="评估查询"):
        try:
            # 编码查询
            if use_light_model and LightColQwen2Processor is not None:
                batch_queries = processor.process_queries([query]).to(device)
                with torch.no_grad():
                    query_emb = model(**batch_queries, is_doc=False)
            else:
                inputs = processor(text=[query], return_tensors="pt").to(device)
                with torch.no_grad():
                    query_emb = model(**inputs)
            
            # 对所有文档计算分数
            doc_scores = {}
            for doc_id, doc_emb in doc_embeddings_dict.items():
                if use_light_model and hasattr(processor, 'score_multi_vector'):
                    scores = processor.score_multi_vector(query_emb, doc_emb)
                else:
                    # 简单的相似度计算
                    scores = torch.nn.functional.cosine_similarity(
                        query_emb.last_hidden_state.mean(dim=1),
                        doc_emb.last_hidden_state.mean(dim=1),
                        dim=-1
                    )
                doc_scores[doc_id] = scores[0].cpu().item()
            
            # 按分数降序排序
            sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
            
            # 创建相关性列表
            relevance_list = []
            for doc_id, score in sorted_docs:
                rel = 1.0 if doc_id == ground_truth_doc_id else 0.0
                relevance_list.append(rel)
                all_scores.append(score)
            
            # 计算指标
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
    parser = argparse.ArgumentParser(description="评估模型在 ViDoRE 上的性能")
    
    parser.add_argument("--model_name", type=str, default="vidore/colqwen2-v1.0", help="模型名称或路径")
    parser.add_argument("--target_tokens", type=int, default=64, help="目标 token 数量")
    parser.add_argument("--dataset_name", type=str, default="vidore/tabfquad_test_subsampled", help="数据集名称")
    parser.add_argument("--output_dir", type=str, default="./results", help="结果保存目录")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="计算设备")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("ViDoRE 基准评估（简化版）")
    print("=" * 60)
    print(f"模型：{args.model_name}")
    print(f"目标 token 数：{args.target_tokens}")
    print(f"数据集：{args.dataset_name}")
    print(f"设备：{args.device}")
    print("=" * 60)
    
    # 加载模型
    print("\n[1/4] 加载模型...")
    print("⚠ 简化版无法正确加载 Light-ColQwen2！")
    print("请使用完整版脚本：python evaluate_vidore_fixed.py")
    return 1
    
    # 加载数据集
    print("\n[2/4] 加载数据集...")
    try:
        dataset = load_dataset(args.dataset_name)
        print("✓ 数据集加载成功")
    except Exception as e:
        print(f"✗ 数据集加载失败：{e}")
        return 1
    
    # 评估
    print("\n[3/4] 运行评估...")
    results = evaluate_retrieval(
        model=model,
        processor=processor,
        dataset=dataset,
        device=args.device,
        use_light_model=use_light_model,
    )
    
    # 保存结果
    print("\n[4/4] 保存结果...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    result_file = output_dir / f"results_{args.dataset_name.replace('/', '_')}_tokens{args.target_tokens}.json"
    
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 结果已保存到：{result_file}")
    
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
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
