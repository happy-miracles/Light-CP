"""
使用 ViDoRE Benchmark 官方评估脚本
快速验证 Light-ColQwen2 的正确指标
"""

import os
import sys

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

from vidore_benchmark.evaluation import evaluate_model
from vidore_benchmark.utils import get_model, get_processor

# ========== 配置 ==========
MODEL_NAME = "D:\\huggingface_cache\\hub\\models--vidore--colqwen2-v1.0"
TARGET_TOKENS = 64  # 使用聚类
USE_CLUSTERING = True
OUTPUT_DIR = "./results_official"

# ViDoRE 测试子集
DATASETS = [
    "vidore/docvqa_test_subsampled",
    "vidore/infovqa_test_subsampled",
    "vidore/arxivqa_test_subsampled",
    "vidore/tabfquad_test_subsampled",
    "vidore/tatdqa_test",
    "vidore/shiftproject_test",
]
# ==========================

def run_official_evaluation():
    """运行官方评估"""
    
    print("=" * 60)
    print("ViDoRE Benchmark 官方评估")
    print("=" * 60)
    print(f"模型路径：{MODEL_NAME}")
    print(f"目标 tokens: {TARGET_TOKENS}")
    print(f"启用聚类：{USE_CLUSTERING}")
    print(f"输出目录：{OUTPUT_DIR}")
    print("=" * 60)
    print()
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 存储所有结果
    all_results = {}
    
    for dataset_name in DATASETS:
        print(f"\n{'='*60}")
        print(f"评估数据集：{dataset_name}")
        print(f"{'='*60}")
        
        try:
            # 加载模型
            print("\n[1/3] 加载模型...")
            model = get_model(
                model_name=MODEL_NAME,
                use_gpu=True,
            )
            
            # 如果是 Light-ColQwen2，需要特殊处理
            if USE_CLUSTERING:
                from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
                model = LightColQwen2.from_pretrained(
                    MODEL_NAME,
                    torch_dtype="auto",
                    device_map="auto",
                    target_tokens=TARGET_TOKENS,
                    use_clustering=USE_CLUSTERING,
                )
                processor = LightColQwen2Processor.from_pretrained(MODEL_NAME)
            else:
                processor = get_processor(model_name=MODEL_NAME)
            
            print("✓ 模型加载成功")
            
            # 运行评估
            print("\n[2/3] 运行评估...")
            results = evaluate_model(
                model=model,
                processor=processor,
                dataset_name=dataset_name,
                batch_size=4,
                use_gpu=True,
            )
            
            print("\n[3/3] 保存结果...")
            
            # 保存结果
            result_file = os.path.join(
                OUTPUT_DIR,
                f"official_{dataset_name.replace('/', '_')}_tokens{TARGET_TOKENS}.json"
            )
            
            import json
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"✓ 结果已保存到：{result_file}")
            
            # 打印结果
            print("\n" + "=" * 60)
            print("评估结果")
            print("=" * 60)
            print(f"NDCG@5: {results.get('ndcg_at_5', 'N/A'):.4f}" if isinstance(results.get('ndcg_at_5'), float) else f"NDCG@5: {results.get('ndcg_at_5', 'N/A')}")
            print(f"MRR: {results.get('mrr', 'N/A'):.4f}" if isinstance(results.get('mrr'), float) else f"MRR: {results.get('mrr', 'N/A')}")
            print(f"Recall@5: {results.get('recall_at_5', 'N/A'):.4f}" if isinstance(results.get('recall_at_5'), float) else f"Recall@5: {results.get('recall_at_5', 'N/A')}")
            print("=" * 60)
            
            all_results[dataset_name] = results
            
        except Exception as e:
            print(f"\n✗ 评估失败：{e}")
            import traceback
            traceback.print_exc()
            all_results[dataset_name] = {"error": str(e)}
    
    # 保存汇总结果
    print("\n" + "=" * 60)
    print("保存汇总结果...")
    print("=" * 60)
    
    summary_file = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 汇总结果已保存到：{summary_file}")
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("汇总结果")
    print("=" * 60)
    print(f"{'数据集':<40} {'NDCG@5':<10} {'MRR':<10} {'Recall@5':<10}")
    print("-" * 60)
    
    for dataset_name, results in all_results.items():
        if 'error' in results:
            print(f"{dataset_name:<40} {'ERROR':<10} {'ERROR':<10} {'ERROR':<10}")
        else:
            ndcg = f"{results.get('ndcg_at_5', 'N/A'):.4f}" if isinstance(results.get('ndcg_at_5'), float) else 'N/A'
            mrr = f"{results.get('mrr', 'N/A'):.4f}" if isinstance(results.get('mrr'), float) else 'N/A'
            recall = f"{results.get('recall_at_5', 'N/A'):.4f}" if isinstance(results.get('recall_at_5'), float) else 'N/A'
            print(f"{dataset_name:<40} {ndcg:<10} {mrr:<10} {recall:<10}")
    
    print("=" * 60)
    print("\n✓ 所有评估完成！")
    print(f"\n结果保存在：{os.path.abspath(OUTPUT_DIR)}")
    
    return all_results


if __name__ == "__main__":
    results = run_official_evaluation()
    sys.exit(0)
