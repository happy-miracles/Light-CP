"""
Light-ColQwen2 ViDoRe V2 评估脚本
使用官方的 ViDoReEvaluatorBEIR + VisionRetriever

支持多种聚类算法: hierarchical, kmeans, dbscan, gmm_hard, gmm_soft

参考：README_OLD.md 第 219-230 行
"""
import sys
from pathlib import Path
import os
import argparse
import json
from datetime import datetime
from typing import Dict, List, Any

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
os.environ['HF_HUB_CACHE'] = os.path.join(D_DRIVE_CACHE, "hub")

# ========== 修复 K-Means 内存泄漏问题 ==========
os.environ['OMP_NUM_THREADS'] = "3"
# ===================================================

print("=" * 80)
print("Light-ColQwen2 ViDoRe V2 评估")
print("=" * 80)
print(f"Hugging Face 缓存位置：{D_DRIVE_CACHE}")
print(f"  - 模型将下载到：{os.path.join(D_DRIVE_CACHE, 'hub')}")
print(f"  - 数据集将下载到：{os.path.join(D_DRIVE_CACHE, 'datasets')}")
print("=" * 80)
print()

# 添加 colpali-main 到 Python 路径
COLPALI_MAIN_PATH = str(Path(__file__).parent / "colpali-main")
sys.path.insert(0, COLPALI_MAIN_PATH)

import torch
from tqdm import tqdm
from datasets import load_dataset
from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.utils.data_utils import ListDataset
from vidore_benchmark.utils.torch_utils import get_torch_device
from torch.utils.data import DataLoader

# 导入 Light-ColQwen2
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


class LightColQwen2Retriever(BaseVisionRetriever):
    """
    Light-ColQwen2 Retriever
    使用语义聚类将文档从 768 tokens 压缩到 64 tokens
    """
    
    def __init__(
        self,
        model_name: str = "vidore/colqwen2-v1.0",
        pooler_type: str = "hierarchical",
        target_tokens: int = 64,
        batch_size: int = 4,
        device: str = "auto",
        pooler_kwargs: dict = None,
    ):
        super().__init__(use_visual_embedding=True)
        
        print(f"\n加载 Light-ColQwen2 模型：{model_name}")
        print(f"  - 聚类器类型：{pooler_type}")
        print(f"  - 目标 token 数：{target_tokens}")
        print(f"  - 批处理大小：{batch_size}")
        if pooler_kwargs:
            print(f"  - 聚类器参数：{pooler_kwargs}")
        
        self.model_name = model_name
        self.pooler_type = pooler_type
        self.target_tokens = target_tokens
        self.batch_size = batch_size
        self.device = get_torch_device(device)
        
        # 加载模型
        self.model = LightColQwen2.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            pooler_type=pooler_type,
            target_tokens=target_tokens,
            use_clustering=True,
            pooler_kwargs=pooler_kwargs,
        )
        self.model.eval()
        
        # 加载处理器
        self.processor = LightColQwen2Processor.from_pretrained(model_name)
        
        print("✓ 模型加载完成\n")
    
    def process_images(self, images: List[Any], **kwargs):
        return self.processor.process_images(images=images).to(self.device)
    
    def process_queries(self, queries: List[str], **kwargs):
        return self.processor.process_queries(queries=queries).to(self.device)
    
    def encode_images(self, images: List[Any], batch_size: int = None, **kwargs) -> List[torch.Tensor]:
        """编码文档图像（使用 64 tokens 聚类）"""
        if batch_size is None:
            batch_size = self.batch_size
        
        dataloader = DataLoader(
            dataset=ListDataset(images),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_images,
        )
        
        embeddings = []
        for batch in tqdm(dataloader, desc="编码文档", leave=False):
            with torch.no_grad():
                # is_doc=True 触发语义聚类
                batch_emb = self.model(**batch, is_doc=True)
            embeddings.extend(list(torch.unbind(batch_emb.to("cpu"))))
        
        return embeddings
    
    def encode_queries(self, queries: List[str], batch_size: int = None, **kwargs) -> List[torch.Tensor]:
        """编码查询（保持 768 tokens，不聚类）"""
        if batch_size is None:
            batch_size = self.batch_size
        
        dataloader = DataLoader(
            dataset=ListDataset(queries),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_queries,
        )
        
        embeddings = []
        for batch in tqdm(dataloader, desc="编码查询", leave=False):
            with torch.no_grad():
                # is_doc=False 不使用聚类
                batch_emb = self.model(**batch, is_doc=False)
            embeddings.extend(list(torch.unbind(batch_emb.to("cpu"))))
        
        return embeddings
    
    def forward_passages(self, passages, **kwargs) -> list[torch.Tensor]:
        """前向传播文档（用于 ViDoReEvaluatorBEIR）"""
        # 返回 List[torch.Tensor]，每个 tensor 的形状可能不同 (seq_len, dim)
        return self.encode_images(passages, batch_size=self.batch_size)
    
    def forward_queries(self, queries, **kwargs) -> list[torch.Tensor]:
        """前向传播查询（用于 ViDoReEvaluatorBEIR）"""
        # 返回 List[torch.Tensor]，每个 tensor 的形状可能不同 (seq_len, dim)
        return self.encode_queries(queries, batch_size=self.batch_size)
    
    def get_scores(self, query_embeddings: list[torch.Tensor], passage_embeddings: list[torch.Tensor], **kwargs) -> torch.Tensor:
        """计算查询和文档的相似度分数（ColBERT-style late interaction）"""
        # query_embeddings: List[(query_len_i, dim)]
        # passage_embeddings: List[(passage_len_j, dim)]
        
        # 计算所有查询和文档对的分数
        # 返回形状：(num_queries, num_passages)
        num_queries = len(query_embeddings)
        num_passages = len(passage_embeddings)
        
        scores = torch.zeros(num_queries, num_passages, device=self.device, dtype=torch.float32)
        
        for i, query_emb in enumerate(query_embeddings):
            # 将 query_emb 转换为 float32
            query_emb = query_emb.float()
            for j, passage_emb in enumerate(passage_embeddings):
                # query_emb: (query_len, dim), passage_emb: (passage_len, dim)
                # 将 passage_emb 转换为 float32
                passage_emb = passage_emb.float()
                # 计算相似度矩阵
                sim_matrix = torch.einsum("qd,pd->qp", query_emb, passage_emb)
                # MaxSim: 对每个查询 token，找到最相似的文档 token
                max_sim = sim_matrix.max(dim=-1).values
                # 求和得到最终分数
                scores[i, j] = max_sim.sum()
        
        return scores


def load_vidore_v2_dataset(dataset_name: str, split: str = "test"):
    """
    加载 ViDoRe V2 数据集（BEIR 格式）
    
    参考：README_OLD.md 第 221-225 行
    """
    print(f"\n加载数据集：{dataset_name} ({split})...")
    
    ds = {
        "corpus": load_dataset(dataset_name, "corpus", split=split),
        "queries": load_dataset(dataset_name, "queries", split=split),
        "qrels": load_dataset(dataset_name, "qrels", split=split),
    }
    
    print(f"  ✓ Corpus: {len(ds['corpus'])} 个文档")
    print(f"  ✓ Queries: {len(ds['queries'])} 个查询")
    print(f"  ✓ Qrels: {len(ds['qrels'])} 个相关性标注")
    
    return ds


def evaluate_single_dataset(
    dataset_name: str,
    retriever: LightColQwen2Retriever,
    output_dir: Path,
    pooler_type: str = "hierarchical",
):
    """评估单个数据集"""
    print("\n" + "=" * 80)
    print(f"评估数据集：{dataset_name}")
    print(f"聚类器类型：{pooler_type}")
    print("=" * 80)
    
    try:
        # 1. 加载数据集
        print(f"\n[1/3] 加载数据集...")
        ds = load_vidore_v2_dataset(dataset_name, "test")
        
        # 2. 创建 evaluator
        print(f"\n[2/3] 创建 evaluator...")
        vidore_evaluator = ViDoReEvaluatorBEIR(retriever)
        
        # 3. 评估
        print(f"\n[3/3] 运行评估...")
        metrics = vidore_evaluator.evaluate_dataset(
            ds=ds,
            batch_query=retriever.batch_size,
            batch_passage=retriever.batch_size,
        )
        
        # 4. 保存结果 - 创建层级文件夹: pooler_type/dataset_name/
        print(f"\n保存结果...")
        dataset_output_dir = output_dir / pooler_type
        dataset_short_name = dataset_name.split("/")[-1]
        dataset_output_dir = dataset_output_dir / dataset_short_name
        dataset_output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = dataset_output_dir / "result.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 结果保存到：{output_file}")
        
        # 打印关键指标
        print(f"\n关键指标:")
        print(f"  NDCG@1:  {metrics.get('ndcg_at_1', 'N/A')}")
        print(f"  NDCG@5:  {metrics.get('ndcg_at_5', 'N/A')}")
        print(f"  NDCG@10: {metrics.get('ndcg_at_10', 'N/A')}")
        print(f"  Recall@5: {metrics.get('recall_at_5', 'N/A')}")
        print(f"  Recall@10: {metrics.get('recall_at_10', 'N/A')}")
        print(f"  MRR:     {metrics.get('mrr_at_10', 'N/A')}")
        
        return metrics
        
    except Exception as e:
        print(f"\n✗ 评估失败：{e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="评估 Light-ColQwen2 在 ViDoRE V2 上的性能")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="vidore/colqwen2-v1.0",
        help="模型名称或路径"
    )
    parser.add_argument(
        "--pooler_type",
        type=str,
        default="hierarchical",
        choices=["hierarchical", "kmeans", "dbscan", "gmm_hard", "gmm_soft", "gmm_threshold", "gmm_weighted", "gmm_threshold_weighted"],
        help="聚类器类型（默认 hierarchical）"
    )
    parser.add_argument(
        "--target_tokens",
        type=int,
        default=64,
        help="目标 token 数量（默认 64）"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="批处理大小（默认 4）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="计算设备（默认 cuda）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/light_colqwen2_v2",
        help="结果保存目录"
    )
    parser.add_argument(
        "--pooler_kwargs",
        type=str,
        default=None,
        help="聚类器额外参数（JSON 格式，如 '{\"n_init\": 20}'）"
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        default=[
            "vidore/biomedical_lectures_v2",
            "vidore/economics_reports_v2",
            "vidore/esg_reports_human_labeled_v2",
            "vidore/esg_reports_v2",
        ],
        help="要评估的数据集列表（默认所有 V2 数据集）"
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
    
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"聚类器类型：{args.pooler_type}")
    print(f"目标 token 数：{args.target_tokens}")
    print(f"数据集数量：{len(args.datasets)}")
    print()
    
    # 输出目录
    output_dir = Path(args.output_dir)
    
    # 初始化 Retriever（只初始化一次）
    print("\n" + "=" * 80)
    print("初始化 Light-ColQwen2 Retriever")
    print("=" * 80)
    
    retriever = LightColQwen2Retriever(
        model_name=args.model_name,
        pooler_type=args.pooler_type,
        target_tokens=args.target_tokens,
        batch_size=args.batch_size,
        device=args.device,
        pooler_kwargs=pooler_kwargs_dict,
    )
    
    # 评估所有数据集
    all_results = {}
    
    for dataset_name in args.datasets:
        results = evaluate_single_dataset(
            dataset_name=dataset_name,
            retriever=retriever,
            output_dir=output_dir,
            pooler_type=args.pooler_type,
        )
        
        if results:
            dataset_short_name = dataset_name.split("/")[-1]
            all_results[dataset_short_name] = results
            print(f"\n✓ {dataset_short_name} 评估完成！")
        else:
            print(f"\n✗ {dataset_short_name} 评估失败，继续下一个...")
    
    # 保存汇总结果
    if all_results:
        summary_file = output_dir / "summary.json"
        import json
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        print(f"\n✓ 汇总结果保存到：{summary_file}")
        
        # 打印对比表格
        print("\n" + "=" * 80)
        print("结果对比")
        print("=" * 80)
        print(f"{'数据集':<40} | {'NDCG@1':<8} | {'NDCG@5':<8} | {'NDCG@10':<8} | {'MRR':<8}")
        print("-" * 80)
        
        for dataset_name, results in all_results.items():
            ndcg1 = results.get('ndcg_at_1', 0)
            ndcg5 = results.get('ndcg_at_5', 0)
            ndcg10 = results.get('ndcg_at_10', 0)
            mrr = results.get('mrr_at_10', 0)
            
            print(f"{dataset_name:<40} | {ndcg1:<8.4f} | {ndcg5:<8.4f} | {ndcg10:<8.4f} | {mrr:<8.4f}")
        
        print("=" * 80)
    
    print(f"\n评估完成！结束时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()
