# ColQwen2 与 Light-ColQwen2 ViDoRe V1/V2 测试方法总结

**版本**: 2.0  
**日期**: 2026-04-21  
**状态**: ✅ 文档化

---

## 目录

1. [测试环境配置](#1-测试环境配置)
2. [数据集概述](#2-数据集概述)
3. [模型架构与参数设置](#3-模型架构与参数设置)
4. [ViDoRe V1 测试方法](#4-vidore-v1-测试方法)
5. [ViDoRe V2 测试方法](#5-vidore-v2-测试方法)
6. [数据预处理流程](#6-数据预处理流程)
7. [评估指标与计算方式](#7-评估指标与计算方式)
8. [测试执行步骤](#8-测试执行步骤)
9. [结果记录方法](#9-结果记录方法)
10. [异常处理策略](#10-异常处理策略)
11. [常见问题与解决方案](#11-常见问题与解决方案)
12. [可复现性检查清单](#12-可复现性检查清单)

---

## 1. 测试环境配置

### 1.1 硬件规格

| 组件 | 要求 | 备注 |
|------|------|------|
| **GPU** | NVIDIA RTX 3090/4090（推荐） | 显存 ≥ 24GB |
| **RAM** | 32GB（推荐） | 用于加载大型数据集 |
| **存储** | ≥ 100GB SSD（推荐） | 模型权重 + 数据集缓存 |
| **CUDA** | ≥ 11.8 | 用于 GPU 加速 |

### 1.2 软件版本

| 软件 | 版本 | 安装方式 |
|------|------|----------|
| **Python** | 3.10+ | Conda 环境 |
| **Conda 环境** | `Light-CP` | 专用虚拟环境 |
| **PyTorch** | 2.x | 带 CUDA 支持 |
| **transformers** | ≥ 4.40.0 | Hugging Face |
| **datasets** | ≥ 2.19.0 | Hugging Face |
| **vidore-benchmark** | ≥ 5.0.0 | `pip install vidore-benchmark` |
| **colpali-engine** | 本地版本（`colpali-main`） | 本地路径导入 |

### 1.3 关键依赖库安装

```bash
# 激活 Conda 环境
conda activate Light-CP

# 安装 vidore-benchmark
pip install vidore-benchmark

# 安装 colpali-engine 依赖
pip install "vidore-benchmark[colpali-engine]"

# 注意：不要直接安装 colpali-engine，避免循环依赖冲突
```

### 1.4 Hugging Face 缓存配置

```bash
# Windows PowerShell 设置（推荐 D 盘）
$env:HF_HOME = "D:\huggingface_cache"
$env:HF_DATASETS_CACHE = "D:\huggingface_cache\datasets"
$env:TRANSFORMERS_CACHE = "D:\huggingface_cache\transformers"
$env:HF_HUB_CACHE = "D:\huggingface_cache\hub"
```

**注意事项**：
- `TRANSFORMERS_CACHE` 在 Transformers v5 中已被弃用，使用 `HF_HOME` 代替
- 确保 D 盘有足够空间（模型 + 数据集约 50-100GB）

---

## 2. 数据集概述

### 2.1 ViDoRe V1（QA 格式）

| 属性 | 值 |
|------|-----|
| **数据格式** | QA（Question-Answering） |
| **去重查询** | ✅ 是 |
| **Collection** | `vidore/vidore-benchmark-667173f98e70a1c0fa4db00d` |
| **子集** | ~8 个数据集（包括 arxivqa, docvqa, infovqa 等） |
| **数据结构** | `{image, query, image_filename}` |

**示例数据集**：
- `vidore/arxivqa_test_subsampled`
- `vidore/docvqa_test_subsampled`
- `vidore/infovqa_test_subsampled`
- `vidore/tabfquad_test_subsampled`

### 2.2 ViDoRe V2（BEIR 格式）

| 属性 | 值 |
|------|-----|
| **数据格式** | BEIR（corpus/queries/qrels 分离） |
| **去重查询** | ❌ 否 |
| **Collection** | `vidore/vidore-benchmark-v2-67ae03e3924e85b36e7f53b0` |
| **子集** | 4 个数据集 |
| **数据结构** | `{corpus: {image}, queries: {query}, qrels: {query_id, corpus_id, score}}` |

**四个子集**：
| 数据集 | 描述 | 文档数 | 查询数 |
|--------|------|--------|--------|
| `vidore/biomedical_lectures_v2` | 生物医学讲座 | ~1016 | ~640 |
| `vidore/economics_reports_v2` | 经济学报告 | ~500 | ~100 |
| `vidore/esg_reports_human_labeled_v2` | ESG 报告（人工标注） | ~500 | ~100 |
| `vidore/esg_reports_v2` | ESG 报告 | ~1500 | ~200 |

### 2.3 V1 与 V2 的区别

| 特性 | ViDoRe V1 | ViDoRe V2 |
|------|-----------|-----------|
| **格式** | QA | BEIR |
| **查询去重** | ✅ 是 | ❌ 否 |
| **数据结构** | 单一数据集 | 三个子数据集（corpus/queries/qrels） |
| **难度** | 基础 | 更难/多语言 |
| **评估方式** | 自定义评估循环 | `ViDoReEvaluatorBEIR` |

---

## 3. 模型架构与参数设置

### 3.1 ColQwen2

| 参数 | 值 | 说明 |
|------|-----|------|
| **基础模型** | Qwen2-VL | 视觉语言模型 |
| **Token 数** | 768 tokens/page | 完整文档嵌入 |
| **聚类** | ❌ 不启用 | `use_clustering=False` |
| **存储/页** | ~192 KB | 768 tokens × 256 bytes |
| **模型 ID** | `vidore/colqwen2-v1.0` | Hugging Face 模型库 |

### 3.2 Light-ColQwen2

| 参数 | 值 | 说明 |
|------|-----|------|
| **基础模型** | Qwen2-VL | 与 ColQwen2 相同 |
| **Token 数** | 64 tokens/page | 语义聚类压缩 |
| **聚类** | ✅ 启用 | `use_clustering=True` |
| **压缩率** | 91.7% | 768 → 64 tokens |
| **存储/页** | ~16 KB | 64 tokens × 256 bytes |
| **聚类位置** | Post-Projector | 投影层之后应用 |
| **模型 ID** | `vidore/colqwen2-v1.0` | 与 ColQwen2 相同 |

**支持的聚类算法**：

| 聚类算法 | 类型标识 | 默认参数 | 特点 |
|---------|---------|---------|------|
| 层次聚类 | `hierarchical` | Ward方法 | 基准方案（默认） |
| K-Means | `kmeans` | n_clusters=64, n_init=10 | 快速高效 |
| DBSCAN | `dbscan` | eps=0.3, min_samples=5 | 密度聚类，自动发现簇数 |
| GMM 硬分配 | `gmm_hard` | covariance_type=full, n_init=3 | 概率模型，硬分配 |
| GMM 软分配 | `gmm_soft` | covariance_type=full, soft_temperature=0.2 | 概率模型，余弦相似度软加权 |

### 3.3 关键参数配置

```python
# ColQwen2 参数
model = ColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    use_clustering=False,
)

# Light-ColQwen2 - 层次聚类（默认）
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="hierarchical",
    target_tokens=64,
    use_clustering=True,
)

# Light-ColQwen2 - K-Means 聚类
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="kmeans",
    target_tokens=64,
    use_clustering=True,
)

# Light-ColQwen2 - GMM 软分配聚类
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="gmm_soft",
    target_tokens=64,
    use_clustering=True,
    pooler_kwargs={"soft_temperature": 0.3},
)
```

### 3.4 模型加载注意事项

1. **`torch_dtype` 参数**：
   - 在较新版本中已弃用，应使用 `dtype` 代替
   - 当前仍可使用，但会显示警告

2. **Image Processor**：
   - `Qwen2VLImageProcessor` 默认加载为 fast 版本
   - 可能产生略微不同的输出
   - 如需使用慢速版本，设置 `use_fast=False`

3. **`is_doc` 参数**（仅 Light-ColQwen2）：
   - `is_doc=True`: 触发语义聚类（文档编码）
   - `is_doc=False`: 不聚类（查询编码，保持 768 tokens）

---

## 4. ViDoRe V1 测试方法

### 4.1 ColQwen2 测试（使用官方 CLI）

#### 方法 A：CLI 命令

```bash
# 评估单个数据集
vidore-benchmark evaluate-retriever \
    --model-class colqwen2 \
    --model-name vidore/colqwen2-v1.0 \
    --dataset-name vidore/arxivqa_test_subsampled \
    --dataset-format qa \
    --split test

# 评估整个 collection
vidore-benchmark evaluate-retriever \
    --model-class colqwen2 \
    --model-name vidore/colqwen2-v1.0 \
    --collection-name vidore/vidore-benchmark-667173f98e70a1c0fa4db00d \
    --dataset-format qa \
    --split test
```

#### 方法 B：自定义 Python 脚本

**文件**: `d:\Light-ColPali\colpali-main\evaluate_vidore_fixed.py`

**关键流程**：
1. 加载模型和处理器
2. 加载 ViDoRe V1 数据集（QA 格式）
3. 构建文档池（所有唯一图像）
4. 对每个查询进行检索
5. 计算评估指标（NDCG, MRR, Recall）
6. 保存结果为 JSON

### 4.2 Light-ColQwen2 测试（使用 Python API）

**文件**: `d:\Light-ColPali\colpali-main\evaluate_vidore_fixed.py`

**命令行参数**：
```bash
python evaluate_vidore_fixed.py \
    --model_name vidore/colqwen2-v1.0 \
    --target_tokens 64 \
    --dataset_name vidore/arxivqa_test_subsampled \
    --output_dir ./results \
    --use_clustering \
    --device cuda
```

**关键区别**：
- 使用 `LightColQwen2` 而非 `ColQwen2`
- 启用 `use_clustering=True`
- 设置 `target_tokens=64`

---

## 5. ViDoRe V2 测试方法

### 5.1 ColQwen2 测试（使用官方 CLI）

```bash
# 评估单个数据集
vidore-benchmark evaluate-retriever \
    --model-class colqwen2 \
    --model-name vidore/colqwen2-v1.0 \
    --dataset-name vidore/biomedical_lectures_v2 \
    --dataset-format beir \
    --split test

# 评估整个 collection
vidore-benchmark evaluate-retriever \
    --model-class colqwen2 \
    --model-name vidore/colqwen2-v1.0 \
    --collection-name vidore/vidore-benchmark-v2-67ae03e3924e85b36e7f53b0 \
    --dataset-format beir \
    --split test
```

### 5.2 Light-ColQwen2 测试（使用 Python API + ViDoReEvaluatorBEIR）

**文件**: `d:\Light-ColPali\evaluate_light_colqwen2_v2.py`  
**运行脚本**: `d:\Light-ColPali\run_light_colqwen2_v2.bat`

#### 技术架构

```
┌─────────────────────────────────────────────────────────┐
│  LightColQwen2Retriever (继承 BaseVisionRetriever)      │
├─────────────────────────────────────────────────────────┤
│  encode_images(): 使用 is_doc=True 触发聚类              │
│  encode_queries(): 使用 is_doc=False 不聚类             │
│  forward_passages(): 返回 List[torch.Tensor]            │
│  forward_queries(): 返回 List[torch.Tensor]             │
│  get_scores(): ColBERT-style MaxSim 计算                │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  ViDoReEvaluatorBEIR                                    │
├─────────────────────────────────────────────────────────┤
│  evaluate_dataset(ds, batch_query, batch_passage)       │
│  计算：NDCG@1/5/10, Recall@5/10, MRR@10                 │
└─────────────────────────────────────────────────────────┘
```

#### 关键类实现

```python
class LightColQwen2Retriever(BaseVisionRetriever):
    def __init__(self, model_name="vidore/colqwen2-v1.0", target_tokens=64):
        # 加载模型（启用聚类）
        self.model = LightColQwen2.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            target_tokens=target_tokens,
            use_clustering=True,
        )
        self.processor = LightColQwen2Processor.from_pretrained(model_name)
    
    def encode_images(self, images, batch_size=4):
        # 文档编码（使用 64 tokens 聚类）
        for batch in dataloader:
            batch_emb = self.model(**batch, is_doc=True)
        return embeddings
    
    def encode_queries(self, queries, batch_size=4):
        # 查询编码（保持 768 tokens）
        for batch in dataloader:
            batch_emb = self.model(**batch, is_doc=False)
        return embeddings
    
    def forward_passages(self, passages, **kwargs):
        # 返回 List[torch.Tensor]（每个 tensor 形状可能不同）
        return self.encode_images(passages)
    
    def forward_queries(self, queries, **kwargs):
        # 返回 List[torch.Tensor]
        return self.encode_queries(queries)
    
    def get_scores(self, query_embeddings, passage_embeddings, **kwargs):
        # ColBERT-style MaxSim
        for query_emb in query_embeddings:
            for passage_emb in passage_embeddings:
                sim_matrix = torch.einsum("qd,pd->qp", query_emb.float(), passage_emb.float())
                max_sim = sim_matrix.max(dim=-1).values
                scores[i, j] = max_sim.sum()
        return scores
```

#### 数据集加载（BEIR 格式）

```python
def load_vidore_v2_dataset(dataset_name, split="test"):
    ds = {
        "corpus": load_dataset(dataset_name, "corpus", split=split),
        "queries": load_dataset(dataset_name, "queries", split=split),
        "qrels": load_dataset(dataset_name, "qrels", split=split),
    }
    return ds
```

#### 评估流程

```python
retriever = LightColQwen2Retriever(
    model_name="vidore/colqwen2-v1.0",
    target_tokens=64,
    batch_size=4,
)

vidore_evaluator = ViDoReEvaluatorBEIR(retriever)
metrics = vidore_evaluator.evaluate_dataset(
    ds=ds,
    batch_query=4,
    batch_passage=4,
)
```

---

## 6. 数据预处理流程

### 6.1 ViDoRe V1（QA 格式）

1. **加载数据集**：
   ```python
   dataset = load_dataset("vidore/arxivqa_test_subsampled")
   test_set = dataset['test']
   ```

2. **构建文档池**：
   ```python
   doc_id_to_image = {}
   for item in test_set:
       image = item['image']
       image_filename = item['image_filename']
       doc_id = hashlib.md5(image_filename.encode()).hexdigest()
       doc_id_to_image[doc_id] = image
   ```

3. **构建查询-文档映射**：
   ```python
   query_to_ground_truth_doc = {}
   for item in test_set:
       query = item['query']
       doc_id = hashlib.md5(item['image_filename'].encode()).hexdigest()
       if query not in query_to_ground_truth_doc:
           query_to_ground_truth_doc[query] = doc_id
   ```

### 6.2 ViDoRe V2（BEIR 格式）

1. **加载三个子数据集**：
   ```python
   ds = {
       "corpus": load_dataset(dataset_name, "corpus", split="test"),
       "queries": load_dataset(dataset_name, "queries", split="test"),
       "qrels": load_dataset(dataset_name, "qrels", split="test"),
   }
   ```

2. **数据结构说明**：
   - `corpus`: 包含所有文档图像
   - `queries`: 包含所有查询文本
   - `qrels`: 包含相关性标注（query_id, corpus_id, score）

### 6.3 图像预处理

```python
# 使用处理器处理图像
batch_images = processor.process_images([image]).to(device)

# 图像转换为张量
# 包含：
# - 调整大小
# - 归一化
# - 添加特殊 token
```

### 6.4 文本预处理

```python
# 使用处理器处理查询
batch_queries = processor.process_queries([query]).to(device)

# 文本转换为 token IDs
# 包含：
# - Tokenization
# - 添加特殊 token
# - 注意力掩码
```

---

## 7. 评估指标与计算方式

### 7.1 主要指标

| 指标 | 说明 | 取值范围 | 最佳值 |
|------|------|----------|--------|
| **NDCG@k** | 归一化折损累计增益 | [0, 1] | 1.0 |
| **MRR** | 平均倒数排名 | [0, 1] | 1.0 |
| **Recall@k** | 召回率 | [0, 1] | 1.0 |

### 7.2 NDCG@k 计算

**公式**：
```
NDCG@k = DCG@k / IDCG@k

DCG@k = Σ (rel_i / log2(i + 2))  for i = 0 to k-1
IDCG@k = DCG@k（按最佳顺序排列）
```

**代码实现**：
```python
def calculate_ndcg(relevance_scores: List[float], k: int = 5) -> float:
    if not relevance_scores or k <= 0:
        return 0.0
    
    # 计算 DCG
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        dcg += rel / math.log2(i + 2)
    
    # 计算 IDCG
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_scores[:k]):
        idcg += rel / math.log2(i + 2)
    
    return dcg / idcg if idcg > 0 else 0.0
```

### 7.3 MRR 计算

**公式**：
```
MRR = 1 / rank_of_first_relevant_document
```

**代码实现**：
```python
def calculate_mrr(relevance_scores: List[float]) -> float:
    for i, rel in enumerate(relevance_scores):
        if rel > 0:  # 找到第一个相关文档
            return 1.0 / (i + 1)
    return 0.0
```

### 7.4 Recall@k 计算

**公式**：
```
Recall@k = (relevant_docs_in_top_k) / (total_relevant_docs)
```

**代码实现**：
```python
def calculate_recall(relevance_scores: List[float], k: int = 5) -> float:
    if not relevance_scores:
        return 0.0
    
    relevant_in_top_k = sum(1 for rel in relevance_scores[:k] if rel > 0)
    total_relevant = sum(1 for rel in relevance_scores if rel > 0)
    
    return relevant_in_top_k / total_relevant if total_relevant > 0 else 0.0
```

### 7.5 ViDoRe V2 的指标（由 ViDoReEvaluatorBEIR 计算）

| 指标名称 | JSON 键名 | 说明 |
|----------|----------|------|
| NDCG@1 | `ndcg_at_1` | Top-1 准确度 |
| NDCG@5 | `ndcg_at_5` | 主要对比指标 |
| NDCG@10 | `ndcg_at_10` | Top-10 质量 |
| Recall@5 | `recall_at_5` | 前 5 个中的相关文档比例 |
| Recall@10 | `recall_at_10` | 前 10 个中的相关文档比例 |
| MRR@10 | `mrr_at_10` | 前 10 个的平均倒数排名 |

---

## 8. 测试执行步骤

### 8.1 环境准备

```bash
# 1. 激活 Conda 环境
conda activate Light-CP

# 2. 切换到工作目录
cd d:\Light-ColPali

# 3. 验证导入
python -c "from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR; print('✓ OK')"
python -c "import sys; sys.path.insert(0, 'colpali-main'); from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2; print('✓ OK')"
```

### 8.2 运行测试

#### ViDoRe V1 测试

```bash
# ColQwen2（不使用聚类）
cd d:\Light-ColPali\colpali-main
python evaluate_vidore_fixed.py --model_name vidore/colqwen2-v1.0 --target_tokens 768 --dataset_name vidore/arxivqa_test_subsampled --output_dir ./results

# Light-ColQwen2 - 层次聚类
python evaluate_vidore_fixed.py --dataset_name vidore/arxivqa_test_subsampled --pooler_type hierarchical --target_tokens 64 --use_clustering

# Light-ColQwen2 - K-Means 聚类
python evaluate_vidore_fixed.py --dataset_name vidore/arxivqa_test_subsampled --pooler_type kmeans --target_tokens 64 --use_clustering

# Light-ColQwen2 - DBSCAN 聚类
python evaluate_vidore_fixed.py --dataset_name vidore/arxivqa_test_subsampled --pooler_type dbscan --target_tokens 64 --use_clustering

# Light-ColQwen2 - GMM 硬分配
python evaluate_vidore_fixed.py --dataset_name vidore/arxivqa_test_subsampled --pooler_type gmm_hard --target_tokens 64 --use_clustering

# Light-ColQwen2 - GMM 软分配
python evaluate_vidore_fixed.py --dataset_name vidore/arxivqa_test_subsampled --pooler_type gmm_soft --target_tokens 64 --use_clustering
```

**批处理脚本**（位于 `colpali-main/` 目录）：
- `batch_test_hierarchical_v1.bat` - 层次聚类
- `batch_test_kmeans_v1.bat` - K-Means
- `batch_test_dbscan_v1.bat` - DBSCAN
- `batch_test_gmm_hard_v1.bat` - GMM 硬分配
- `batch_test_gmm_soft_v1.bat` - GMM 软分配

#### ViDoRe V2 测试

```bash
# ColQwen2（使用 CLI）
vidore-benchmark evaluate-retriever --model-class colqwen2 --model-name vidore/colqwen2-v1.0 --dataset-name vidore/biomedical_lectures_v2 --dataset-format beir --split test

# Light-ColQwen2 - 层次聚类
python evaluate_light_colqwen2_v2.py --pooler_type hierarchical --target_tokens 64

# Light-ColQwen2 - K-Means 聚类
python evaluate_light_colqwen2_v2.py --pooler_type kmeans --target_tokens 64

# Light-ColQwen2 - GMM 软分配
python evaluate_light_colqwen2_v2.py --pooler_type gmm_soft --target_tokens 64
```

**批处理脚本**（位于项目根目录）：
- `batch_test_hierarchical_v2.bat`
- `batch_test_kmeans_v2.bat`
- `batch_test_dbscan_v2.bat`
- `batch_test_gmm_hard_v2.bat`
- `batch_test_gmm_soft_v2.bat`

### 8.3 监控 GPU 使用

```bash
# 在另一个终端运行
nvidia-smi -l 1
```

---

## 9. 结果记录方法

### 9.1 输出文件格式

**ViDoRe V1 结果**（`results_{dataset}_tokens{N}.json`）：
```json
{
  "ndcg_at_5": 0.6350,
  "mrr": 0.6890,
  "recall_at_5": 0.8700,
  "num_documents": 1016,
  "num_queries": 640,
  "avg_score": 42.5
}
```

**ViDoRe V2 结果**（`{dataset_name}.json`）：
```json
{
  "ndcg_at_1": 0.6200,
  "ndcg_at_5": 0.6350,
  "ndcg_at_10": 0.6580,
  "recall_at_5": 0.8700,
  "recall_at_10": 0.9200,
  "mrr_at_10": 0.6890
}
```

**汇总结果**（`summary.json`）：
```json
{
  "biomedical_lectures_v2": { ... },
  "economics_reports_v2": { ... },
  "esg_reports_human_labeled_v2": { ... },
  "esg_reports_v2": { ... }
}
```

### 9.2 输出目录结构

```
d:\Light-ColPali\
├── results/
│   ├── colqwen2_v1/
│   │   ├── results_vidore_arxivqa_test_subsampled_tokens768.json
│   │   └── ...
│   ├── colqwen2_v2/
│   │   ├── biomedical_lectures_v2.json
│   │   ├── economics_reports_v2.json
│   │   ├── esg_reports_human_labeled_v2.json
│   │   ├── esg_reports_v2.json
│   │   └── summary.json
│   ├── light_colqwen2_v1/
│   │   ├── hierarchical/
│   │   │   ├── results_vidore_arxivqa_test_subsampled_tokens64.json
│   │   │   └── ...
│   │   ├── kmeans/
│   │   │   └── ...
│   │   ├── dbscan/
│   │   │   └── ...
│   │   ├── gmm_hard/
│   │   │   └── ...
│   │   └── gmm_soft/
│   │       └── ...
│   └── light_colqwen2_v2/
│       ├── hierarchical/
│       │   ├── biomedical_lectures_v2.json
│       │   └── ...
│       ├── kmeans/
│       │   └── ...
│       ├── dbscan/
│       │   └── ...
│       ├── gmm_hard/
│       │   └── ...
│       └── gmm_soft/
│           └── ...
```

### 9.3 结果对比表格

| 模型 | 聚类算法 | 数据集 | NDCG@5 | MRR | Recall@5 | 存储/页 |
|------|---------|--------|--------|-----|----------|---------|
| ColQwen2 | - | biomedical_lectures_v2 | 0.6400 | 0.6950 | 0.8800 | 192 KB |
| Light-ColQwen2 | hierarchical | biomedical_lectures_v2 | 0.6350 | 0.6890 | 0.8700 | 16 KB |
| Light-ColQwen2 | kmeans | biomedical_lectures_v2 | ... | ... | ... | 16 KB |
| Light-ColQwen2 | gmm_hard | biomedical_lectures_v2 | ... | ... | ... | 16 KB |
| Light-ColQwen2 | gmm_soft | biomedical_lectures_v2 | ... | ... | ... | 16 KB |

---

## 10. 异常处理策略

### 10.1 导入错误

**错误 1**：`ModuleNotFoundError: No module named 'colpali_engine.models.qwen2.light_colqwen2'`

**原因**：本地 `colpali_engine` 未正确配置路径

**解决方案**：
```python
import sys
from pathlib import Path
COLPALI_MAIN_PATH = str(Path(__file__).parent / "colpali-main")
sys.path.insert(0, COLPALI_MAIN_PATH)

# 使用正确的导入
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
```

**错误 2**：`ModuleNotFoundError: No module named 'transformers.models.qwen3_5'`

**原因**：transformers 版本不支持新模型

**解决方案**：修改 `colpali_engine/models/__init__.py`，将新模型导入改为可选：
```python
try:
    from .qwen3_5 import BiQwen3_5, BiQwen3_5Processor, ColQwen3_5, ColQwen3_5Processor
except (ImportError, ModuleNotFoundError):
    pass
```

### 10.2 模型加载错误

**错误 3**：`torch_dtype is deprecated! Use dtype instead!`

**解决方案**：可以忽略此警告，或修改代码使用 `dtype=torch.float16`

**错误 4**：`The image processor of type Qwen2VLImageProcessor is now loaded as a fast processor`

**解决方案**：可以忽略，或使用 `use_fast=False`：
```python
processor = LightColQwen2Processor.from_pretrained(model_name, use_fast=False)
```

### 10.3 评估错误

**错误 5**：`TypeError: Can't instantiate abstract class with abstract methods forward_passages, forward_queries, get_scores`

**原因**：未实现 `BaseVisionRetriever` 的所有抽象方法

**解决方案**：实现所有必需方法：
```python
def forward_passages(self, passages, **kwargs) -> list[torch.Tensor]:
    return self.encode_images(passages)

def forward_queries(self, queries, **kwargs) -> list[torch.Tensor]:
    return self.encode_queries(queries)

def get_scores(self, query_embeddings, passage_embeddings, **kwargs) -> torch.Tensor:
    # 实现 MaxSim 计算
    ...
```

**错误 6**：`RuntimeError: expected scalar type Float but found Half`

**原因**：模型使用 float16，但 einsum 操作需要 float32

**解决方案**：在计算前转换为 float32：
```python
query_emb = query_emb.float()
passage_emb = passage_emb.float()
sim_matrix = torch.einsum("qd,pd->qp", query_emb, passage_emb)
```

**错误 7**：`RuntimeError: stack expects each tensor to be equal size`

**原因**：不同查询的序列长度不同

**解决方案**：不要使用 `torch.stack()`，返回 List[torch.Tensor]：
```python
def forward_queries(self, queries, **kwargs) -> list[torch.Tensor]:
    return self.encode_queries(queries)  # 返回 List，不 stack
```

### 10.4 网络错误

**错误 8**：Hugging Face 下载失败

**解决方案**：
```python
# 设置重试和超时
os.environ['HF_HUB_TIMEOUT'] = "120"
os.environ['HF_HUB_CONNECT_TIMEOUT'] = "30"
os.environ['HF_HUB_READ_TIMEOUT'] = "120"
os.environ['HF_HUB_OFFLINE'] = "0"
os.environ['HF_HUB_MAX_RETRIES'] = "5"
```

### 10.5 内存不足

**错误 9**：CUDA Out of Memory

**解决方案**：
1. 减小 batch_size：
   ```python
   retriever = LightColQwen2Retriever(batch_size=2)  # 从 4 改为 2
   ```
2. 使用梯度累积
3. 使用 `torch.cuda.empty_cache()` 清理缓存

---

## 11. 常见问题与解决方案

### Q1: ColQwen2 和 Light-ColQwen2 的主要区别是什么？

**A**: 唯一的区别是 Light-ColQwen2 使用语义聚类将 768 tokens 压缩到 64 tokens，压缩率 91.7%，但性能下降 < 1%。

### Q2: 为什么使用不同的评估方法（V1 vs V2）？

**A**: 
- **V1** 使用 QA 格式，需要手动构建文档池和评估循环
- **V2** 使用 BEIR 格式，可以使用官方的 `ViDoReEvaluatorBEIR`
- V2 的方法更标准化，推荐使用

### Q3: 为什么 Light-ColQwen2 不能使用官方 CLI？

**A**: 官方 CLI 只支持预定义的 `--model-class`（如 `colqwen2`），不支持自定义模型类。必须使用 Python API。

### Q4: 评估需要多长时间？

**A**:
- **ViDoRe V1**（单个数据集）：~10-30 分钟
- **ViDoRe V2**（单个数据集）：~30-60 分钟
- **ViDoRe V2**（全部 4 个数据集）：~2-4 小时

### Q5: 如何对比 ColQwen2 和 Light-ColQwen2 的结果？

**A**: 比较 `results/colqwen2_v2/` 和 `results/light_colqwen2_v2/` 目录下的 JSON 文件，关注 NDCG@5 指标。

### Q6: 预期的性能下降是多少？

**A**: Light-ColQwen2 的 NDCG@5 应该比 ColQwen2 下降 < 1%（即保持 99%+ 的性能）。

---

## 12. 可复现性检查清单

### 12.1 环境配置

- [ ] Conda 环境 `Light-CP` 已激活
- [ ] Python 版本 ≥ 3.10
- [ ] PyTorch 带 CUDA 支持
- [ ] `vidore-benchmark` 已安装
- [ ] `colpali-main` 目录包含完整代码

### 12.2 缓存配置

- [ ] `HF_HOME` 已设置（推荐 `D:\huggingface_cache`）
- [ ] `HF_DATASETS_CACHE` 已设置
- [ ] D 盘有足够空间（≥ 100GB）

### 12.3 模型配置

- [ ] ColQwen2: `use_clustering=False`
- [ ] Light-ColQwen2: `use_clustering=True`, `target_tokens=64`
- [ ] Light-ColQwen2: 选择聚类算法 `pooler_type`（hierarchical/kmeans/dbscan/gmm_hard/gmm_soft）
- [ ] 模型权重已下载（或从缓存加载）

### 12.4 数据集配置

- [ ] ViDoRe V1 数据集可访问
- [ ] ViDoRe V2 数据集可访问（BEIR 格式）
- [ ] 使用 `split="test"`

### 12.5 评估配置

- [ ] 批处理大小一致（推荐 `batch_size=4`）
- [ ] 使用相同的评估指标（NDCG@5, MRR, Recall@5）
- [ ] 结果保存到正确目录

### 12.6 结果验证

- [ ] JSON 结果文件已生成
- [ ] 汇总文件 `summary.json` 包含所有数据集
- [ ] 指标值在合理范围内（0-1 之间）
- [ ] 对比表格已生成

---

## 附录：核心文件索引

| 文件 | 用途 | 适用场景 |
|------|------|----------|
| `colpali-main/evaluate_vidore_fixed.py` | ViDoRe V1 评估 | ColQwen2 和 Light-ColQwen2 |
| `evaluate_light_colqwen2_v2.py` | ViDoRe V2 评估 | Light-ColQwen2 |
| `run_light_colqwen2_v2.bat` | 批处理运行脚本 | Light-ColQwen2 V2 |
| `vidore-benchmark README.md` | 官方文档 | 参考 |
| `README_OLD.md` | 旧版官方文档 | ViDoRe V1/V2 API |

---

## 附录：关键代码片段

### A. 快速测试导入

```python
import sys
sys.path.insert(0, 'colpali-main')

from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor
from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever

print("✓ 所有导入成功")
```

### B. 快速评估单个 V2 数据集

```python
from datasets import load_dataset
from vidore_benchmark.evaluation.vidore_evaluators import ViDoReEvaluatorBEIR

# 初始化 Retriever
retriever = LightColQwen2Retriever(
    model_name="vidore/colqwen2-v1.0",
    target_tokens=64,
    batch_size=4,
)

# 加载数据集
ds = {
    "corpus": load_dataset("vidore/biomedical_lectures_v2", "corpus", split="test"),
    "queries": load_dataset("vidore/biomedical_lectures_v2", "queries", split="test"),
    "qrels": load_dataset("vidore/biomedical_lectures_v2", "qrels", split="test"),
}

# 评估
evaluator = ViDoReEvaluatorBEIR(retriever)
metrics = evaluator.evaluate_dataset(ds, batch_query=4, batch_passage=4)
print(metrics)
```

---

## 版本历史

| 版本 | 日期 | 变更说明 |
|------|------|----------|
| 1.0 | 2026-04-16 | 初始版本，包含完整的 V1/V2 测试方法 |
| 2.0 | 2026-04-21 | 添加多聚类算法支持（hierarchical/kmeans/dbscan/gmm_hard/gmm_soft），更新命令行参数和目录结构 |

---

**维护者**: Light-ColPali Team  
**许可证**: Apache 2.0  
**文档创建时间**: 2026-04-16  
**最后更新**: 2026-04-21
