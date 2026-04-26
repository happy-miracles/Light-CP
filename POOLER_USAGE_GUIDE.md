# Light-ColQwen2 多聚类算法使用指南

## 📋 概述

Light-ColQwen2 现在支持 **5 种聚类算法**，可以便捷切换和对比测试：

| 聚类算法        | 类型标识           | 特点           | 适用场景       |
| ----------- | -------------- | ------------ | ---------- |
| **层次聚类**    | `hierarchical` | Ward方法，层次化合并 | 基准对比（原有方案） |
| **K-Means** | `kmeans`       | 快速、简单、高效     | 最可能的替代方案 ⭐ |
| **DBSCAN**  | `dbscan`       | 密度聚类，自动发现簇数  | 探索性分析      |
| **GMM 硬分配** | `gmm_hard`     | 概率模型，硬分配     | 保留更多语义信息   |
| **GMM 软分配** | `gmm_soft`     | 概率模型，软加权     | 最大化信息保留 ⭐⭐ |

***

## 🚀 快速开始

### 方法 1: 使用 `from_pretrained`（推荐）

```python
from colpali_engine.models import LightColQwen2, LightColQwen2Processor

# 层次聚类（默认）
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="hierarchical",  # 可替换为其他类型
    target_tokens=64,
    use_clustering=True,
)

# K-Means 聚类
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="kmeans",
    target_tokens=64,
    use_clustering=True,
)

# GMM 软分配聚类
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="gmm_soft",
    target_tokens=64,
    use_clustering=True,
)
```

### 方法 2: 自定义聚类器参数

```python
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda",
    pooler_type="kmeans",
    target_tokens=64,
    use_clustering=True,
    pooler_kwargs={
        "n_init": 20,        # 增加初始化次数
        "max_iter": 500,     # 增加迭代次数
        "random_state": 123, # 自定义随机种子
    }
)
```

### 方法 3: 从配置创建

```python
from transformers import AutoConfig
from colpali_engine.models import LightColQwen2

config = AutoConfig.from_pretrained("vidore/colqwen2-v1.0")

model = LightColQwen2(
    config,
    pooler_type="gmm_hard",
    target_tokens=64,
    use_clustering=True,
    pooler_kwargs={
        "covariance_type": "diag",  # 使用对角协方差（更快）
        "max_iter": 200,
    }
)
```

***

## 📊 各聚类算法详细参数

### 1. Hierarchical（层次聚类）

**默认参数**：

```python
{
    # 无额外参数，使用 scipy.cluster.hierarchy.linkage
    # 方法：Ward
    # 距离：基于余弦相似度
}
```

**特点**：

- ✅ 层次化合并，保留全局结构
- ✅ 无需预设聚类数（通过 pool\_factor 计算）
- ⚠️ O(n²) 复杂度，较慢
- ⚠️ 需要在 CPU 上执行

***

### 2. K-Means（K-Means 聚类）⭐

**默认参数**：

```python
{
    "n_clusters": 64,          # 自动设置为 target_tokens
    "n_init": 10,              # 初始化次数
    "max_iter": 300,           # 最大迭代次数
    "tol": 1e-4,               # 收敛容忍度
    "random_state": 42,        # 随机种子
    "algorithm": "lloyd",      # Lloyd 算法
}
```

**可调整参数**：

- `n_init`: 10-20（越大越稳定，但越慢）
- `max_iter`: 100-500（通常 300 足够）
- `algorithm`: "lloyd"（稳定）或 "elkan"（更快）

**特点**：

- ✅ 快速、简单、高效
- ✅ 适合高维数据
- ✅ 计算复杂度 O(n*k*i)
- ⚠️ 需要预设聚类数
- ⚠️ 对初始中心敏感

***

### 3. DBSCAN（密度聚类）

**默认参数**：

```python
{
    "eps": 0.3,                # 邻域半径（余弦距离）
    "min_samples": 5,          # 核心点最小样本数
    "metric": "cosine",        # 余弦距离
    "algorithm": "auto",       # 自动选择算法
    "target_tokens": 64,       # 目标 token 数（用于后处理）
}
```

**可调整参数**：

- `eps`: 0.2-0.5（越小簇越多）
- `min_samples`: 3-10（影响噪声点数量）
- `metric`: "cosine"、"euclidean"、"manhattan"

**特点**：

- ✅ 自动发现簇数
- ✅ 能识别任意形状的簇
- ✅ 可以识别噪声点
- ⚠️ 参数敏感
- ⚠️ 高维数据可能产生过多噪声点
- ⚠️ 不保证输出固定数量的簇（会通过后处理调整）

**注意事项**：
DBSCAN 可能产生噪声点（label=-1），系统会自动将其分配到最近的簇中心。

***

### 4. GMM Hard（高斯混合模型 - 硬分配）

**默认参数**：

```python
{
    "n_components": 64,        # 自动设置为 target_tokens
    "covariance_type": "full", # 完整协方差矩阵
    "max_iter": 100,           # EM 算法最大迭代
    "tol": 1e-3,               # 收敛容忍度
    "reg_covar": 1e-6,         # 协方差正则化
    "random_state": 42,        # 随机种子
    "n_init": 3,               # 初始化次数
    "init_params": "k-means++",# 初始化方法
    "assignment_type": "hard", # 硬分配
}
```

**可调整参数**：

- `covariance_type`:
  - "full"（最精确，最慢）
  - "diag"（较快，推荐）
  - "spherical"（最快，最粗糙）
- `n_init`: 3-10（GMM 计算量大，不宜过大）
- `max_iter`: 50-200

**特点**：

- ✅ 概率模型，更灵活
- ✅ 软性边界，适合重叠数据
- ✅ 硬分配类似于 K-Means，但考虑协方差
- ⚠️ 计算复杂度高 O(n*k*i\*d²)
- ⚠️ 可能收敛到局部最优

***

### 5. GMM Soft（高斯混合模型 - 软分配/概率加权）⭐⭐

**默认参数**：

```python
{
    "n_components": 64,        # 自动设置为 target_tokens
    "covariance_type": "full", # 完整协方差矩阵
    "max_iter": 100,           # EM 算法最大迭代
    "tol": 1e-3,               # 收敛容忍度
    "reg_covar": 1e-6,         # 协方差正则化
    "random_state": 42,        # 随机种子
    "n_init": 3,               # 初始化次数
    "init_params": "k-means++",# 初始化方法
    "assignment_type": "soft", # 软分配
    "soft_threshold": 0.1,     # 概率阈值（只保留高概率 tokens）
    "soft_temperature": 1.0,   # 温度参数（1.0 = 原始概率）
}
```

**核心区别**：

**硬分配**（GMM Hard）：

```python
# 每个 token 分配给概率最高的簇
cluster_id = argmax(P(cluster|token))
# 簇中心 = 簇内 token 的平均
pooled_embedding = mean(tokens_in_cluster)
```

**软分配**（GMM Soft）：

```python
# 1. 筛选高概率 tokens
selected = {token_i | P(cluster|token_i) > threshold}

# 2. 对筛选后的 tokens 概率加权
weights = P(cluster|selected_tokens)
pooled_embedding = sum(weights * selected_tokens) / sum(weights)

# 3. L2 归一化
pooled_embedding = normalize(pooled_embedding)
```

**关键改进**：

- 旧版问题：所有 cluster 共享全部 tokens → 归一化后方向相同
- 新版修复：每个 cluster 只使用高概率 tokens → 确保 cluster 中心独特性

**参数说明**：

| 参数                 | 默认值 | 作用              | 调节建议           |
| ------------------ | --- | --------------- | -------------- |
| `soft_threshold`   | 0.1 | 筛选 tokens 的最小概率 | 0.05-0.2（越高越硬） |
| `soft_temperature` | 1.0 | 控制概率分布的尖锐程度     | 0.5-2.0（越低越硬）  |

**特点**：

- ✅ 概率加权，保留不确定性信息
- ✅ 每个 cluster 有独特的代表性向量
- ✅ 一个 token 可以对多个 cluster 有贡献
- ⚠️ 计算复杂度与 GMM Hard 相同
- ⚠️ 需要调节 soft\_threshold 参数

***

### 🔧 GMM Soft 可选增强方案（未来探索）

> 以下方案尚未实现，但可以作为后续优化方向。

#### 方案 A: 自适应阈值

根据每个 cluster 的概率分布自动计算阈值，而不是使用固定值：

```python
# 根据每个 cluster 的概率分布自动计算阈值
mean_prob = posterior_probs[:, cluster_id].mean()
std_prob = posterior_probs[:, cluster_id].std()
adaptive_threshold = mean_prob + 0.5 * std_prob
```

**优点**：

- 不同 cluster 有不同阈值
- 自动适应数据分布

**缺点**：

- 需要额外的统计计算
- 可能需要调参（0.5 的系数）

#### 方案 B: Top-K 软分配

只保留概率最高的 K 个 tokens，而不是使用固定阈值：

```python
# 只保留概率最高的 K 个 tokens
top_k = min(50, token_length)
top_indices = np.argsort(probs)[-top_k:]
selected_tokens = embedding_np[top_indices]
selected_probs = probs[top_indices]
```

**优点**：

- 保证每个 cluster 有相同数量的 tokens
- 更稳定的 cluster 大小

**缺点**：

- Top-K 是超参数，需要调优
- 可能包含低质量 tokens

#### 方案 C: 温度退火

在训练过程中逐渐降低温度，从软分配过渡到硬分配：

```python
# 初始温度高（软），逐渐降低（硬）
temperature = max(0.1, initial_temp * decay_rate ** epoch)
log_probs = np.log(posterior_probs + 1e-10)
log_probs /= temperature
soft_probs = np.exp(log_probs)
soft_probs /= soft_probs.sum(axis=1, keepdims=True)
```

**优点**：

- 自动调节软硬度
- 可能找到最优平衡点

**缺点**：

- 实现复杂
- 需要多次迭代测试

***

## 🔬 测试对比脚本

### 测试所有聚类器

```bash
# 运行测试脚本
python test_all_poolers.py
```

### ViDoRE V1 测试（不同聚类算法）

```bash
# 层次聚类（基准）
python evaluate_vidore_fixed.py \
    --dataset_name vidore/tabfquad_test_subsampled \
    --pooler_type hierarchical \
    --target_tokens 64 \
    --use_clustering

# K-Means 聚类
python evaluate_vidore_fixed.py \
    --dataset_name vidore/tabfquad_test_subsampled \
    --pooler_type kmeans \
    --target_tokens 64 \
    --use_clustering

# DBSCAN 聚类
python evaluate_vidore_fixed.py \
    --dataset_name vidore/tabfquad_test_subsampled \
    --pooler_type dbscan \
    --target_tokens 64 \
    --use_clustering

# GMM 硬分配
python evaluate_vidore_fixed.py \
    --dataset_name vidore/tabfquad_test_subsampled \
    --pooler_type gmm_hard \
    --target_tokens 64 \
    --use_clustering

# GMM 软分配
python evaluate_vidore_fixed.py \
    --dataset_name vidore/tabfquad_test_subsampled \
    --pooler_type gmm_soft \
    --target_tokens 64 \
    --use_clustering
```

### ViDoRE V2 测试

```python
# 在 evaluate_light_colqwen2_v2.py 中修改
retriever = LightColQwen2Retriever(
    model_name="vidore/colqwen2-v1.0",
    pooler_type="kmeans",  # 修改这里
    target_tokens=64,
    batch_size=4,
)
```

***

## 📝 自定义聚类器

### 注册新聚类器

```python
from colpali_engine.compression.token_pooling import (
    register_pooler,
    BaseTokenPooler,
)

class MyCustomPooler(BaseTokenPooler):
    def _pool_embeddings_impl(self, embeddings, pool_factor, num_workers=None):
        # 实现你的聚类逻辑
        pass

# 注册
register_pooler("my_custom", MyCustomPooler)

# 使用
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    pooler_type="my_custom",
    target_tokens=64,
)
```

### 查看可用聚类器

```python
from colpali_engine.compression.token_pooling import list_available_poolers

print(list_available_poolers())
# 输出: ['hierarchical', 'kmeans', 'dbscan', 'gmm_hard', 'gmm_soft']
```

***

## 🎯 推荐测试流程

### 阶段 1: 基础功能测试

1. 运行 `test_all_poolers.py` 验证所有聚类器正常工作
2. 检查输出形状是否符合预期
3. 确认归一化正确

### 阶段 2: 单数据集对比

在 **TabFQuad** 上测试所有聚类算法（变化最明显）：

```bash
for pooler in hierarchical kmeans dbscan gmm_hard gmm_soft; do
    python evaluate_vidore_fixed.py \
        --dataset_name vidore/tabfquad_test_subsampled \
        --pooler_type $pooler \
        --target_tokens 64 \
        --use_clustering
done
```

### 阶段 3: 完整 ViDoRE V1 测试

在 6 个子集上测试表现最好的 2-3 种聚类算法。

### 阶段 4: ViDoRE V2 测试

在 4 个 V2 数据集上测试最佳聚类算法。

***

## ⚡ 性能对比预期

| 聚类算法         | 速度    | 内存 | NDCG\@5 预期 | 稳定性   |
| ------------ | ----- | -- | ---------- | ----- |
| hierarchical | 慢     | 中  | 基准         | 高     |
| kmeans       | **快** | 低  | 接近基准       | **高** |
| dbscan       | 中     | 中  | 可能较低       | 低     |
| gmm\_hard    | 慢     | 高  | 可能更好       | 中     |
| gmm\_soft    | 慢     | 高  | **可能最好**   | 中     |

**预期排序**：

1. K-Means：速度与性能的平衡最佳
2. GMM Soft：性能可能最好，但较慢
3. GMM Hard：介于 K-Means 和 GMM Soft 之间
4. DBSCAN：不确定性较高

***

## 🔧 常见问题

### Q1: 如何选择聚类算法？

**A**:

- **快速测试**：使用 K-Means
- **最佳性能**：尝试 GMM Soft
- **基准对比**：使用 Hierarchical
- **探索性分析**：使用 DBSCAN

### Q2: DBSCAN 输出的簇数不固定怎么办？

**A**: DBSCAN 可能产生不同数量的簇。代码已自动处理：

- 噪声点分配到最近簇
- 簇数过多时自动合并
- 簇数过少时回退到 K-Means

### Q3: GMM 训练太慢怎么办？

**A**:

- 减少 `n_init`（从 3 降到 1）
- 减少 `max_iter`（从 100 降到 50）
- 使用 `covariance_type="diag"` 代替 "full"

### Q4: 可以混合使用不同聚类算法吗？

**A**: 不可以。每个模型实例只能使用一种聚类算法。但你可以创建多个模型实例进行对比。

### Q5: 如何保证可复现性？

**A**: 设置 `random_state` 参数：

```python
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    pooler_type="kmeans",
    pooler_kwargs={"random_state": 42},
)
```

***

## 📚 参考资料

- [sklearn.cluster.KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [sklearn.cluster.DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)
- [sklearn.mixture.GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html)
- [scipy.cluster.hierarchy](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)

***

**最后更新**: 2026-04-17\
**维护者**: Light-ColPali Team\
**许可证**: Apache 2.0
