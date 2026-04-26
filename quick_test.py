"""快速测试实际的 token 数"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

# 加载模型
model = LightColQwen2.from_pretrained(
    "vidore/colqwen2-v1.0",
    torch_dtype=torch.float16,
    device_map="cuda:0",
    target_tokens=64,
    use_clustering=True,
)
model.eval()

processor = LightColQwen2Processor.from_pretrained("vidore/colqwen2-v1.0")

# 创建测试图像
images = [
    Image.new("RGB", (560, 560), color="white"),
    Image.new("RGB", (560, 840), color="lightgray"),
]

queries = [
    "What is the organizational structure?",
    "Can you provide financial performance?",
]

# 处理输入
batch_images = processor.process_images(images).to("cuda:0")
batch_queries = processor.process_queries(queries).to("cuda:0")

print(f"batch_images keys: {batch_images.keys()}")
print(f"batch_queries keys: {batch_queries.keys()}")

if "image_grid_thw" in batch_images:
    print(f"image_grid_thw: {batch_images['image_grid_thw']}")
    print(f"pixel_values shape: {batch_images['pixel_values'].shape}")

# 测试文档
print("\n=== 文档前向传播 ===")
with torch.no_grad():
    doc_embeddings = model(**batch_images, is_doc=True)
    query_embeddings = model(**batch_queries, is_doc=False)

print(f"文档嵌入形状：{doc_embeddings.shape}")
print(f"查询嵌入形状：{query_embeddings.shape}")

# 检查 L2 归一化
doc_norms = doc_embeddings.norm(dim=-1)
query_norms = query_embeddings.norm(dim=-1)

print(f"\n文档 L2 范数：均值={doc_norms.mean():.6f}, 标准差={doc_norms.std():.6f}")
print(f"查询 L2 范数：均值={query_norms.mean():.6f}, 标准差={query_norms.std():.6f}")

# 计算分数
scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
print(f"\n分数：{scores}")
print(f"分数范围：[{scores.min():.3f}, {scores.max():.3f}]")
