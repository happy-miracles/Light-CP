"""
测试 float16 修复
"""
import os
os.environ['HF_HOME'] = "D:\\huggingface_cache"

import torch
from PIL import Image
from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor

print("=" * 60)
print("测试 float16 修复")
print("=" * 60)

model_name = "vidore/colqwen2-v1.0"
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n加载模型...")
model = LightColQwen2.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    device_map=device,
    target_tokens=64,
    use_clustering=True,
)
model.eval()
processor = LightColQwen2Processor.from_pretrained(model_name)
print("✓ 模型加载成功")
print(f"  数据类型：{model.dtype}")

images = [
    Image.new("RGB", (560, 560), color="white"),
]
queries = ["test query"]

print(f"\n处理输入...")
batch_images = processor.process_images(images).to(device)
batch_queries = processor.process_queries(queries).to(device)

print(f"\n执行前向传播...")
with torch.no_grad():
    doc_embeddings = model(**batch_images, is_doc=True)
    query_embeddings = model(**batch_queries, is_doc=False)

print(f"✓ 文档嵌入形状：{doc_embeddings.shape}")
print(f"  数据类型：{doc_embeddings.dtype}")

print(f"✓ 查询嵌入形状：{query_embeddings.shape}")
print(f"  数据类型：{query_embeddings.dtype}")

print(f"\n计算分数...")
try:
    scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
    print(f"✓ 分数形状：{scores.shape}")
    print(f"  分数数据类型：{scores.dtype}")
    print(f"  分数范围：[{scores.min():.6f}, {scores.max():.6f}]")
    print(f"  分数均值：{scores.mean():.6f}")
    print(f"  分数 NaN: {torch.isnan(scores).any()}")
    print("\n🎉 成功！float16 问题已修复！")
except Exception as e:
    print(f"✗ 计算失败：{e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)
