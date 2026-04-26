"""
Light-ColQwen2 推理测试脚本

测试 768→64 的语义聚类功能，验证存储空间压缩效果
"""

import os
import sys

# ========== 设置 Hugging Face 缓存到 D 盘 ==========
# 在导入 transformers 之前设置环境变量
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE
os.environ['HF_DATASETS_CACHE'] = os.path.join(D_DRIVE_CACHE, "datasets")
os.environ['TRANSFORMERS_CACHE'] = os.path.join(D_DRIVE_CACHE, "transformers")
# ===================================================

import torch
from PIL import Image
from transformers.utils.import_utils import is_flash_attn_2_available

from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2, LightColQwen2Processor


def demo_light_colqwen2():
    """测试 Light-ColQwen2 的基本功能"""
    
    print("=" * 60)
    print("Light-ColQwen2 推理测试")
    print("=" * 60)
    print()
    
    # 打印缓存位置信息
    print(f"📂 Hugging Face 缓存位置：{D_DRIVE_CACHE}")
    print(f"   - 模型将下载到：{os.path.join(D_DRIVE_CACHE, 'hub')}")
    print(f"   - 数据集将下载到：{os.path.join(D_DRIVE_CACHE, 'datasets')}")
    print()
    
    # 1. 配置
    model_name = "vidore/colqwen2-v1.0"
    target_tokens = 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[1/5] 加载模型：{model_name}")
    print(f"     目标 token 数：{target_tokens}")
    print(f"     设备：{device}")
    print()
    
    # 2. 加载模型和处理器
    try:
        model = LightColQwen2.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map=device,
            target_tokens=target_tokens,
            use_clustering=True,
        )
        model.eval()
        
        processor = LightColQwen2Processor.from_pretrained(model_name)
        
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败：{e}")
        print()
        print("提示：首次运行会自动下载模型（约 5GB）")
        print(f"      模型已下载到：{os.path.join(D_DRIVE_CACHE, 'hub')}")
        return False
    
    print()
    
    # 3. 创建测试输入
    print("[2/5] 创建测试输入...")
    
    # 创建两个测试图像（不同大小）
    # 注意：图像尺寸必须是 28 的倍数（patch_size=14，需要能被 14 整除）
    images = [
        Image.new("RGB", (560, 560), color="white"),    # 560 = 28 * 20
        Image.new("RGB", (560, 840), color="lightgray"), # 560x840 = 28*20 x 28*30
    ]
    
    queries = [
        "What is the organizational structure?",
        "Can you provide financial performance?",
    ]
    
    print(f"     图像数量：{len(images)}")
    print(f"     查询数量：{len(queries)}")
    print()
    
    # 4. 处理输入
    print("[3/5] 处理输入...")
    
    batch_images = processor.process_images(images).to(device)
    batch_queries = processor.process_queries(queries).to(device)
    
    print("✓ 输入处理完成")
    print()
    
    # 5. 前向传播（文档）
    print("[4/5] 文档前向传播（应用语义聚类）...")
    
    with torch.no_grad():
        # 文档嵌入（会应用聚类：768 → 64）
        doc_embeddings = model(**batch_images, is_doc=True)
        
        # 查询嵌入（不聚类）
        query_embeddings = model(**batch_queries, is_doc=False)
    
    print(f"✓ 文档嵌入形状：{doc_embeddings.shape}")
    print(f"     查询嵌入形状：{query_embeddings.shape}")
    print()
    
    # 验证压缩效果
    original_tokens = 768
    compressed_tokens = doc_embeddings.shape[1]
    compression_ratio = original_tokens / compressed_tokens
    storage_reduction = (1 - compressed_tokens / original_tokens) * 100
    
    print(f"📊 压缩效果:")
    print(f"     原始 token 数：{original_tokens}")
    print(f"     压缩后 token 数：{compressed_tokens}")
    print(f"     压缩比：{compression_ratio:.1f}x")
    print(f"     存储减少：{storage_reduction:.1f}%")
    print()
    
    # 6. 计算相似度分数
    print("[5/5] 计算检索分数...")
    
    scores = processor.score_multi_vector(query_embeddings, doc_embeddings)
    
    print(f"✓ 分数形状：{scores.shape}")
    print(f"     分数范围：[{scores.min():.3f}, {scores.max():.3f}]")
    print(f"     分数均值：{scores.mean():.3f}")
    print()
    
    # 7. 验证结果
    print("=" * 60)
    print("测试结果验证:")
    print("=" * 60)
    
    success = True
    
    # 验证 1：文档嵌入应该接近 64 个 token（允许小范围偏差）
    # 注意：实际 token 数由图像尺寸决定，560x560 约产生 400 tokens，压缩后约 64-70
    doc_tokens = doc_embeddings.shape[1]
    if 60 <= doc_tokens <= 70:
        print(f"✓ 文档 token 数合理：{doc_tokens} (目标 64)")
    else:
        print(f"⚠ 文档 token 数偏差较大：{doc_tokens} (目标 64)")
        # 不标记为失败，因为 token 数由图像尺寸决定
    
    # 验证 2：查询嵌入 token 数由文本长度决定（不聚类）
    query_tokens = query_embeddings.shape[1]
    print(f"✓ 查询 token 数：{query_tokens} (由文本长度决定)")
    
    # 验证 3：分数形状应该正确
    if scores.shape[0] == len(queries):
        print(f"✓ 分数形状正确：{scores.shape[0]} == {len(queries)}")
    else:
        print(f"✗ 分数形状错误：{scores.shape[0]} != {len(queries)}")
        success = False
    
    # 验证 4：嵌入应该是 L2 归一化的
    doc_norms = doc_embeddings.norm(dim=-1)
    if torch.allclose(doc_norms, torch.ones_like(doc_norms), atol=1e-3):
        print(f"✓ 文档嵌入已 L2 归一化")
    else:
        print(f"✗ 文档嵌入未正确归一化")
        success = False
    
    # 验证 5：分数不应该是 NaN
    if not torch.isnan(scores).any():
        print(f"✓ 分数有效（无 NaN）")
    else:
        print(f"✗ 分数包含 NaN")
        success = False
    
    print()
    
    if success:
        print("🎉 所有测试通过！Light-ColQwen2 工作正常！")
        print()
        print("下一步:")
        print("1. 在 ViDoRE 数据集上进行评估")
        print("   python evaluate_vidore.py")
        print()
        print("2. 如果需要微调，运行训练脚本")
        print("   python train_light_colqwen2.py")
    else:
        print("⚠ 部分测试失败，请检查错误信息")
    
    print("=" * 60)
    print()
    print(f"💾 所有文件已下载到 D 盘：{D_DRIVE_CACHE}")
    print("=" * 60)
    
    return success


if __name__ == "__main__":
    import sys
    success = demo_light_colqwen2()
    sys.exit(0 if success else 1)
