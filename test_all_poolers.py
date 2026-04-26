#!/usr/bin/env python
"""
Light-ColQwen2 聚类算法测试脚本

测试所有可用的聚类算法:
- hierarchical: 层次聚类 (Ward方法)
- kmeans: K-Means聚类
- dbscan: DBSCAN密度聚类
- gmm_hard: 高斯混合模型 (硬分配)
- gmm_soft: 高斯混合模型 (软分配/概率加权)

运行方式:
    python test_all_poolers.py
"""

import sys
from pathlib import Path

COLPALI_MAIN_PATH = str(Path(__file__).parent / "colpali-main")
sys.path.insert(0, COLPALI_MAIN_PATH)

import torch
from colpali_engine.compression.token_pooling import (
    get_pooler,
    list_available_poolers,
    HierarchicalTokenPooler,
    KMeansTokenPooler,
    DBSCANTokenPooler,
    GMMTokenPooler,
)


def test_pooler_basic(pooler_type: str, pooler_kwargs: dict = None):
    """
    测试单个聚类器的基本功能
    
    Args:
        pooler_type: 聚类器类型
        pooler_kwargs: 聚类器参数
    """
    pooler_kwargs = pooler_kwargs or {}
    
    print(f"\n{'='*60}")
    print(f"测试聚类器: {pooler_type}")
    print(f"{'='*60}")
    
    try:
        pooler = get_pooler(pooler_type, **pooler_kwargs)
        
        embeddings = [
            torch.rand(768, 128, dtype=torch.float32),
            torch.rand(500, 128, dtype=torch.float32),
            torch.rand(600, 128, dtype=torch.float32),
        ]
        
        print(f"  输入: {[e.shape for e in embeddings]}")
        
        target_tokens = 64
        pool_factor = 768 // target_tokens
        
        pooled = pooler.pool_embeddings(
            embeddings,
            pool_factor=pool_factor,
            return_dict=False,
        )
        
        print(f"  输出: {[p.shape for p in pooled]}")
        
        for i, p in enumerate(pooled):
            expected_tokens = embeddings[i].shape[0] // pool_factor
            actual_tokens = p.shape[0]
            print(f"  批次 {i}: {embeddings[i].shape[0]} -> {actual_tokens} tokens (预期: ~{expected_tokens})")
            
            norms = p.norm(dim=-1)
            print(f"    归一化检查: min={norms.min():.4f}, max={norms.max():.4f}, mean={norms.mean():.4f}")
        
        print(f"  ✓ {pooler_type} 测试通过")
        return True
        
    except Exception as e:
        print(f"  ✗ {pooler_type} 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def test_light_colqwen2_integration():
    """
    测试 LightColQwen2 与不同聚类器的集成
    """
    print(f"\n{'='*60}")
    print("测试 LightColQwen2 集成（简化版）")
    print(f"{'='*60}")
    
    try:
        from colpali_engine.compression.token_pooling import (
            get_pooler,
            list_available_poolers,
        )
        
        print("  跳过完整模型集成测试（需要下载模型）")
        print("  直接测试聚类器与 LightColQwen2 的接口兼容性...")
        
        for pooler_type in list_available_poolers():
            print(f"\n  测试 pooler_type='{pooler_type}'...")
            
            try:
                pooler_kwargs = {
                    "hierarchical": {},
                    "kmeans": {"n_clusters": 64},
                    "dbscan": {"eps": 0.3, "min_samples": 5, "target_tokens": 64},
                    "gmm_hard": {"n_components": 64, "max_iter": 50, "n_init": 2},
                    "gmm_soft": {"n_components": 64, "max_iter": 50, "n_init": 2},
                }
                
                pooler = get_pooler(pooler_type, **pooler_kwargs.get(pooler_type, {}))
                
                embeddings = [
                    torch.rand(768, 128, dtype=torch.float32),
                ]
                
                pool_factor = 768 // 64
                
                pooled = pooler.pool_embeddings(
                    embeddings,
                    pool_factor=pool_factor,
                    return_dict=False,
                )
                
                print(f"    输入: 768 tokens -> 输出: {pooled[0].shape[0]} tokens")
                print(f"    ✓ {pooler_type} 接口测试通过")
                
            except Exception as e:
                print(f"    ✗ {pooler_type} 接口测试失败: {str(e)}")
        
        print("\n  💡 提示: 完整模型集成测试需要加载预训练权重")
        print("     请使用 evaluate_vidore_fixed.py 进行完整评估")
        
        return True
        
    except Exception as e:
        print(f"  ✗ LightColQwen2 集成测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """
    运行所有测试
    """
    print("\n" + "="*60)
    print("Light-ColQwen2 聚类算法测试")
    print("="*60)
    
    print(f"\n可用的聚类器: {list_available_poolers()}")
    
    test_configs = {
        "hierarchical": {},
        "kmeans": {
            "n_clusters": 64,
            "n_init": 5,
            "max_iter": 100,
        },
        "dbscan": {
            "eps": 0.3,
            "min_samples": 5,
            "target_tokens": 64,
        },
        "gmm_hard": {
            "n_components": 64,
            "max_iter": 50,
            "n_init": 2,
        },
        "gmm_soft": {
            "n_components": 64,
            "max_iter": 50,
            "n_init": 2,
        },
    }
    
    results = {}
    
    for pooler_type, kwargs in test_configs.items():
        results[pooler_type] = test_pooler_basic(pooler_type, kwargs)
    
    test_light_colqwen2_integration()
    
    print("\n" + "="*60)
    print("测试结果汇总")
    print("="*60)
    
    for pooler_type, passed in results.items():
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {pooler_type}: {status}")
    
    if all(results.values()):
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print("\n⚠️  部分测试失败，请检查错误信息")
        return 1


if __name__ == "__main__":
    sys.exit(main())
