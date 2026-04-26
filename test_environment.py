"""
Light-ColPali 环境测试脚本
验证所有依赖是否正确安装
"""

import sys

def test_python():
    """测试 Python 版本"""
    print(f"✓ Python 版本：{sys.version}")
    assert sys.version_info >= (3, 10), "需要 Python 3.10 或更高版本"
    return True

def test_pytorch():
    """测试 PyTorch"""
    import torch
    print(f"✓ PyTorch 版本：{torch.__version__}")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA 可用：{torch.version.cuda}")
        print(f"✓ GPU 数量：{torch.cuda.device_count()}")
        print(f"✓ GPU 名称：{torch.cuda.get_device_name(0)}")
        
        # 测试 GPU 计算
        x = torch.rand(5, 3).cuda()
        y = torch.rand(5, 3).cuda()
        z = x @ y.T
        print(f"✓ GPU 计算测试通过")
    else:
        print("⚠ CUDA 不可用，将使用 CPU 模式")
        print("  推理速度会较慢，但可以正常工作")
    
    return True

def test_transformers():
    """测试 Transformers"""
    import transformers
    print(f"✓ Transformers 版本：{transformers.__version__}")
    return True

def test_scipy():
    """测试 SciPy（层次聚类需要）"""
    import scipy
    print(f"✓ SciPy 版本：{scipy.__version__}")
    
    # 测试层次聚类功能
    from scipy.cluster.hierarchy import linkage, fcluster
    import numpy as np
    
    # 创建测试数据
    X = np.random.rand(10, 5)
    Z = linkage(X, method='ward')
    labels = fcluster(Z, t=3, criterion='maxclust')
    print(f"✓ 层次聚类测试通过")
    
    return True

def test_pil():
    """测试 PIL（图像处理需要）"""
    from PIL import Image
    import numpy as np
    
    # 创建测试图像
    img = Image.new('RGB', (100, 100), color='red')
    arr = np.array(img)
    print(f"✓ PIL 图像处理测试通过")
    
    return True

def test_datasets():
    """测试 Datasets"""
    import datasets
    print(f"✓ Datasets 版本：{datasets.__version__}")
    return True

def main():
    print("=" * 60)
    print("Light-ColPali 环境测试")
    print("=" * 60)
    print()
    
    tests = [
        ("Python 版本", test_python),
        ("PyTorch", test_pytorch),
        ("Transformers", test_transformers),
        ("SciPy", test_scipy),
        ("PIL", test_pil),
        ("Datasets", test_datasets),
    ]
    
    failed = []
    
    for name, test_func in tests:
        try:
            print(f"\n测试：{name}")
            print("-" * 60)
            test_func()
        except Exception as e:
            print(f"✗ {name} 测试失败：{e}")
            failed.append(name)
    
    print("\n" + "=" * 60)
    if not failed:
        print("✓ 所有测试通过！环境配置成功！")
        print("=" * 60)
        print()
        print("下一步：")
        print("1. 下载 ColQwen2 模型")
        print("   - 首次运行会自动下载")
        print("   - 模型大小约 5GB")
        print()
        print("2. 运行 Light-ColPali 推理")
        print("   python inference_light_colpali.py")
        return 0
    else:
        print(f"✗ {len(failed)} 个测试失败：{', '.join(failed)}")
        print("=" * 60)
        print()
        print("请检查错误信息并重新运行 setup_environment.ps1")
        return 1

if __name__ == "__main__":
    sys.exit(main())
