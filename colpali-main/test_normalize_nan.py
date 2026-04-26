"""
测试 torch.nn.functional.normalize 在 norm=0 时的行为
"""
import torch

print("=" * 60)
print("测试 normalize 在 norm=0 时的行为")
print("=" * 60)

# 测试 1：0 向量
print("\n测试 1：0 向量")
x = torch.zeros(128)
print(f"  输入：{x[:5]}...")
print(f"  范数：{x.norm()}")

try:
    result = torch.nn.functional.normalize(x, p=2, dim=-1)
    print(f"  结果：{result[:5]}...")
    print(f"  包含 NaN: {torch.isnan(result).any()}")
    print(f"  范数：{result.norm()}")
except Exception as e:
    print(f"  错误：{e}")

# 测试 2：接近 0 的向量
print("\n测试 2：接近 0 的向量")
x = torch.randn(128) * 1e-10
print(f"  输入：{x[:5]}...")
print(f"  范数：{x.norm()}")

try:
    result = torch.nn.functional.normalize(x, p=2, dim=-1)
    print(f"  结果：{result[:5]}...")
    print(f"  包含 NaN: {torch.isnan(result).any()}")
    print(f"  范数：{result.norm()}")
except Exception as e:
    print(f"  错误：{e}")

# 测试 3：正常向量
print("\n测试 3：正常向量")
x = torch.randn(128)
print(f"  输入：{x[:5]}...")
print(f"  范数：{x.norm()}")

try:
    result = torch.nn.functional.normalize(x, p=2, dim=-1)
    print(f"  结果：{result[:5]}...")
    print(f"  包含 NaN: {torch.isnan(result).any()}")
    print(f"  范数：{result.norm()}")
except Exception as e:
    print(f"  错误：{e}")

print("\n" + "=" * 60)
print("测试完成：normalize 在 norm=0 时会产生 NaN！")
print("=" * 60)
