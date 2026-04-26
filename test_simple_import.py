"""简单测试导入"""
import sys
sys.path.insert(0, 'colpali-main')

print("测试 1: 导入 colpali_engine...")
try:
    import colpali_engine
    print("✓ colpali_engine 导入成功")
except Exception as e:
    print(f"✗ 失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n测试 2: 导入 LightColQwen2...")
try:
    from colpali_engine.models.qwen2.light_colqwen2 import LightColQwen2
    print("✓ LightColQwen2 导入成功")
except Exception as e:
    print(f"✗ 失败：{e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n✅ 所有导入成功！")
