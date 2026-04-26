"""
手动下载缺失的 chat_template.jinja 文件
"""
import os
from huggingface_hub import hf_hub_download

# 设置缓存目录
D_DRIVE_CACHE = "D:\\huggingface_cache"
os.environ['HF_HOME'] = D_DRIVE_CACHE

model_name = "vidore/colqwen2-v1.0"

print(f"尝试下载 {model_name} 的 chat_template.jinja 文件...")
print(f"缓存目录：{D_DRIVE_CACHE}")

try:
    # 下载文件
    file_path = hf_hub_download(
        repo_id=model_name,
        filename="chat_template.jinja",
        repo_type="model",
        force_download=True,  # 强制重新下载
        resume_download=True,  # 允许断点续传
    )
    print(f"✓ 下载成功！文件路径：{file_path}")
except Exception as e:
    print(f"✗ 下载失败：{e}")
    print("\n建议的解决方案：")
    print("1. 检查网络连接")
    print("2. 尝试使用代理")
    print("3. 手动从以下 URL 下载文件：")
    print("   https://huggingface.co/vidore/colqwen2-v1.0/resolve/main/chat_template.jinja")
    print("4. 将下载的文件保存到：")
    print(f"   {D_DRIVE_CACHE}\\hub\\models--vidore--colqwen2-v1.0\\snapshots\\<commit_hash>\\chat_template.jinja")
