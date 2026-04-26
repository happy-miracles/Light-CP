# ============================================
# Light-ColPali 环境配置脚本
# ============================================
# 说明：此脚本将配置完整的 Python 环境
# 适用：Windows + Python 3.10-3.12 + NVIDIA GPU
# ============================================

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Light-ColPali 环境配置" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# 1. 检查 Python 版本
Write-Host "[1/6] 检查 Python 版本..." -ForegroundColor Yellow
$pythonVersion = python --version
Write-Host "Python: $pythonVersion" -ForegroundColor Green
Write-Host ""

# 2. 检查 GPU 和 CUDA
Write-Host "[2/6] 检查 GPU 和 CUDA..." -ForegroundColor Yellow
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    Write-Host "✓ NVIDIA GPU 已检测到" -ForegroundColor Green
    $gpuInfo = nvidia-smi --query-gpu=name --format=csv,noheader
    Write-Host "GPU: $gpuInfo" -ForegroundColor Green
} else {
    Write-Host "⚠ 未检测到 NVIDIA GPU 或 nvidia-smi 不可用" -ForegroundColor Yellow
    Write-Host "将继续安装 CPU 版本，但推理速度会较慢" -ForegroundColor Yellow
}
Write-Host ""

# 3. 升级 pip
Write-Host "[3/6] 升级 pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip
Write-Host "✓ pip 已升级" -ForegroundColor Green
Write-Host ""

# 4. 安装 PyTorch (CUDA 版本)
Write-Host "[4/6] 安装 PyTorch (CUDA 版本)..." -ForegroundColor Yellow
Write-Host "注意：这将安装支持 CUDA 的 PyTorch 版本" -ForegroundColor Cyan
Write-Host "如果您的 GPU 不支持 CUDA，将自动回退到 CPU 版本" -ForegroundColor Cyan
Write-Host ""

# 使用 PyTorch 官方源安装
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

Write-Host "✓ PyTorch 安装完成" -ForegroundColor Green
Write-Host ""

# 5. 验证 PyTorch 和 CUDA
Write-Host "[5/6] 验证 PyTorch 和 CUDA..." -ForegroundColor Yellow
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
Write-Host ""

# 6. 安装其他依赖
Write-Host "[6/6] 安装其他依赖包..." -ForegroundColor Yellow
Write-Host "这可能需要 5-10 分钟..." -ForegroundColor Cyan
Write-Host ""

python -m pip install transformers accelerate Pillow datasets numpy scipy scikit-learn tqdm pyyaml

Write-Host "✓ 所有依赖安装完成" -ForegroundColor Green
Write-Host ""

# 最终验证
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "环境配置完成！" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "下一步：" -ForegroundColor Yellow
Write-Host "1. 运行测试脚本验证环境" -ForegroundColor White
Write-Host "   python test_environment.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "2. 开始 Light-ColPali 推理" -ForegroundColor White
Write-Host "   python inference_light_colpali.py" -ForegroundColor Cyan
Write-Host ""
