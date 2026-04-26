# ============================================
# Light-CP Conda 环境安装脚本（D 盘）
# ============================================
# 说明：此脚本将在 D 盘创建 Light-CP 环境
# 适用：Windows + Conda + NVIDIA GPU
# ============================================

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Light-CP 环境配置（D 盘）" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# 检查 conda
Write-Host "[检查] 检查 Conda 是否已安装..." -ForegroundColor Yellow
try {
    $condaVersion = conda --version 2>&1
    Write-Host "✓ Conda 已安装：$condaVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Conda 未安装或未添加到 PATH" -ForegroundColor Red
    Write-Host ""
    Write-Host "请先安装 Miniconda:" -ForegroundColor Yellow
    Write-Host "1. 访问：https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor White
    Write-Host "2. 下载 Windows 版本" -ForegroundColor White
    Write-Host "3. 安装到 D:\Miniconda3" -ForegroundColor White
    Write-Host ""
    exit 1
}
Write-Host ""

# 设置包缓存到 D 盘
Write-Host "[配置] 设置包缓存到 D 盘..." -ForegroundColor Yellow
$env:CONDA_PKGS_DIRS = "D:\Miniconda3\pkgs"
Write-Host "✓ 包缓存目录：$env:CONDA_PKGS_DIRS" -ForegroundColor Green
Write-Host ""

# 创建环境
Write-Host "[1/5] 创建 Conda 环境 Light-CP..." -ForegroundColor Yellow
conda create -n Light-CP python=3.11 -y
Write-Host "✓ 环境创建完成" -ForegroundColor Green
Write-Host ""

# 激活环境
Write-Host "[2/5] 激活环境..." -ForegroundColor Yellow
conda activate Light-CP
Write-Host "✓ 环境已激活" -ForegroundColor Green
Write-Host ""

# 安装 PyTorch
Write-Host "[3/5] 安装 PyTorch CUDA 版本..." -ForegroundColor Yellow
Write-Host "注意：这将下载约 2-3GB 文件，请耐心等待..." -ForegroundColor Cyan
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
Write-Host "✓ PyTorch 安装完成" -ForegroundColor Green
Write-Host ""

# 验证 PyTorch
Write-Host "[4/5] 验证 PyTorch 和 CUDA..." -ForegroundColor Yellow
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('CUDA Version:', torch.version.cuda if torch.cuda.is_available() else 'N/A')"
Write-Host ""

# 安装其他依赖
Write-Host "[5/5] 安装其他依赖包..." -ForegroundColor Yellow
Write-Host "这可能需要 5-10 分钟..." -ForegroundColor Cyan
pip install transformers accelerate scipy scikit-learn datasets Pillow tqdm pyyaml ranx
Write-Host "✓ 所有依赖安装完成" -ForegroundColor Green
Write-Host ""

# 安装 colpali-engine
Write-Host "[额外] 安装 colpali-engine..." -ForegroundColor Yellow
Set-Location "D:\Light-ColPali\colpali-main"
pip install -e .
Write-Host "✓ colpali-engine 安装完成" -ForegroundColor Green
Write-Host ""

# 最终验证
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "环境配置完成！" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "环境名称：Light-CP" -ForegroundColor Yellow
Write-Host "Python 版本：3.11" -ForegroundColor Yellow
Write-Host "PyTorch 版本：最新 CUDA 12.1" -ForegroundColor Yellow
Write-Host "安装位置：D:\Miniconda3\envs\Light-CP" -ForegroundColor Yellow
Write-Host ""
Write-Host "下一步：" -ForegroundColor Yellow
Write-Host "1. 运行环境测试：" -ForegroundColor White
Write-Host "   conda activate Light-CP" -ForegroundColor Cyan
Write-Host "   python test_environment.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "2. 运行 Light-ColQwen2 推理测试：" -ForegroundColor White
Write-Host "   conda activate Light-CP" -ForegroundColor Cyan
Write-Host "   python test_light_colqwen2_inference.py" -ForegroundColor Cyan
Write-Host ""
Write-Host "3. 运行 ViDoRE 评估：" -ForegroundColor White
Write-Host "   conda activate Light-CP" -ForegroundColor Cyan
Write-Host "   python evaluate_vidore.py" -ForegroundColor Cyan
Write-Host ""
