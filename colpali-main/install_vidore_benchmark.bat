@echo off
chcp 65001 >nul
echo ============================================================
echo 安装 ViDoRE Benchmark 官方评估库
echo ============================================================
echo.

echo [1/2] 安装 vidore-benchmark...
pip install vidore-benchmark

echo.
echo [2/2] 验证安装...
python -c "import vidore_benchmark; print(f'✓ vidore-benchmark 安装成功，版本：{vidore_benchmark.__version__}')"

echo.
echo ============================================================
echo 安装完成！
echo ============================================================
echo.
echo 下一步：运行官方评估脚本
echo 命令：python run_official_eval.py
echo.
pause
