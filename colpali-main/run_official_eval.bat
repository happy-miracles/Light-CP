@echo off
chcp 65001 >nul
echo ============================================================
echo 运行 ViDoRE Benchmark 官方评估
echo ============================================================
echo.

echo 即将运行官方评估脚本...
echo.
echo 这将评估所有 6 个 ViDoRE 测试子集：
echo   - vidore/docvqa_test_subsampled
echo   - vidore/infovqa_test_subsampled
echo   - vidore/arxivqa_test_subsampled
echo   - vidore/tabfquad_test_subsampled
echo   - vidore/tatdqa_test
echo   - vidore/shiftproject_test
echo.
echo 预计时间：约 30-60 分钟
echo 结果保存在：.\results_official\
echo.
pause

echo.
echo 开始评估...
echo.

python run_official_eval.py

echo.
echo ============================================================
echo 评估完成！
echo ============================================================
echo.
echo 查看结果：
echo   1. 汇总结果：results_official\summary.json
echo   2. 详细结果：results_official\official_*.json
echo.
pause
