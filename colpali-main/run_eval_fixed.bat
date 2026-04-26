@echo off
echo ========================================
echo ViDoRE 评估（修复 hash 问题）
echo ========================================
echo.
echo 测试 TabFQuad 子集
echo.

python evaluate_vidore_fixed.py ^
    --dataset_name vidore/tabfquad_test_subsampled ^
    --target_tokens 64 ^
    --use_clustering

echo.
echo ========================================
echo 测试完成
echo ========================================
pause
