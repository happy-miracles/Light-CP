@echo off
echo ========================================
echo ViDoRE 评估（简化版）
echo ========================================
echo.

REM 测试 TabFQuad 子集
python evaluate_vidore_simple.py ^
    --model_name vidore/colqwen2-v1.0 ^
    --target_tokens 64 ^
    --dataset_name vidore/tabfquad_test_subsampled ^
    --device cuda

echo.
echo ========================================
echo 测试完成
echo ========================================
pause
