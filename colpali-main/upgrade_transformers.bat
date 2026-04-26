@echo off
echo ========================================
echo 升级 transformers 到最新版本
echo ========================================
echo.

pip install --upgrade "transformers>=5.2.0,<6.0.0"

echo.
echo ========================================
echo 升级完成
echo ========================================
echo.
echo 请重新运行评估：
echo python evaluate_vidore_fixed.py --dataset_name vidore/tabfquad_test_subsampled --target_tokens 64 --use_clustering
echo.
pause
