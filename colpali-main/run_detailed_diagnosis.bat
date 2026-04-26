@echo off
chcp 65001 >nul
echo ============================================================
echo 运行详细诊断
============================================================
echo.

cd /d d:\Light-ColPali\colpali-main

echo [1/3] 测试 normalize 行为...
python test_normalize_nan.py
echo.
pause
echo.

echo [2/3] 详细诊断...
python diagnose_nan_detailed.py
echo.
pause
echo.

echo [3/3] 完整测试...
python demo_light_colqwen2_inference.py
echo.
pause

echo ============================================================
echo 诊断完成
echo ============================================================
