@echo off
chcp 65001 >nul
echo ============================================================
echo 测试完整修复（NaN + float16）
echo ============================================================
echo.

cd /d d:\Light-ColPali\colpali-main

echo [1/3] 测试 float16 修复...
python test_float16_fix.py
echo.
pause
echo.

echo [2/3] 快速测试 NaN 修复...
python quick_nan_test.py
echo.
pause
echo.

echo [3/3] 完整测试...
python demo_light_colqwen2_inference.py
echo.
pause

echo ============================================================
echo 测试完成
echo ============================================================
