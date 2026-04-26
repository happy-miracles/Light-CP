@echo off
chcp 65001 >nul
echo ============================================================
echo 测试 NaN 修复
echo ============================================================
echo.

cd /d d:\Light-ColPali\colpali-main

echo [1/2] 快速测试...
python quick_nan_test.py
echo.
pause
echo.

echo [2/2] 完整测试...
python demo_light_colqwen2_inference.py
echo.
pause

echo ============================================================
echo 测试完成
echo ============================================================
