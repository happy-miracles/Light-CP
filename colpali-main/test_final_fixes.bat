@echo off
chcp 65001 >nul
echo ============================================================
echo 最终测试：NaN 修复 + float16 修复
echo ============================================================
echo.

cd /d d:\Light-ColPali\colpali-main

echo [1/3] 测试最终 NaN 修复...
python test_final_nan_fix.py
echo.
pause
echo.

echo [2/3] 测试 float16 修复...
python test_float16_fix.py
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
