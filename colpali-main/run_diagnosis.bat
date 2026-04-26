@echo off
echo ============================================================
echo 诊断 NaN 问题
echo ============================================================
echo.

cd /d d:\Light-ColPali\colpali-main

echo [1/2] 运行详细诊断...
python diagnose_nan.py
echo.
pause
echo.

echo [2/2] 测试聚类过程...
python test_clustering_nan.py
echo.
pause

echo ============================================================
echo 诊断完成
echo ============================================================
