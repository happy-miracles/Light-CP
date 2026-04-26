@echo off
echo ============================================================
echo Light-ColQwen2 - GMM Hard Clustering Evaluation on ViDoRE V1
echo ============================================================
echo.

cd /d "%~dp0"

set OMP_NUM_THREADS=3
set DATASETS=vidore/docvqa_test_subsampled vidore/infovqa_test_subsampled vidore/arxivqa_test_subsampled vidore/tabfquad_test_subsampled vidore/tatdqa_test vidore/shiftproject_test
set POOLER_TYPE=gmm_hard
set TARGET_TOKENS=64
set OUTPUT_DIR=../results

echo Pooler Type: %POOLER_TYPE%
echo Target Tokens: %TARGET_TOKENS%
echo Output Directory: %OUTPUT_DIR%
echo.
echo ============================================================
echo Starting Evaluation...
echo ============================================================
echo.

for %%D in (%DATASETS%) do (
    echo.
    echo ============================================================
    echo Evaluating: %%D
    echo ============================================================
    python evaluate_vidore_fixed.py ^
        --dataset_name %%D ^
        --pooler_type %POOLER_TYPE% ^
        --target_tokens %TARGET_TOKENS% ^
        --use_clustering ^
        --output_dir %OUTPUT_DIR% ^
        --device cuda
    
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo WARNING: Evaluation failed for %%D
    )
)

echo.
echo ============================================================
echo All evaluations completed!
echo Results saved to: %OUTPUT_DIR%\%POOLER_TYPE%\
echo ============================================================
pause
