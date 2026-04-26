@echo off
echo ============================================================
echo Light-ColQwen2 - GMM Hard Clustering Evaluation on ViDoRE V2
echo ============================================================
echo.

cd /d "%~dp0"

set OMP_NUM_THREADS=3
set DATASETS=vidore/biomedical_lectures_v2 vidore/economics_reports_v2 vidore/esg_reports_human_labeled_v2 vidore/esg_reports_v2
set POOLER_TYPE=gmm_hard
set TARGET_TOKENS=64
set BATCH_SIZE=4
set OUTPUT_DIR=results/light_colqwen2_v2

echo Pooler Type: %POOLER_TYPE%
echo Target Tokens: %TARGET_TOKENS%
echo Batch Size: %BATCH_SIZE%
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
    python evaluate_light_colqwen2_v2.py ^
        --pooler_type %POOLER_TYPE% ^
        --target_tokens %TARGET_TOKENS% ^
        --batch_size %BATCH_SIZE% ^
        --output_dir %OUTPUT_DIR% ^
        --device cuda ^
        --datasets %%D
    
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
