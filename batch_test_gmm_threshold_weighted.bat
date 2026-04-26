@echo off
echo ============================================================
echo Light-ColQwen2 - GMM Threshold-Weighted Full Evaluation (V1 + V2)
echo ============================================================
echo.

cd /d "%~dp0"

set OMP_NUM_THREADS=3
set POOLER_TYPE=gmm_threshold_weighted
set TARGET_TOKENS=64

echo Pooler Type: %POOLER_TYPE%
echo Target Tokens: %TARGET_TOKENS%
echo Default threshold: 0.005, top_k: 2
echo.

echo ============================================================
echo Part 1: ViDoRE V1 (6 datasets)
echo ============================================================
echo.

cd /d "d:\Light-ColPali\colpali-main"

set V1_DATASETS=vidore/arxivqa_test_subsampled vidore/docvqa_test_subsampled vidore/infovqa_test_subsampled vidore/tabfquad_test_subsampled vidore/tatdqa_test vidore/shiftproject_test

for %%D in (%V1_DATASETS%) do (
    echo --------------------------------------------------------
    echo [V1] Evaluating: %%D
    echo --------------------------------------------------------
    python evaluate_vidore_fixed.py --dataset_name %%D --pooler_type %POOLER_TYPE% --target_tokens %TARGET_TOKENS% --use_clustering --output_dir ./results
    echo.
)

echo ============================================================
echo Part 2: ViDoRE V2 (4 datasets)
echo ============================================================
echo.

cd /d "d:\Light-ColPali"

python evaluate_light_colqwen2_v2.py --pooler_type %POOLER_TYPE% --target_tokens %TARGET_TOKENS%

echo.
echo ============================================================
echo All evaluations completed!
echo ============================================================
echo.
echo V1 results: d:\Light-ColPali\colpali-main\results\
echo V2 results: d:\Light-ColPali\results\light_colqwen2_v2\
echo.
pause
