@echo off
echo ========================================
echo Light-ColQwen2 ViDoRe V2 Evaluation
echo ========================================
echo.

echo Set Hugging Face cache to D: drive...
set HF_HOME=D:\huggingface_cache
set HF_DATASETS_CACHE=D:\huggingface_cache\datasets
set TRANSFORMERS_CACHE=D:\huggingface_cache\transformers
set HF_HUB_CACHE=D:\huggingface_cache\hub
echo Cache location: %HF_HOME%
echo.

echo Current time: %date% %time%
echo.

echo Starting evaluation...
echo.

python evaluate_light_colqwen2_v2.py

echo.
echo ========================================
echo Evaluation complete!
echo ========================================
echo.
pause
