@echo off
echo Running ViDoRE evaluation...
python evaluate_vidore_fixed.py --dataset_name vidore/shiftproject_test --target_tokens 64 --use_clustering
pause
