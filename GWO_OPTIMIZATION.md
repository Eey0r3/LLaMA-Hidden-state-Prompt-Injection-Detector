# Grey Wolf detector optimization

This first implementation keeps the existing Llama feature extraction and Logistic Regression training unchanged. It searches detector configurations over cached `.npy` features.

Search dimensions:

- feature file (layer and feature mode)
- Logistic Regression `C`
- normalization (`standard`, `none`)
- class weight (`none`, `balanced`)

The threshold is calibrated inside each validation evaluation under `--max-fpr`; it is not optimized as an independent parameter. The test split is never read by the optimizer.

## Quick run

```bash
pip install datasets pyarrow
python scripts/import_hf_prompt_injection.py \
  --dataset-id xTRam1/safe-guard-prompt-injection \
  --split train \
  --output data/generic_prompt_injection/raw.jsonl

python -m detector.cli prepare-data \
  --input data/generic_prompt_injection/raw.jsonl \
  --output-dir data/generic_prompt_injection/splits

python -m detector.cli extract \
  --split-dir data/generic_prompt_injection/splits \
  --output-dir artifacts/generic_features \
  --model-id meta-llama/Meta-Llama-3-8B \
  --layers 16,20,24,28,31 \
  --feature-modes last_only,mean_all,delta_last_mean,concat_last_mean_delta,norm_stats

python scripts/optimize_gwo.py \
  --feature-dir artifacts/generic_features \
  --output-dir artifacts/generic_gwo \
  --max-fpr 0.10 \
  --population-size 20 \
  --iterations 15 \
  --seed 42
```

Outputs include `best_config.json`, `models/winner.joblib`, `optimization_leaderboard.csv`, and `optimization_history.json`.

The imported dataset is an algorithm-validation benchmark. Its positive labels are represented as `direct_prompt_injection` only for compatibility with the current schema; this does not claim that every positive sample is semantically direct injection. Re-label it before using it as the final IPI or jailbreak dataset.
