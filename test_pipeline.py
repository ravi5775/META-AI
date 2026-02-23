import pandas as pd
from pipeline.meta_ai_pipeline import run_meta_ai_pipeline

df = pd.read_csv('data/raw/your_dataset.csv')
target_col = 'target'

out = run_meta_ai_pipeline(df, target_col)

print('All Model Metrics:')
for model_name, result in out['metrics'].items():
    if isinstance(result, dict) and 'metrics' in result:
        print(f'{model_name}: {result["metrics"]}')
    else:
        print(f'{model_name}: {result}')

print(f'Best Model: {out["final_decision"]["reason"]}')
