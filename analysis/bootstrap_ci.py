import pandas as pd
import numpy as np
import os

# Paths
BASELINE_CSV = os.path.join('results', 'tables', 'baseline_comparison.csv')
CI_CSV = os.path.join('results_for_paper', 'baseline_comparison_ci.csv')

# Load data
df = pd.read_csv(BASELINE_CSV)

# Identify metric columns (exclude identifier columns)
id_cols = ['system', 'finality_type']
metric_cols = [c for c in df.columns if c not in id_cols]

# Bootstrap parameters
n_boot = 1000
rng = np.random.default_rng()

ci_lower = []
ci_upper = []
for col in metric_cols:
    samples = df[col].values
    boot_means = []
    for _ in range(n_boot):
        resample = rng.choice(samples, size=len(samples), replace=True)
        boot_means.append(resample.mean())
    lower = np.percentile(boot_means, 2.5)
    upper = np.percentile(boot_means, 97.5)
    ci_lower.append(lower)
    ci_upper.append(upper)

# Build CI DataFrame
ci_df = pd.DataFrame({
    'metric': metric_cols,
    'ci_lower': ci_lower,
    'ci_upper': ci_upper
})

# Save
os.makedirs(os.path.dirname(CI_CSV), exist_ok=True)
ci_df.to_csv(CI_CSV, index=False)
print(f"Bootstrap CI written to {CI_CSV}")
