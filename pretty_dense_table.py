import pandas as pd
import numpy as np
import os

IN = 'dense_pref3c_inspection/dense_pref3c_params_full.csv'
OUT_DIR = 'dense_pref3c_inspection'
OUT_CSV = os.path.join(OUT_DIR, 'dense_pref3c_params_pretty.csv')
OUT_XLSX = os.path.join(OUT_DIR, 'dense_pref3c_params_pretty.xlsx')

# Load
if not os.path.exists(IN):
    raise SystemExit(f'Input CSV not found: {IN}')

df = pd.read_csv(IN)

# Select and rename columns for readability
cols_map = [
    ('seed', 'seed'),
    ('p2_A', '2C_A'), ('p2_alpha', '2C_alpha'), ('p2_B', '2C_B'), ('p2_beta', '2C_beta'),
    ('rss2', '2C_RSS'), ('rmse2', '2C_RMSE'), ('res2_mean', '2C_res_mean'), ('res2_std', '2C_res_std'), ('res2_maxabs', '2C_res_maxabs'),
    ('p3_A', '3C_A'), ('p3_alpha', '3C_alpha'), ('p3_B', '3C_B'), ('p3_beta', '3C_beta'), ('p3_C', '3C_C'), ('p3_gamma', '3C_gamma'),
    ('rss3', '3C_RSS'), ('rmse3', '3C_RMSE'), ('res3_mean', '3C_res_mean'), ('res3_std', '3C_res_std'), ('res3_maxabs', '3C_res_maxabs'),
    ('lr_stat', 'LR_stat'), ('lr_pvalue', 'LR_pvalue'), ('f_stat', 'F_stat'), ('f_pvalue', 'F_pvalue'),
    ('preferred_3c_lr', 'preferred_by_LR'), ('preferred_3c_f', 'preferred_by_F'), ('fit2_failed', 'fit2_failed'), ('fit3_failed', 'fit3_failed')
]

available = {c: n for c, n in cols_map if c in df.columns}
selected = [c for c, _ in cols_map if c in df.columns]
renamed = {c: new for c, new in cols_map if c in df.columns}
sub = df[selected].rename(columns=renamed)

# Rounding rules
float_cols = sub.select_dtypes(include=[np.number]).columns.tolist()
round_map = {}
for c in float_cols:
    if 'pvalue' in c.lower():
        round_map[c] = 4
    elif any(x in c for x in ['alpha','beta','gamma','k']):
        round_map[c] = 5
    elif any(x in c for x in ['A','B','C']):
        round_map[c] = 4
    elif any(x in c for x in ['rss','rmse']):
        round_map[c] = 3
    elif any(x in c for x in ['res_mean','res_std','res_maxabs']):
        round_map[c] = 4
    else:
        round_map[c] = 4

for c, r in round_map.items():
    sub[c] = sub[c].map(lambda v: round(v, r) if pd.notna(v) else v)

# Reorder columns: seed, 2C params, 3C params, RSS/RMSE, residuals, tests, flags
ordered = [
    'seed',
    '2C_A','2C_alpha','2C_B','2C_beta','2C_RSS','2C_RMSE','2C_res_mean','2C_res_std','2C_res_maxabs',
    '3C_A','3C_alpha','3C_B','3C_beta','3C_C','3C_gamma','3C_RSS','3C_RMSE','3C_res_mean','3C_res_std','3C_res_maxabs',
    'LR_stat','LR_pvalue','F_stat','F_pvalue','preferred_by_LR','preferred_by_F','fit2_failed','fit3_failed'
]
ordered = [c for c in ordered if c in sub.columns]
sub = sub[ordered]

# Write outputs (Excel optional)
sub.to_csv(OUT_CSV, index=False)
try:
    with pd.ExcelWriter(OUT_XLSX) as writer:
        sub.to_excel(writer, sheet_name='summary', index=False)
        # also write raw original for reference
        df.to_excel(writer, sheet_name='raw', index=False)
    excel_msg = f' and Excel: {OUT_XLSX}'
except Exception:
    excel_msg = ''

# Print a neat console table (fixed column widths)
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', None)
print(f'Wrote pretty CSV: {OUT_CSV}{excel_msg}\n')
print(sub.to_string(index=False))
