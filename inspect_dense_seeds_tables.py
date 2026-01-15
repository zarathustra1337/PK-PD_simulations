import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats
import json

# Models
def model_1c(t, A, k):
    return A * np.exp(-k * t)

def model_2c(t, A, alpha, B, beta):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t)

def model_3c(t, A, alpha, B, beta, Cc, gamma):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t) + Cc * np.exp(-gamma * t)

# Dense time points and true signal
t_dense = np.arange(0, 72 + 1/600, 1/600)
C_true_dense = 8 * np.exp(-0.3 * t_dense) + 2 * np.exp(-0.01 * t_dense)
error_std = np.sqrt(0.4)

OUT_DIR = 'dense_pref3c_inspection'
os.makedirs(OUT_DIR, exist_ok=True)

# read results CSV and pick seeds where LR preferred 3C
df = pd.read_csv('lrt_dense_1000_bounded.csv')
sel = df[df['preferred_3c_lr'] == True]
seeds = sel['seed'].astype(int).tolist()
print(f'Found {len(seeds)} seeds where LR preferred 3C: {seeds}')

records = []
for seed in seeds:
    rng = np.random.RandomState(int(seed))
    error = rng.normal(0, error_std, size=len(t_dense))
    C_obs = C_true_dense + error
    rec = {'seed': int(seed)}

    # 1C fit
    try:
        lb1 = [0, 1e-6]
        ub1 = [np.inf, 5.0]
        p1, _ = curve_fit(model_1c, t_dense, C_obs, p0=[8, 0.2], bounds=(lb1, ub1), maxfev=20000)
        pred1 = model_1c(t_dense, *p1)
        resid1 = C_obs - pred1
        rss1 = np.sum(resid1**2)
        rmse1 = np.sqrt(rss1 / len(C_obs))
        rec.update({'p1_A': p1[0], 'p1_k': p1[1], 'rss1': rss1, 'rmse1': rmse1,
                    'res1_mean': np.mean(resid1), 'res1_std': np.std(resid1), 'res1_maxabs': np.max(np.abs(resid1))})
    except Exception:
        rec.update({'p1_A': np.nan, 'p1_k': np.nan, 'rss1': np.nan, 'rmse1': np.nan,
                    'res1_mean': np.nan, 'res1_std': np.nan, 'res1_maxabs': np.nan})

    # 2C fit
    try:
        lb2 = [0, 1e-6, 0, 1e-6]
        ub2 = [np.inf, 5.0, np.inf, 1.0]
        p2, _ = curve_fit(model_2c, t_dense, C_obs, p0=[8, 0.3, 2, 0.01], bounds=(lb2, ub2), maxfev=20000)
        pred2 = model_2c(t_dense, *p2)
        resid2 = C_obs - pred2
        rss2 = np.sum(resid2**2)
        rmse2 = np.sqrt(rss2 / len(C_obs))
        rec.update({'p2_A': p2[0], 'p2_alpha': p2[1], 'p2_B': p2[2], 'p2_beta': p2[3], 'rss2': rss2, 'rmse2': rmse2,
                    'res2_mean': np.mean(resid2), 'res2_std': np.std(resid2), 'res2_maxabs': np.max(np.abs(resid2))})
    except Exception:
        rec.update({'p2_A': np.nan, 'p2_alpha': np.nan, 'p2_B': np.nan, 'p2_beta': np.nan, 'rss2': np.nan, 'rmse2': np.nan,
                    'res2_mean': np.nan, 'res2_std': np.nan, 'res2_maxabs': np.nan})

    # 3C fit
    try:
        A2, a2, B2, b2 = p2
        p0_3 = [A2 * 0.8, a2 * 1.1, B2 * 0.8, b2 * 0.9, max(0.1, 0.1 * B2), max(1e-4, b2 * 0.5)]
        lb3 = [0, 1e-6, 0, 1e-6, 0, 1e-6]
        ub3 = [np.inf, 5.0, np.inf, 1.0, np.inf, 1.0]
        p3, _ = curve_fit(model_3c, t_dense, C_obs, p0=p0_3, bounds=(lb3, ub3), maxfev=40000)
        pred3 = model_3c(t_dense, *p3)
        resid3 = C_obs - pred3
        rss3 = np.sum(resid3**2)
        rmse3 = np.sqrt(rss3 / len(C_obs))
        rec.update({'p3_A': p3[0], 'p3_alpha': p3[1], 'p3_B': p3[2], 'p3_beta': p3[3], 'p3_C': p3[4], 'p3_gamma': p3[5],
                    'rss3': rss3, 'rmse3': rmse3, 'res3_mean': np.mean(resid3), 'res3_std': np.std(resid3), 'res3_maxabs': np.max(np.abs(resid3))})
    except Exception:
        rec.update({'p3_A': np.nan, 'p3_alpha': np.nan, 'p3_B': np.nan, 'p3_beta': np.nan, 'p3_C': np.nan, 'p3_gamma': np.nan,
                    'rss3': np.nan, 'rmse3': np.nan, 'res3_mean': np.nan, 'res3_std': np.nan, 'res3_maxabs': np.nan})

    # statistics (recompute to be explicit)
    try:
        n = len(C_obs)
        if rec.get('rss2', np.nan) > 0 and rec.get('rss3', np.nan) > 0:
            lr_stat = n * (np.log(rec['rss2']) - np.log(rec['rss3']))
            p_lr = stats.chi2.sf(lr_stat, 2)
            df1 = 2
            df2 = n - 6
            f_stat = ((rec['rss2'] - rec['rss3']) / df1) / (rec['rss3'] / df2)
            p_f = stats.f.sf(f_stat, df1, df2)
            rec.update({'lr_stat': lr_stat, 'lr_pvalue': p_lr, 'f_stat': f_stat, 'f_pvalue': p_f})
        else:
            rec.update({'lr_stat': np.nan, 'lr_pvalue': np.nan, 'f_stat': np.nan, 'f_pvalue': np.nan})
    except Exception:
        rec.update({'lr_stat': np.nan, 'lr_pvalue': np.nan, 'f_stat': np.nan, 'f_pvalue': np.nan})

    # save full residual arrays for audit
    try:
        np.savez_compressed(os.path.join(OUT_DIR, f'resid_seed_{seed}.npz'), t=t_dense, obs=C_obs, res1=resid1, res2=resid2, res3=resid3)
    except Exception:
        pass

    records.append(rec)

out_df = pd.DataFrame(records)
out_csv = os.path.join(OUT_DIR, 'dense_pref3c_params_full.csv')
out_df.to_csv(out_csv, index=False)
print(f'Wrote {len(records)} rows to {out_csv}. Residual arrays and plots are in {OUT_DIR}')
