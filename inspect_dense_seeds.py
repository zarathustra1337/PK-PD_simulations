import os
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats
import matplotlib.pyplot as plt

# Models
def model_2c(t, A, alpha, B, beta):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t)

def model_3c(t, A, alpha, B, beta, Cc, gamma):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t) + Cc * np.exp(-gamma * t)

# Dense time points and true signal (must match run_lrt_simulations.py)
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

rows = []
for seed in seeds:
    rng = np.random.RandomState(int(seed))
    error = rng.normal(0, error_std, size=len(t_dense))
    C_obs = C_true_dense + error
    row = {'seed': int(seed)}
    # fit 2C
    try:
        lb2 = [0, 1e-6, 0, 1e-6]
        ub2 = [np.inf, 5.0, np.inf, 1.0]
        p2, _ = curve_fit(model_2c, t_dense, C_obs, p0=[8, 0.3, 2, 0.01], bounds=(lb2, ub2), maxfev=20000)
        rss2 = np.sum((C_obs - model_2c(t_dense, *p2))**2)
        row.update({'p2_A': p2[0], 'p2_alpha': p2[1], 'p2_B': p2[2], 'p2_beta': p2[3], 'rss2': rss2, 'fit2_failed': False})
    except Exception as e:
        row.update({'p2_A': np.nan, 'p2_alpha': np.nan, 'p2_B': np.nan, 'p2_beta': np.nan, 'rss2': np.nan, 'fit2_failed': True})
        rows.append(row)
        continue
    # fit 3C
    try:
        A2, a2, B2, b2 = p2
        p0_3 = [A2 * 0.8, a2 * 1.1, B2 * 0.8, b2 * 0.9, max(0.1, 0.1 * B2), max(1e-4, b2 * 0.5)]
        lb3 = [0, 1e-6, 0, 1e-6, 0, 1e-6]
        ub3 = [np.inf, 5.0, np.inf, 1.0, np.inf, 1.0]
        p3, _ = curve_fit(model_3c, t_dense, C_obs, p0=p0_3, bounds=(lb3, ub3), maxfev=40000)
        rss3 = np.sum((C_obs - model_3c(t_dense, *p3))**2)
        row.update({'p3_A': p3[0], 'p3_alpha': p3[1], 'p3_B': p3[2], 'p3_beta': p3[3], 'p3_C': p3[4], 'p3_gamma': p3[5], 'rss3': rss3, 'fit3_failed': False})
    except Exception as e:
        row.update({'p3_A': np.nan, 'p3_alpha': np.nan, 'p3_B': np.nan, 'p3_beta': np.nan, 'p3_C': np.nan, 'p3_gamma': np.nan, 'rss3': np.nan, 'fit3_failed': True})
        rows.append(row)
        continue
    # stats
    n = len(C_obs)
    if rss3 > 0 and rss2 > 0:
        lr_stat = n * (np.log(rss2) - np.log(rss3))
        df_lr = 6 - 4
        p_lr = stats.chi2.sf(lr_stat, df_lr)
        df1 = df_lr
        df2 = n - 6
        f_stat = ((rss2 - rss3) / df1) / (rss3 / df2)
        p_f = stats.f.sf(f_stat, df1, df2)
        row.update({'lr_stat': lr_stat, 'lr_pvalue': p_lr, 'f_stat': f_stat, 'f_pvalue': p_f})
    else:
        row.update({'lr_stat': np.nan, 'lr_pvalue': np.nan, 'f_stat': np.nan, 'f_pvalue': np.nan})

    # save plot (downsample for plotting clarity)
    try:
        fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        # plot a downsampled version every 100 points
        ds = slice(None, None, 100)
        axs[0].plot(t_dense[ds], C_obs[ds], 'k.', markersize=3, label='observed')
        axs[0].plot(t_dense[ds], model_2c(t_dense, *p2)[ds], '-', label='2C fit')
        axs[0].plot(t_dense[ds], model_3c(t_dense, *p3)[ds], '--', label='3C fit')
        axs[0].legend()
        axs[0].set_ylabel('Conc')
        # residuals
        res2 = C_obs - model_2c(t_dense, *p2)
        res3 = C_obs - model_3c(t_dense, *p3)
        axs[1].plot(t_dense[ds], res2[ds], '-', label='2C resid')
        axs[1].plot(t_dense[ds], res3[ds], '--', label='3C resid')
        axs[1].axhline(0, color='k', lw=0.5)
        axs[1].set_ylabel('Residuals')
        axs[1].set_xlabel('time (h)')
        axs[1].legend()
        plt.suptitle(f'seed={seed}')
        plt.tight_layout()
        fpath = os.path.join(OUT_DIR, f'seed_{seed}.png')
        fig.savefig(fpath)
        plt.close(fig)
        row['plot'] = fpath
    except Exception as e:
        row['plot'] = ''
    rows.append(row)

# write parameters CSV
out_df = pd.DataFrame(rows)
out_csv = os.path.join(OUT_DIR, 'dense_pref3c_params.csv')
out_df.to_csv(out_csv, index=False)
print(f'Wrote {len(rows)} rows to {out_csv}. Plots in {OUT_DIR}')
