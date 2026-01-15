import argparse
import numpy as np
from scipy.optimize import curve_fit
from scipy import stats
import pandas as pd

# Original sampling schedule
t_0_2h = np.arange(0, 2.01, 0.5)
t_2_6h = np.arange(3, 7, 1)
t_special = np.array([9, 12, 18, 24, 48, 72])
T = np.concatenate([t_0_2h, t_2_6h, t_special])

# True signal
C_true = 8 * np.exp(-0.3 * T) + 2 * np.exp(-0.01 * T)
error_std = np.sqrt(0.4)

# Models
def model_2c(t, A, alpha, B, beta):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t)

def model_3c(t, A, alpha, B, beta, Cc, gamma):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t) + Cc * np.exp(-gamma * t)


def run_one(seed):
    rng = np.random.RandomState(seed)
    error = rng.normal(0, error_std, size=len(T))
    C_obs = C_true + error
    n = len(C_obs)
    res = {'seed': seed, 'rss_2c': np.nan, 'rss_3c': np.nan, 'lr_pvalue': np.nan, 'f_pvalue': np.nan, 'preferred_3c_lr': False, 'preferred_3c_f': False, 'fit2_failed': False, 'fit3_failed': False}
    # fit 2C
    try:
        lb2 = [0, 1e-6, 0, 1e-6]
        ub2 = [np.inf, 5.0, np.inf, 1.0]
        p2, _ = curve_fit(model_2c, T, C_obs, p0=[8, 0.3, 2, 0.01], bounds=(lb2, ub2), maxfev=20000)
        rss2 = np.sum((C_obs - model_2c(T, *p2))**2)
        res['rss_2c'] = rss2
    except Exception:
        res['fit2_failed'] = True
        return res
    # fit 3C
    try:
        # initialize 3C from 2C fit (small third compartment)
        A2, a2, B2, b2 = p2
        p0_3 = [A2 * 0.8, a2 * 1.1, B2 * 0.8, b2 * 0.9, max(0.1, 0.1 * B2), max(1e-4, b2 * 0.5)]
        lb3 = [0, 1e-6, 0, 1e-6, 0, 1e-6]
        ub3 = [np.inf, 5.0, np.inf, 1.0, np.inf, 1.0]
        p3, _ = curve_fit(model_3c, T, C_obs, p0=p0_3, bounds=(lb3, ub3), maxfev=40000)
        rss3 = np.sum((C_obs - model_3c(T, *p3))**2)
        res['rss_3c'] = rss3
    except Exception:
        res['fit3_failed'] = True
        return res
    # LRT and F — always compute (p will be near 1 if rss3 >= rss2)
    try:
        if rss3 > 0 and rss2 > 0:
            lr_stat = n * (np.log(rss2) - np.log(rss3))
            df_lr = 6 - 4
            p_lr = stats.chi2.sf(lr_stat, df_lr)
            res['lr_pvalue'] = p_lr
            res['preferred_3c_lr'] = (p_lr < 0.05)
            df1 = df_lr
            df2 = n - 6
            f_stat = ((rss2 - rss3) / df1) / (rss3 / df2)
            p_f = stats.f.sf(f_stat, df1, df2)
            res['f_pvalue'] = p_f
            res['preferred_3c_f'] = (p_f < 0.05)
        else:
            res['lr_pvalue'] = np.nan
            res['f_pvalue'] = np.nan
    except Exception:
        res['lr_pvalue'] = np.nan
        res['f_pvalue'] = np.nan
    return res


def main(n, out_csv, start_seed=0):
    results = []
    for i in range(n):
        seed = start_seed + i
        if (i+1) % 50 == 0:
            print(f"Running {i+1}/{n} (seed={seed})")
        results.append(run_one(seed))
    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)
    # summary
    valid_lr = df['lr_pvalue'].notna().sum()
    pref_lr = df['preferred_3c_lr'].sum()
    valid_f = df['f_pvalue'].notna().sum()
    pref_f = df['preferred_3c_f'].sum()
    print('\nSummary:')
    print(f'Total runs: {n}')
    print(f'LR valid: {valid_lr}, preferred 3C by LR: {pref_lr} ({pref_lr/valid_lr if valid_lr>0 else 0:.3f})')
    print(f'F-test valid: {valid_f}, preferred 3C by F-test: {pref_f} ({pref_f/valid_f if valid_f>0 else 0:.3f})')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=1000)
    parser.add_argument('--out', type=str, default='lrt_normal_1000.csv')
    parser.add_argument('--start-seed', type=int, default=0)
    args = parser.parse_args()
    main(args.n, args.out, args.start_seed)
