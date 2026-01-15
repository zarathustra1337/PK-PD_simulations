import argparse
import numpy as np
from scipy.optimize import curve_fit
from scipy import stats
import pandas as pd

# Models
def model_2c(t, A, alpha, B, beta):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t)

def model_3c(t, A, alpha, B, beta, Cc, gamma):
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t) + Cc * np.exp(-gamma * t)

# Dense time points: every 10 seconds for 72 hours
t_dense = np.arange(0, 72 + 1/600, 1/600)

# True signal (same as in compartment_model.py)
C_true_dense = 8 * np.exp(-0.3 * t_dense) + 2 * np.exp(-0.01 * t_dense)
error_std = np.sqrt(0.4)


def run_one(seed):
    rng = np.random.RandomState(seed)
    error_dense = rng.normal(0, error_std, size=len(t_dense))
    C_observed_dense = C_true_dense + error_dense
    result = {
        'seed': seed,
        'rss_2c': np.nan,
        'rss_3c': np.nan,
        'lr_stat': np.nan,
        'lr_pvalue': np.nan,
        'f_stat': np.nan,
        'f_pvalue': np.nan,
        'preferred_3c_lr': False,
        'preferred_3c_f': False,
        'fit2_failed': False,
        'fit3_failed': False,
    }
    n = len(C_observed_dense)
    # fit 2c with bounds (amplitudes >=0, rates > 0)
    try:
        lb2 = [0, 1e-6, 0, 1e-6]
        ub2 = [np.inf, 5.0, np.inf, 1.0]
        p2, _ = curve_fit(model_2c, t_dense, C_observed_dense, p0=[8, 0.3, 2, 0.01], bounds=(lb2, ub2), maxfev=20000)
        rss2 = np.sum((C_observed_dense - model_2c(t_dense, *p2))**2)
        result['rss_2c'] = rss2
    except Exception:
        result['fit2_failed'] = True
        return result
    # fit 3c using 2c fit to initialize, with bounds
    try:
        # initialize third compartment small; derive from 2C params
        A2, a2, B2, b2 = p2
        p0_3 = [A2 * 0.8, a2 * 1.1, B2 * 0.8, b2 * 0.9, max(0.1, 0.1 * B2), max(1e-4, b2 * 0.5)]
        lb3 = [0, 1e-6, 0, 1e-6, 0, 1e-6]
        ub3 = [np.inf, 5.0, np.inf, 1.0, np.inf, 1.0]
        p3, _ = curve_fit(model_3c, t_dense, C_observed_dense, p0=p0_3, bounds=(lb3, ub3), maxfev=40000)
        rss3 = np.sum((C_observed_dense - model_3c(t_dense, *p3))**2)
        result['rss_3c'] = rss3
    except Exception:
        result['fit3_failed'] = True
        return result
    # LRT (chi-square approx) - always compute statistic and p-value
    try:
        if rss3 > 0 and rss2 > 0:
            lr_stat = n * (np.log(rss2) - np.log(rss3))
            df_lr = 6 - 4
            p_lr = stats.chi2.sf(lr_stat, df_lr)
            result['lr_stat'] = lr_stat
            result['lr_pvalue'] = p_lr
            result['preferred_3c_lr'] = (p_lr < 0.05)
            # F-test
            df1 = df_lr
            df2 = n - 6
            f_stat = ((rss2 - rss3) / df1) / (rss3 / df2)
            p_f = stats.f.sf(f_stat, df1, df2)
            result['f_stat'] = f_stat
            result['f_pvalue'] = p_f
            result['preferred_3c_f'] = (p_f < 0.05)
        else:
            # invalid RSS values
            result['lr_stat'] = np.nan
            result['lr_pvalue'] = np.nan
            result['f_stat'] = np.nan
            result['f_pvalue'] = np.nan
    except Exception:
        result['lr_stat'] = np.nan
        result['lr_pvalue'] = np.nan
        result['f_stat'] = np.nan
        result['f_pvalue'] = np.nan
    return result


def main(n, out_csv, start_seed=0):
    results = []
    for i in range(n):
        seed = start_seed + i
        if (i+1) % 10 == 0:
            print(f"Running {i+1}/{n} (seed={seed})")
        res = run_one(seed)
        results.append(res)
    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)
    # summary
    total = len(df)
    valid_lr = df['lr_pvalue'].notna().sum()
    pref_lr = df['preferred_3c_lr'].sum()
    valid_f = df['f_pvalue'].notna().sum()
    pref_f = df['preferred_3c_f'].sum()
    print('\nSummary:')
    print(f'Total runs: {total}')
    print(f'LR valid: {valid_lr}, preferred 3C by LR: {pref_lr} ({pref_lr/valid_lr if valid_lr>0 else 0:.3f})')
    print(f'F-test valid: {valid_f}, preferred 3C by F-test: {pref_f} ({pref_f/valid_f if valid_f>0 else 0:.3f})')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run multiple dense-sampling LRTs comparing 2C vs 3C')
    parser.add_argument('--n', type=int, default=1000, help='number of simulations')
    parser.add_argument('--out', type=str, default='lrt_dense_results.csv', help='output CSV filename')
    parser.add_argument('--start-seed', type=int, default=0, help='starting RNG seed')
    args = parser.parse_args()
    main(args.n, args.out, args.start_seed)
