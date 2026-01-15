import subprocess
import sys

# Check and install required packages
required_packages = ['numpy', 'matplotlib', 'pandas', 'scipy']
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(420)

# Define time points:
# First 2 hours: every 30 minutes
# 2 to 6 hours: every hour
# Then at 9 and 12 hours
# After that: at 18, 24, 48, and 72 hours
t_0_2h = np.arange(0, 2.01, 0.5)      # 0, 0.5, 1, 1.5, 2
t_2_6h = np.arange(3, 7, 1)           # 3, 4, 5, 6
t_special = np.array([9, 12, 18, 24, 48, 72])  # 9, 12, 18, 24, 48, 72 hours
t = np.concatenate([t_0_2h, t_2_6h, t_special])

# PK model: C = 8*exp(-0.3*t) + 2*exp(-0.01*t) + error
# Define error distribution (mean = 0, variance = 0.4)
error_std = np.sqrt(0.4)  # Standard deviation (sqrt of variance)

# Calculate true concentration
C_true = 8 * np.exp(-0.3 * t) + 2 * np.exp(-0.01 * t)

# Add random error (normal distribution)
error = np.random.normal(0, error_std, size=len(t))
C_observed = C_true + error

# Create a DataFrame to display results (optional)
import pandas as pd
data = pd.DataFrame({
    'Time (hours)': t,
    'True Concentration': C_true,
    'Error': error,
    'Observed Concentration': C_observed
})

# Display first few rows
print("Simulated PK Concentration Data")
print("=" * 60)
print(data.head(10))
print("\nData Summary:")
print(f"Time range: {t.min():.2f} - {t.max():.2f} hours")
print(f"Concentration range: {C_observed.min():.4f} - {C_observed.max():.4f}")
print(f"Mean concentration: {C_observed.mean():.4f}")
print(f"Standard deviation: {C_observed.std():.4f}")

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(t, C_true, 'b-', linewidth=2, label='True Concentration')
plt.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Concentration')
plt.xlabel('Time (hours)', fontsize=12)
plt.ylabel('Concentration (ng/mL)', fontsize=12)
plt.title('PK Model Simulation: C = 8exp(-0.3t) + 2exp(-0.01t) + error', fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.xticks(np.arange(0, 73, 12))
plt.tight_layout()
plt.savefig('pk_simulation.png', dpi=300)
plt.close()

# Save data to CSV
data.to_csv('pk_concentration_data.csv', index=False)
print("\nData saved to 'pk_concentration_data.csv'")
print("Plot saved to 'pk_simulation.png'")
print("Proceeding to model fitting...")

# Define compartmental exponential models
def model_1c(t, A, k):
    """One-compartment: C = A * exp(-k * t)"""
    return A * np.exp(-k * t)

def model_2c(t, A, alpha, B, beta):
    """Two-compartment: C = A*exp(-alpha*t) + B*exp(-beta*t)"""
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t)

def model_3c(t, A, alpha, B, beta, Cc, gamma):
    """Three-compartment: sum of three exponentials"""
    return A * np.exp(-alpha * t) + B * np.exp(-beta * t) + Cc * np.exp(-gamma * t)

# Use all data for compartmental exponential fits
t_fit = t
C_fit = C_observed

# Dictionary to store results
results = {}

print("\n" + "="*70)
print("STARTING COMPARTMENTAL MODEL FITTING...")
print("="*70)

# ============================================================================
# One-compartment fit
# ============================================================================
print("\nFitting One-Compartment Model...")
try:
    popt1c, _ = curve_fit(model_1c, t_fit, C_fit, p0=[8, 0.2], maxfev=5000)
    C_pred1c = model_1c(t_fit, *popt1c)
    rss1c = np.sum((C_fit - C_pred1c)**2)
    rmse1c = np.sqrt(rss1c / len(C_fit))
    results['1-Compartment'] = {'params': popt1c, 'rss': rss1c, 'model': model_1c, 'param_names': ['A', 'k']}
    print("\n" + "="*70)
    print("ONE-COMPARTMENT MODEL: C = A * exp(-k * t)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  A = {popt1c[0]:.6f}")
    print(f"  k = {popt1c[1]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss1c:.6f}")
    print(f"Root Mean Square Error (RMSE): {rmse1c:.6f}")
except Exception as e:
    print(f"\nOne-compartment fitting failed: {e}")

# ============================================================================
# Two-compartment fit
# ============================================================================
print("Fitting Two-Compartment Model...")
try:
    popt2c, _ = curve_fit(model_2c, t_fit, C_fit, p0=[8, 0.3, 2, 0.01], maxfev=5000)
    C_pred2c = model_2c(t_fit, *popt2c)
    rss2c = np.sum((C_fit - C_pred2c)**2)
    rmse2c = np.sqrt(rss2c / len(C_fit))
    results['2-Compartment'] = {'params': popt2c, 'rss': rss2c, 'model': model_2c, 'param_names': ['A', 'alpha', 'B', 'beta']}
    print("\n" + "="*70)
    print("TWO-COMPARTMENT MODEL: C = A*exp(-alpha*t) + B*exp(-beta*t)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  A     = {popt2c[0]:.6f}")
    print(f"  alpha = {popt2c[1]:.6f}")
    print(f"  B     = {popt2c[2]:.6f}")
    print(f"  beta  = {popt2c[3]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss2c:.6f}")
    print(f"Root Mean Square Error (RMSE): {rmse2c:.6f}")
except Exception as e:
    print(f"\nTwo-compartment fitting failed: {e}")

# ============================================================================
# Three-compartment fit
# ============================================================================
print("Fitting Three-Compartment Model...")
try:
    # initial guess: two-compartment params + small third component
    popt3c, _ = curve_fit(model_3c, t_fit, C_fit, p0=[8, 0.3, 2, 0.01, 0.5, 0.001], maxfev=10000)
    C_pred3c = model_3c(t_fit, *popt3c)
    rss3c = np.sum((C_fit - C_pred3c)**2)
    rmse3c = np.sqrt(rss3c / len(C_fit))
    results['3-Compartment'] = {'params': popt3c, 'rss': rss3c, 'model': model_3c, 'param_names': ['A', 'alpha', 'B', 'beta', 'C', 'gamma']}
    print("\n" + "="*70)
    print("THREE-COMPARTMENT MODEL: sum of three exponentials")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  A     = {popt3c[0]:.6f}")
    print(f"  alpha = {popt3c[1]:.6f}")
    print(f"  B     = {popt3c[2]:.6f}")
    print(f"  beta  = {popt3c[3]:.6f}")
    print(f"  C     = {popt3c[4]:.6f}")
    print(f"  gamma = {popt3c[5]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss3c:.6f}")
    print(f"Root Mean Square Error (RMSE): {rmse3c:.6f}")
except Exception as e:
    print(f"\nThree-compartment fitting failed: {e}")

# ============================================================================
# Likelihood Ratio Test (LRT) and F-test: compare 2-Compartment (reduced) vs 3-Compartment (full)
# ============================================================================
try:
    # ensure RSS values exist
    n = len(C_fit)
    rss_reduced = rss2c
    rss_full = rss3c
    if np.isfinite(rss_reduced) and np.isfinite(rss_full) and rss_full > 0 and rss_reduced >= rss_full:
        # LRT statistic (based on ML with sigma^2 = RSS/n)
        lr_stat = n * (np.log(rss_reduced) - np.log(rss_full))
        df_lr = (6 - 4)  # parameters: 3-comp has 6, 2-comp has 4
        pvalue_lr = stats.chi2.sf(lr_stat, df_lr)

        # Equivalent F-test
        df1 = df_lr
        df2 = n - 6
        f_stat = ((rss_reduced - rss_full) / df1) / (rss_full / df2)
        pvalue_f = stats.f.sf(f_stat, df1, df2)

        print("\n" + "="*70)
        print("LIKELIHOOD RATIO TEST: 2-Compartment (reduced) vs 3-Compartment (full)")
        print("="*70)
        print(f"n = {n}, RSS_reduced (2C) = {rss_reduced:.6f}, RSS_full (3C) = {rss_full:.6f}")
        print(f"LRT statistic = {lr_stat:.4f}, df = {df_lr}, p-value = {pvalue_lr:.4e}")
        print(f"F statistic   = {f_stat:.4f}, df1 = {df1}, df2 = {df2}, p-value = {pvalue_f:.4e}")
        if pvalue_lr < 0.05:
            print("Conclusion: reject reduced model in favor of full model (significant improvement).")
        else:
            print("Conclusion: no significant improvement by adding the third compartment.")
    else:
        print("LRT/F-test not performed: RSS values invalid or full model did not improve fit.")
except Exception as e:
    print(f"Error performing LRT/F-test: {e}")

# ============================================================================
# PLOT RESULTS FOR ALL MODELS
# ============================================================================
print("Creating model comparison plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Compartmental Model Fitting Comparison', fontsize=16, fontweight='bold')

# One-compartment plot
ax = axes[0]
if '1-Compartment' in results:
    popt = results['1-Compartment']['params']
    C_pred = model_1c(t, *popt)
    ax.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t, C_pred, 'r-', linewidth=2, label='1-compartment')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'1-Compartment (RSS: {results["1-Compartment"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

# Two-compartment plot
ax = axes[1]
if '2-Compartment' in results:
    popt = results['2-Compartment']['params']
    C_pred = model_2c(t, *popt)
    ax.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t, C_pred, 'g-', linewidth=2, label='2-compartment')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'2-Compartment (RSS: {results["2-Compartment"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

# Three-compartment plot
ax = axes[2]
if '3-Compartment' in results:
    popt = results['3-Compartment']['params']
    C_pred = model_3c(t, *popt)
    ax.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t, C_pred, 'b-', linewidth=2, label='3-compartment')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'3-Compartment (RSS: {results["3-Compartment"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_fits_comparison.png', dpi=300)
plt.close()

# ============================================================================
# RESIDUAL PLOTS
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Residual Plots for Compartmental Models', fontsize=16, fontweight='bold')

# 1-compartment residuals
ax = axes[0]
if '1-Compartment' in results:
    popt = results['1-Compartment']['params']
    C_pred = model_1c(t, *popt)
    residuals = C_observed - C_pred
    ax.scatter(t, residuals, alpha=0.5, s=20, color='red')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('1-Compartment Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

# 2-compartment residuals
ax = axes[1]
if '2-Compartment' in results:
    popt = results['2-Compartment']['params']
    C_pred = model_2c(t, *popt)
    residuals = C_observed - C_pred
    ax.scatter(t, residuals, alpha=0.5, s=20, color='green')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('2-Compartment Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

# 3-compartment residuals
ax = axes[2]
if '3-Compartment' in results:
    popt = results['3-Compartment']['params']
    C_pred = model_3c(t, *popt)
    residuals = C_observed - C_pred
    ax.scatter(t, residuals, alpha=0.5, s=20, color='blue')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('3-Compartment Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('residual_plots.png', dpi=300)
plt.close()

# ============================================================================
# Calculate source equation metrics
# ============================================================================
C_true_all = 8 * np.exp(-0.3 * t) + 2 * np.exp(-0.01 * t)
rss_source = np.sum((C_observed - C_true_all)**2)
rmse_source = np.sqrt(rss_source / len(C_observed))

# ============================================================================
# SUMMARY TABLE
# ============================================================================
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)
print(f"{'Model':<20} {'RSS':<15} {'RMSE':<15} {'Description':<40}")
print("-"*90)

# Print source equation first
print(f"{'Source Equation':<20} {rss_source:<15.6f} {rmse_source:<15.6f} {'C = 8exp(-0.3t) + 2exp(-0.01t)':<40}")

for model_name in ['1-Compartment', '2-Compartment', '3-Compartment']:
    if model_name in results:
        rss = results[model_name]['rss']
        rmse = np.sqrt(rss / len(C_observed))
        if model_name == '1-Compartment':
            desc = 'C = A * exp(-k * t)'
        elif model_name == '2-Compartment':
            desc = 'C = A*exp(-alpha*t) + B*exp(-beta*t)'
        else:
            desc = 'C = A*exp(-alpha*t) + B*exp(-beta*t) + C*exp(-gamma*t)'
        print(f"{model_name:<20} {rss:<15.6f} {rmse:<15.6f} {desc:<40}")

print("\nPlots saved to 'model_fits_comparison.png' and 'residual_plots.png'")
print("\n" + "="*70)
print("MODEL FITTING COMPLETE!")
print("="*70)

# ============================================================================
# HYPOTHETICAL: DENSE SAMPLING (EVERY 10 MINUTES FOR 72 HOURS)
# ============================================================================
print("\n\n")
print("="*90)
print("HYPOTHETICAL SCENARIO: DENSE SAMPLING (Every 10 seconds for 72 hours)")
print("="*90)

# Generate dense time points: every 10 seconds for 72 hours
t_dense = np.arange(0, 72 + 1/600, 1/600)  # Every 10 seconds

# Generate data with same model and noise
C_true_dense = 8 * np.exp(-0.3 * t_dense) + 2 * np.exp(-0.01 * t_dense)
error_dense = np.random.normal(0, error_std, size=len(t_dense))
C_observed_dense = C_true_dense + error_dense

# Filter for 1/t models
mask_dense = t_dense > 0.5
t_fit_dense = t_dense[mask_dense]
C_fit_dense = C_observed_dense[mask_dense]

# Calculate source equation metrics
rss_source_dense = np.sum((C_observed_dense - C_true_dense)**2)
rmse_source_dense = np.sqrt(rss_source_dense / len(C_observed_dense))

# Fit compartmental models on dense data
try:
    popt1c_dense, _ = curve_fit(model_1c, t_dense, C_observed_dense, p0=[8, 0.2], maxfev=10000)
    rss1_dense = np.sum((C_observed_dense - model_1c(t_dense, *popt1c_dense))**2)
    rmse1_dense = np.sqrt(rss1_dense / len(C_observed_dense))
except:
    rss1_dense, rmse1_dense = np.nan, np.nan

try:
    popt2c_dense, _ = curve_fit(model_2c, t_dense, C_observed_dense, p0=[8, 0.3, 2, 0.01], maxfev=10000)
    rss2_dense = np.sum((C_observed_dense - model_2c(t_dense, *popt2c_dense))**2)
    rmse2_dense = np.sqrt(rss2_dense / len(C_observed_dense))
except:
    rss2_dense, rmse2_dense = np.nan, np.nan

try:
    popt3c_dense, _ = curve_fit(model_3c, t_dense, C_observed_dense, p0=[8, 0.3, 2, 0.01, 0.5, 0.001], maxfev=20000)
    rss3_dense = np.sum((C_observed_dense - model_3c(t_dense, *popt3c_dense))**2)
    rmse3_dense = np.sqrt(rss3_dense / len(C_observed_dense))
except:
    rss3_dense, rmse3_dense = np.nan, np.nan

# Print dense sampling comparison table
print(f"\nTotal data points: {len(t_dense)}")
print(f"\n{'Model':<20} {'RSS':<15} {'RMSE':<15} {'Description':<40}")
print("-"*90)
print(f"{'Source Equation':<20} {rss_source_dense:<15.6f} {rmse_source_dense:<15.6f} {'C = 8exp(-0.3t) + 2exp(-0.01t)':<40}")
print(f"{'1-Compartment':<20} {rss1_dense:<15.6f} {rmse1_dense:<15.6f} {'C = A * exp(-k*t)':<40}")
print(f"{'2-Compartment':<20} {rss2_dense:<15.6f} {rmse2_dense:<15.6f} {'C = A*exp(-alpha*t) + B*exp(-beta*t)':<40}")
print(f"{'3-Compartment':<20} {rss3_dense:<15.6f} {rmse3_dense:<15.6f} {'C = A*exp(-alpha*t) + B*exp(-beta*t) + C*exp(-gamma*t)':<40}")
if 'popt2c_dense' in locals():
    try:
        print(f"\nHypothetical 2-Compartment Model: C = {popt2c_dense[0]:.6f}*exp(-{popt2c_dense[1]:.6f}*t) + {popt2c_dense[2]:.6f}*exp(-{popt2c_dense[3]:.6f}*t)")
    except Exception:
        pass
print("="*90)

# ============================================================================
# LRT/F-test for dense sampling: compare 2-Compartment (reduced) vs 3-Compartment (full)
# ============================================================================
try:
    n_dense = len(t_dense)
    rss_reduced_dense = rss2_dense
    rss_full_dense = rss3_dense
    if np.isfinite(rss_reduced_dense) and np.isfinite(rss_full_dense) and rss_full_dense > 0 and rss_reduced_dense >= rss_full_dense:
        lr_stat_dense = n_dense * (np.log(rss_reduced_dense) - np.log(rss_full_dense))
        df_lr_dense = (6 - 4)
        pvalue_lr_dense = stats.chi2.sf(lr_stat_dense, df_lr_dense)

        df1_dense = df_lr_dense
        df2_dense = n_dense - 6
        f_stat_dense = ((rss_reduced_dense - rss_full_dense) / df1_dense) / (rss_full_dense / df2_dense)
        pvalue_f_dense = stats.f.sf(f_stat_dense, df1_dense, df2_dense)

        print("\n" + "="*70)
        print("DENSE-SAMPLING LRT: 2-Compartment (reduced) vs 3-Compartment (full)")
        print("="*70)
        print(f"n_dense = {n_dense}, RSS_reduced (2C) = {rss_reduced_dense:.6f}, RSS_full (3C) = {rss_full_dense:.6f}")
        print(f"LRT statistic = {lr_stat_dense:.4f}, df = {df_lr_dense}, p-value = {pvalue_lr_dense:.4e}")
        print(f"F statistic   = {f_stat_dense:.4f}, df1 = {df1_dense}, df2 = {df2_dense}, p-value = {pvalue_f_dense:.4e}")
        if pvalue_lr_dense < 0.05:
            print("Conclusion: reject reduced model in favor of full model (significant improvement) for dense sampling.")
        else:
            print("Conclusion: no significant improvement by adding the third compartment for dense sampling.")
    else:
        print("Dense LRT/F-test not performed: invalid RSS values or full model did not improve fit.")
except Exception as e:
    print(f"Error performing dense LRT/F-test: {e}")
